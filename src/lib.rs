#![allow(unexpected_cfgs)]
use ark_ff::{Fp128, Fp256, MontBackend, MontConfig, PrimeField};
use rayon::prelude::*;

// ==========================================================
// 1. Field Definitions
// ==========================================================

// --- 256-bit Field ---
#[derive(MontConfig)]
#[modulus = "21888242871839275222246405745257275088548364400416034343698204186575808495617"]
#[generator = "5"]
pub struct FrConfig256;
pub type F256 = Fp256<MontBackend<FrConfig256, 4>>;

// --- 128-bit Field ---
#[derive(MontConfig)]
#[modulus = "340282366920938463463374607431768211297"]
#[generator = "3"]
pub struct FrConfig128;
pub type F128 = Fp128<MontBackend<FrConfig128, 2>>;

// ==========================================================
// 2. Polynomial Structures
// ==========================================================

#[derive(Clone)]
pub struct MultilinearPoly<F: PrimeField> {
    pub evals: Vec<F>,
    pub num_vars: usize,
}

impl<F: PrimeField> MultilinearPoly<F> {
    pub fn random(num_vars: usize) -> Self {
        let size = 1 << num_vars;
        let evals: Vec<F> = (0..size)
            .into_par_iter()
            .map_init(
                || ark_std::test_rng(), 
                |rng, _| F::rand(rng)
            )
            .collect();
        Self { evals, num_vars }
    }
}

// ==========================================================
// 3. Quadratic Sumcheck Prover (Degree 2)
// ==========================================================

/// Proves sum of f(x) = A(x) * B(x). Total degree 2.
pub struct QuadraticSumcheck<F: PrimeField> {
    poly_a: Vec<F>,
    poly_b: Vec<F>,
    n: usize,
}

impl<F: PrimeField> QuadraticSumcheck<F> {
    pub fn new(a: MultilinearPoly<F>, b: MultilinearPoly<F>) -> Self {
        assert_eq!(a.num_vars, b.num_vars);
        Self {
            poly_a: a.evals,
            poly_b: b.evals,
            n: a.num_vars,
        }
    }

    /// Returns proof consisting of univariate polynomials of degree 2 (3 points).
    pub fn prove(&mut self) -> Vec<[F; 3]> {
        let mut proof = Vec::with_capacity(self.n);
        let mut rng = ark_std::test_rng(); 

        let mut current_size = 1 << self.n;

        for _round in 0..self.n {
            let half_size = current_size / 2;

            // 1. Compute Univariate Round Polynomial evaluations (3 points)
            let evals = self.compute_round_poly_evals(current_size);
            proof.push(evals);

            // 2. Verifier sends challenge r
            let r = F::rand(&mut rng);

            // 3. Fold the polynomials in parallel
            self.fold_polynomials(r, half_size);
            
            current_size = half_size;
        }

        proof
    }

    #[inline]
    fn compute_round_poly_evals(&self, current_len: usize) -> [F; 3] {
        let two = F::from(2u64);

        let (total_0, total_1, total_2) = (0..current_len / 2)
            .into_par_iter()
            .map(|i| {
                let idx0 = 2 * i;
                let idx1 = 2 * i + 1;

                // Unchecked access
                let (a0, a1, b0, b1) = unsafe {
                    (
                        *self.poly_a.get_unchecked(idx0),
                        *self.poly_a.get_unchecked(idx1),
                        *self.poly_b.get_unchecked(idx0),
                        *self.poly_b.get_unchecked(idx1),
                    )
                };

                // Eval at 0
                let t0 = a0 * b0;
                
                // Eval at 1
                let t1 = a1 * b1;

                // Eval at 2: L(2) = 2v1 - v0
                let a2 = (two * a1) - a0;
                let b2 = (two * b1) - b0;
                let t2 = a2 * b2;

                (t0, t1, t2)
            })
            .reduce(
                || (F::zero(), F::zero(), F::zero()),
                |acc, val| (acc.0 + val.0, acc.1 + val.1, acc.2 + val.2),
            );

        [total_0, total_1, total_2]
    }

    fn fold_polynomials(&mut self, r: F, half_len: usize) {
        let fold_vec = |vec: &mut Vec<F>| {
            let ptr_val = vec.as_mut_ptr() as usize;
            (0..half_len).into_par_iter().for_each(move |i| {
                unsafe {
                    let base_ptr = ptr_val as *mut F;
                    let v0 = *base_ptr.add(2 * i);
                    let v1 = *base_ptr.add(2 * i + 1);
                    *base_ptr.add(i) = v0 + r * (v1 - v0);
                }
            });
            unsafe { vec.set_len(half_len) };
        };

        rayon::join(
            || fold_vec(&mut self.poly_a),
            || fold_vec(&mut self.poly_b)
        );
    }
}

// ==========================================================
// 4. Cubic Sumcheck Prover (Degree 3)
// ==========================================================

/// Proves sum of f(x) = A(x) * B(x) * C(x). Total degree 3.
pub struct CubicSumcheck<F: PrimeField> {
    poly_a: Vec<F>,
    poly_b: Vec<F>,
    poly_c: Vec<F>,
    n: usize,
}

impl<F: PrimeField> CubicSumcheck<F> {
    pub fn new(a: MultilinearPoly<F>, b: MultilinearPoly<F>, c: MultilinearPoly<F>) -> Self {
        assert_eq!(a.num_vars, b.num_vars);
        assert_eq!(a.num_vars, c.num_vars);
        Self {
            poly_a: a.evals,
            poly_b: b.evals,
            poly_c: c.evals,
            n: a.num_vars,
        }
    }

    pub fn prove(&mut self) -> Vec<[F; 4]> {
        let mut proof = Vec::with_capacity(self.n);
        let mut rng = ark_std::test_rng(); 

        let mut current_size = 1 << self.n;

        for _round in 0..self.n {
            let half_size = current_size / 2;
            let evals = self.compute_round_poly_evals(current_size);
            proof.push(evals);
            let r = F::rand(&mut rng);
            self.fold_polynomials(r, half_size);
            current_size = half_size;
        }

        proof
    }

    #[inline]
    fn compute_round_poly_evals(&self, current_len: usize) -> [F; 4] {
        let two = F::from(2u64);
        let three = F::from(3u64);

        let (total_0, total_1, total_2, total_3) = (0..current_len / 2)
            .into_par_iter()
            .map(|i| {
                let idx0 = 2 * i;
                let idx1 = 2 * i + 1;

                let (a0, a1, b0, b1, c0, c1) = unsafe {
                    (
                        *self.poly_a.get_unchecked(idx0),
                        *self.poly_a.get_unchecked(idx1),
                        *self.poly_b.get_unchecked(idx0),
                        *self.poly_b.get_unchecked(idx1),
                        *self.poly_c.get_unchecked(idx0),
                        *self.poly_c.get_unchecked(idx1),
                    )
                };

                let t0 = a0 * b0 * c0;
                let t1 = a1 * b1 * c1;

                // Extrapolate for degrees 2 and 3
                let a2 = (two * a1) - a0;
                let b2 = (two * b1) - b0;
                let c2 = (two * c1) - c0;
                let t2 = a2 * b2 * c2;

                let a3 = (three * a1) - (two * a0);
                let b3 = (three * b1) - (two * b0);
                let c3 = (three * c1) - (two * c0);
                let t3 = a3 * b3 * c3;

                (t0, t1, t2, t3)
            })
            .reduce(
                || (F::zero(), F::zero(), F::zero(), F::zero()),
                |acc, val| (acc.0 + val.0, acc.1 + val.1, acc.2 + val.2, acc.3 + val.3),
            );

        [total_0, total_1, total_2, total_3]
    }

    fn fold_polynomials(&mut self, r: F, half_len: usize) {
        let fold_vec = |vec: &mut Vec<F>| {
            let ptr_val = vec.as_mut_ptr() as usize;
            (0..half_len).into_par_iter().for_each(move |i| {
                unsafe {
                    let base_ptr = ptr_val as *mut F;
                    let v0 = *base_ptr.add(2 * i);
                    let v1 = *base_ptr.add(2 * i + 1);
                    *base_ptr.add(i) = v0 + r * (v1 - v0);
                }
            });
            unsafe { vec.set_len(half_len) };
        };

        rayon::join(
            || fold_vec(&mut self.poly_a),
            || rayon::join(
                || fold_vec(&mut self.poly_b),
                || fold_vec(&mut self.poly_c)
            )
        );
    }
}