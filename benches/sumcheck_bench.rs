use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use sumcheck_bench::{CubicSumcheck, QuadraticSumcheck, MultilinearPoly, F128, F256};
use rayon::ThreadPoolBuilder;

fn bench_sumcheck(c: &mut Criterion) {
    let _ = ThreadPoolBuilder::new().build_global();

    // =========================================================================
    // CUBIC SUMCHECK (Degree 3)
    // =========================================================================
    let mut group_cubic = c.benchmark_group("Cubic Sumcheck");
    let variable_counts = [15];

    for &num_vars in &variable_counts {
        let size = 1 << num_vars;
        group_cubic.throughput(Throughput::Elements(size as u64));

        // 128-bit
        group_cubic.bench_with_input(BenchmarkId::new("F128", num_vars), &num_vars, |b, &n| {
            let pa = MultilinearPoly::<F128>::random(n);
            let pb = MultilinearPoly::<F128>::random(n);
            let pc = MultilinearPoly::<F128>::random(n);
            b.iter_batched(
                || (pa.clone(), pb.clone(), pc.clone()),
                |(a, b, c)| {
                    let mut prover = CubicSumcheck::new(a, b, c);
                    black_box(prover.prove());
                },
                criterion::BatchSize::LargeInput,
            );
        });

        // 256-bit
        group_cubic.bench_with_input(BenchmarkId::new("F256", num_vars), &num_vars, |b, &n| {
            let pa = MultilinearPoly::<F256>::random(n);
            let pb = MultilinearPoly::<F256>::random(n);
            let pc = MultilinearPoly::<F256>::random(n);
            b.iter_batched(
                || (pa.clone(), pb.clone(), pc.clone()),
                |(a, b, c)| {
                    let mut prover = CubicSumcheck::new(a, b, c);
                    black_box(prover.prove());
                },
                criterion::BatchSize::LargeInput,
            );
        });
    }
    group_cubic.finish();

    // =========================================================================
    // QUADRATIC SUMCHECK (Degree 2)
    // =========================================================================
    let mut group_quad = c.benchmark_group("Quadratic Sumcheck");
    
    for &num_vars in &variable_counts {
        let size = 1 << num_vars;
        group_quad.throughput(Throughput::Elements(size as u64));

        // 128-bit
        group_quad.bench_with_input(BenchmarkId::new("F128", num_vars), &num_vars, |b, &n| {
            let pa = MultilinearPoly::<F128>::random(n);
            let pb = MultilinearPoly::<F128>::random(n);
            b.iter_batched(
                || (pa.clone(), pb.clone()),
                |(a, b)| {
                    let mut prover = QuadraticSumcheck::new(a, b);
                    black_box(prover.prove());
                },
                criterion::BatchSize::LargeInput,
            );
        });

        // 256-bit
        group_quad.bench_with_input(BenchmarkId::new("F256", num_vars), &num_vars, |b, &n| {
            let pa = MultilinearPoly::<F256>::random(n);
            let pb = MultilinearPoly::<F256>::random(n);
            b.iter_batched(
                || (pa.clone(), pb.clone()),
                |(a, b)| {
                    let mut prover = QuadraticSumcheck::new(a, b);
                    black_box(prover.prove());
                },
                criterion::BatchSize::LargeInput,
            );
        });
    }
    group_quad.finish();
}

criterion_group!(benches, bench_sumcheck);
criterion_main!(benches);