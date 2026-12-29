//! Times matrix multiply on each backend this machine can run, to see where
//! a GPU starts to beat the CPU (that sets GPU_MIN_WORK in ops/matmul.rs).
//!
//!     cargo run --release --example bench_matmul                   # Mac: CPU + Metal
//!     cargo run --release --features cuda --example bench_matmul   # CPU + CUDA
//!
//! GPU times include copying A and B to the GPU and C back, because every
//! call does that today.

use std::hint::black_box;
use std::time::Instant;

use openhp::Tensor;
use openhp::ops::{MatmulBackend, matmul};

fn seconds_per_call(mut f: impl FnMut()) -> f64 {
    f();
    let mut reps = 1u32;
    loop {
        let start = Instant::now();
        for _ in 0..reps {
            f();
        }
        let s = start.elapsed().as_secs_f64();
        if s > 0.3 {
            return s / f64::from(reps);
        }
        reps *= 2;
    }
}

fn main() -> Result<(), openhp::Error> {
    let backends: Vec<_> = [MatmulBackend::CpuTiled, MatmulBackend::CpuPacked, MatmulBackend::Metal, MatmulBackend::Cuda]
        .into_iter()
        .filter(|b| b.available())
        .collect();
    print!("{:<6}", "n");
    for b in &backends {
        print!(" {:>12}", format!("{b:?}"));
    }
    println!("   (GFLOP/s, square n x n matrices)");

    for n in [64usize, 128, 256, 512, 1024, 2048] {
        let data: Vec<f32> = (0..n * n).map(|i| (i % 17) as f32 * 0.01).collect();
        let a = Tensor::from_slice(&data, &[n, n])?;
        let flops = 2.0 * (n * n * n) as f64;
        print!("{n:<6}");
        for &backend in &backends {
            if backend == MatmulBackend::CpuTiled && n > 1024 {
                print!(" {:>12}", "-");
                continue;
            }
            let s = seconds_per_call(|| {
                black_box(matmul(&a, &a, backend).unwrap());
            });
            print!(" {:>12.1}", flops / s / 1e9);
        }
        println!();
    }
    Ok(())
}