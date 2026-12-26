//! Times every GEMV method on square matrices, like benchmarks/bench_gemv.cpp.
//!
//!     cargo run --release --example bench_gemv
//!
//! GB/s counts the bytes of A read per call: once A is bigger than the caches,
//! that's the number to compare with the memory bandwidth.

use std::hint::black_box;
use std::time::Instant;

use openhp::Tensor;
use openhp::ops::{GemvMethod, matvec, vecmat};

fn seconds_per_call(mut f: impl FnMut()) -> f64 {
    f(); 
    let mut reps = 1u32;
    loop {
        let start = Instant::now();
        for _ in 0..reps {
            f();
        }
        let s = start.elapsed().as_secs_f64();
        if s > 0.2 {
            return s / f64::from(reps);
        }
        reps *= 2;
    }
}

fn main() -> Result<(), openhp::Error> {
    let methods = [
        (GemvMethod::Scalar, "scalar"),
        (GemvMethod::Simd, "simd"),
        (GemvMethod::RegisterBlocked, "blocked"),
        (GemvMethod::Multithreaded, "threaded"),
    ];
    println!(
        "SIMD backend: {}   threads: {} (set OPENHP_NUM_THREADS to change)",
        openhp::simd_backend(),
        openhp::runtime::ThreadPool::global().threads()
    );
    print!("{:<8} {:<7}", "n", "op");
    for (_, name) in methods {
        print!(" {name:>17}");
    }
    println!();

    for n in [256usize, 1024, 4096, 8192] {
        let a_data: Vec<f32> = (0..n * n).map(|i| (i % 13) as f32 * 0.01).collect();
        let x_data: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.1).collect();
        let a = Tensor::from_slice(&a_data, &[n, n])?;
        let x = Tensor::from_slice(&x_data, &[n])?;
        let bytes = (n * n * size_of::<f32>()) as f64;
        let flops = 2.0 * (n * n) as f64;

        for op in ["A*x", "x*A"] {
            print!("{n:<8} {op:<7}");
            for (method, _) in methods {
                let s = seconds_per_call(|| {
                    let y = if op == "A*x" { matvec(&a, &x, method) } else { vecmat(&x, &a, method) };
                    black_box(y.unwrap());
                });
                print!("  {:6.1} GF {:5.0} GB/s", flops / s / 1e9, bytes / s / 1e9);
            }
            println!();
        }
    }
    Ok(())
}