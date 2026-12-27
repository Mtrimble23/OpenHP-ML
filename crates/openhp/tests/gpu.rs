//! GPU backends (Metal, CUDA) against the CPU.

mod common;

use common::*;
use openhp::ops::{MatmulBackend, matmul};
use openhp::{Error, Tensor};

const GPUS: [MatmulBackend; 2] = [MatmulBackend::Metal, MatmulBackend::Cuda];

fn available_gpus() -> Vec<MatmulBackend> {
    GPUS.into_iter()
        .filter(|&gpu| {
            let ok = gpu.available();
            if !ok {
                eprintln!("skipping {gpu:?}: not built in or no GPU");
            }
            ok
        })
        .collect()
}

fn close_to(x: &Tensor<f32>, y: &Tensor<f32>, k: usize) -> bool {
    let tol = 1e-5 * (k + 1) as f32;
    x.shape() == y.shape() && x.to_vec().iter().zip(y.to_vec()).all(|(a, b)| (a - b).abs() <= tol)
}

#[test]
fn gpus_match_the_cpu() {
    let mut rng = Rng::new(17);
    let sizes = [
        (1, 1, 1), (16, 16, 16), (17, 33, 9), (3, 5, 7), (100, 257, 300),
        (513, 129, 257), (1, 1000, 64), (1000, 1, 64), (300, 300, 2),
    ];
    for gpu in available_gpus() {
        for (m, n, k) in sizes {
            let a = random(&[m, k], &mut rng);
            let b = random(&[k, n], &mut rng);
            let want = matmul(&a, &b, MatmulBackend::CpuNaive).unwrap();
            let got = matmul(&a, &b, gpu).unwrap();
            assert!(close_to(&got, &want, k), "{gpu:?} {m}x{n}x{k}");
        }
    }
}

#[test]
fn gpus_are_exact_on_small_integers() {
    // Entries -1, 0 or 1: every partial sum is an integer, which f32 holds
    // exactly, so the GPU must match the CPU bit for bit.
    let mut rng = Rng::new(23);
    let a = small_ints(&[200, 700], &mut rng);
    let b = small_ints(&[700, 150], &mut rng);
    let want = matmul(&a, &b, MatmulBackend::CpuNaive).unwrap().to_vec();
    for gpu in available_gpus() {
        assert_eq!(matmul(&a, &b, gpu).unwrap().to_vec(), want, "{gpu:?}");
    }
}

#[test]
fn in_place_and_copied_matrices_mix() {
    // Big owned tensors are used in place (Metal on a Mac); static memory and
    // small tensors are copied. One call can have both kinds.
    let mut rng = Rng::new(31);
    let a = small_ints(&[600, 500], &mut rng); // 1.2 MB: in place
    let b_data: &'static [f32] = Box::leak(small_ints(&[500, 400], &mut rng).to_vec().into_boxed_slice());
    let b = Tensor::from_static(b_data, &[500, 400]).unwrap(); // static: copied
    let b_owned = Tensor::from_slice(b_data, &[500, 400]).unwrap(); // 800 KB: in place
    let small = small_ints(&[500, 20], &mut rng); // 40 KB: copied
    for gpu in available_gpus() {
        for (x, y) in [(&a, &b), (&a, &b_owned), (&a, &small)] {
            let want = matmul(x, y, MatmulBackend::CpuNaive).unwrap().to_vec();
            assert_eq!(matmul(x, y, gpu).unwrap().to_vec(), want, "{gpu:?}");
        }
    }
}

#[test]
fn gpus_handle_empty_dimensions() {
    for gpu in available_gpus() {
        let c = matmul(&Tensor::<f32>::zeros(&[3, 0]).unwrap(), &Tensor::zeros(&[0, 4]).unwrap(), gpu).unwrap();
        assert_eq!(c.to_vec(), [0.0; 12], "{gpu:?}: K = 0 gives zeros");
        let e = matmul(&Tensor::<f32>::zeros(&[0, 5]).unwrap(), &Tensor::zeros(&[5, 2]).unwrap(), gpu).unwrap();
        assert!(e.is_empty(), "{gpu:?}");
    }
}

#[test]
fn gpus_work_from_many_threads_at_once() {
    let mut rng = Rng::new(29);
    let a = small_ints(&[128, 96], &mut rng);
    let bs: Vec<_> = (0..6).map(|_| small_ints(&[96, 80], &mut rng)).collect();
    for gpu in available_gpus() {
        std::thread::scope(|s| {
            for b in &bs {
                let a = &a;
                s.spawn(move || {
                    let want = matmul(a, b, MatmulBackend::CpuNaive).unwrap().to_vec();
                    assert_eq!(matmul(a, b, gpu).unwrap().to_vec(), want, "{gpu:?}");
                });
            }
        });
    }
}

#[test]
fn unavailable_backends_are_errors_not_crashes() {
    let a = Tensor::<f32>::zeros(&[4, 4]).unwrap();
    for gpu in GPUS.into_iter().filter(|g| !g.available()) {
        let err = matmul(&a, &a, gpu).unwrap_err();
        assert!(matches!(err, Error::BackendUnavailable { .. }), "{gpu:?}: {err}");
    }
    let big = Tensor::<f32>::zeros(&[512, 512]).unwrap();
    assert!(matmul(&big, &big, MatmulBackend::Auto).is_ok());
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_is_available() {
    assert!(MatmulBackend::Metal.available(), "built with Metal, but no Metal GPU was found");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_is_available() {
    assert!(
        MatmulBackend::Cuda.available(),
        "built with CUDA, but no CUDA GPU was found (check `nvidia-smi`)"
    );
}