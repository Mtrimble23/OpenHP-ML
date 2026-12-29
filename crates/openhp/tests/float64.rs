//! f64 through the public API: the same ops as f32, in double precision.

mod common;

use common::Rng;
use openhp::ops::{GemvMethod, MatmulBackend, matmul, matvec, vecmat};
use openhp::{Error, Tensor};

const METHODS: [GemvMethod; 5] = [
    GemvMethod::Scalar,
    GemvMethod::Simd,
    GemvMethod::RegisterBlocked,
    GemvMethod::Multithreaded,
    GemvMethod::Auto,
];

fn trits(shape: &[usize], rng: &mut Rng) -> Tensor<f64> {
    let n = shape.iter().product();
    let data: Vec<f64> = (0..n).map(|_| f64::from(rng.trit())).collect();
    Tensor::from_slice(&data, shape).unwrap()
}

fn ref_matmul(a: &Tensor<f64>, b: &Tensor<f64>) -> Vec<f64> {
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            for j in 0..n {
                c[i * n + j] += a[[i, p]] * b[[p, j]];
            }
        }
    }
    c
}

#[test]
fn gemv_matches_the_reference_exactly() {
    let mut rng = Rng::new(21);
    for (m, n) in [(0, 4), (4, 0), (1, 1), (5, 3), (17, 33), (129, 257), (700, 900), (3, 200_003)] {
        let a = trits(&[m, n], &mut rng);
        let (xn, xm) = (trits(&[n, 1], &mut rng), trits(&[1, m], &mut rng));
        let want_mv = ref_matmul(&a, &xn);
        let want_vm = ref_matmul(&xm, &a);
        let (xn, xm) = (xn.reshape(&[n]).unwrap(), xm.reshape(&[m]).unwrap());
        for method in METHODS {
            assert_eq!(matvec(&a, &xn, method).unwrap().to_vec(), want_mv, "matvec {m}x{n} {method:?}");
            assert_eq!(vecmat(&xm, &a, method).unwrap().to_vec(), want_vm, "vecmat {m}x{n} {method:?}");
        }
    }
}

#[test]
fn matmul_matches_the_reference_exactly() {
    let mut rng = Rng::new(22);
    for (m, k, n) in [(1, 1, 1), (3, 5, 7), (16, 16, 16), (17, 65, 33), (100, 130, 70), (300, 1, 2)] {
        let a = trits(&[m, k], &mut rng);
        let b = trits(&[k, n], &mut rng);
        let want = ref_matmul(&a, &b);
        for backend in [MatmulBackend::Auto, MatmulBackend::CpuNaive, MatmulBackend::CpuTiled, MatmulBackend::CpuPacked] {
            assert_eq!(matmul(&a, &b, backend).unwrap().to_vec(), want, "{m}x{k}x{n} {backend:?}");
        }
        let bt = b.transpose(0, 1).unwrap().contiguous().transpose(0, 1).unwrap();
        assert_eq!(a.matmul(&bt).unwrap().to_vec(), want, "{m}x{k}x{n} through a transposed view");
    }
}

#[test]
fn f64_keeps_the_precision_f32_loses() {
    let row = [1e8, 1.0, -1e8];
    let a64 = Tensor::from_slice(&row, &[1, 3]).unwrap();
    let ones64 = Tensor::full(&[3], 1.0f64).unwrap();
    for method in METHODS {
        assert_eq!(matvec(&a64, &ones64, method).unwrap().to_vec(), [1.0], "{method:?}");
    }

    let a32 = Tensor::from_slice(&row.map(|x| x as f32), &[1, 3]).unwrap();
    let ones32 = Tensor::full(&[3], 1.0f32).unwrap();
    assert_eq!(matvec(&a32, &ones32, GemvMethod::Scalar).unwrap().to_vec(), [0.0]);
}

#[test]
fn gpus_have_no_f64_kernel_yet() {
    let a = Tensor::<f64>::zeros(&[4, 4]).unwrap();
    for gpu in [MatmulBackend::Metal, MatmulBackend::Cuda] {
        let err = matmul(&a, &a, gpu).unwrap_err();
        assert!(matches!(err, Error::UnsupportedType { dtype: "f64", .. }), "{gpu:?}: {err}");
    }
    let mut rng = Rng::new(23);
    let (a, b) = (trits(&[256, 256], &mut rng), trits(&[256, 256], &mut rng));
    assert_eq!(matmul(&a, &b, MatmulBackend::Auto).unwrap().to_vec(), ref_matmul(&a, &b));
}