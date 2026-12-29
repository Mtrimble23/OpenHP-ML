//! Matrix products: the tiled and packed kernels against the naive one.

mod common;

use common::*;
use openhp::Tensor;
use openhp::ops::{MatmulBackend, matmul};

fn close_to(x: &Tensor<f32>, y: &Tensor<f32>, k: usize) -> bool {
    let tol = 1e-5 * (k + 1) as f32;
    x.shape() == y.shape() && x.to_vec().iter().zip(y.to_vec()).all(|(a, b)| (a - b).abs() <= tol)
}

#[test]
fn hand_checked() {
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let b = Tensor::from_slice(&[7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2]).unwrap();
    let c = matmul(&a, &b, MatmulBackend::CpuTiled).unwrap();
    assert_eq!(c.shape(), [2, 2]);
    assert_eq!(c.to_vec(), [58.0, 64.0, 139.0, 154.0]);
    assert_eq!(a.matmul(&b).unwrap().to_vec(), c.to_vec());
}

#[test]
fn backends_match_the_naive_reference() {
    let mut rng = Rng::new(42);
    let sizes = [
        (1, 1, 1), (3, 5, 7), (4, 16, 1), (17, 33, 9), (64, 64, 64),
        (100, 257, 300), (257, 513, 129), (300, 300, 600),
    ];
    for (m, n, k) in sizes {
        let a = random(&[m, k], &mut rng);
        let b = random(&[k, n], &mut rng);
        let reference = matmul(&a, &b, MatmulBackend::CpuNaive).unwrap();
        for backend in [MatmulBackend::CpuTiled, MatmulBackend::CpuPacked, MatmulBackend::Auto] {
            assert!(close_to(&matmul(&a, &b, backend).unwrap(), &reference, k), "{m}x{n}x{k} {backend:?}");
        }
    }
}

fn column_major(x: &Tensor<f32>) -> Tensor<f32> {
    x.transpose(0, 1).unwrap().contiguous().transpose(0, 1).unwrap()
}

#[test]
fn transposed_inputs() {
    let mut rng = Rng::new(1);
    for (m, n, k) in [(30, 20, 40), (7, 130, 600), (130, 9, 70), (1, 5, 3), (5, 1, 3)] {
        let a = random(&[m, k], &mut rng);
        let b = random(&[k, n], &mut rng);
        let (at, bt) = (column_major(&a), column_major(&b));
        assert!(!at.is_contiguous() || m == 1 || k == 1);
        let reference = matmul(&a, &b, MatmulBackend::CpuNaive).unwrap();
        for (x, y) in [(&a, &bt), (&at, &b), (&at, &bt)] {
            for backend in [MatmulBackend::CpuTiled, MatmulBackend::CpuPacked, MatmulBackend::Auto] {
                let c = matmul(x, y, backend).unwrap();
                assert!(close_to(&c, &reference, k), "{m}x{n}x{k} {backend:?}");
            }
        }
    }
}

#[test]
fn products_used_in_training() {
    let mut rng = Rng::new(2);
    let (batch, inputs, outputs) = (300, 24, 10);
    let x = random(&[batch, inputs], &mut rng);
    let w = random(&[inputs, outputs], &mut rng);
    let dy = random(&[batch, outputs], &mut rng);
    let naive = |a: &Tensor<f32>, b: &Tensor<f32>| {
        matmul(&a.contiguous(), &b.contiguous(), MatmulBackend::CpuNaive).unwrap()
    };

    let xt = x.transpose(0, 1).unwrap();
    let wt = w.transpose(0, 1).unwrap();
    assert!(close_to(&x.matmul(&w).unwrap(), &naive(&x, &w), inputs));
    assert!(close_to(&xt.matmul(&dy).unwrap(), &naive(&xt, &dy), batch));
    assert!(close_to(&dy.matmul(&wt).unwrap(), &naive(&dy, &wt), outputs));
    assert!(close_to(&x.matmul(&xt).unwrap(), &naive(&x, &xt), inputs));
}

#[test]
fn workspace_reuse_across_sizes_and_types() {
    let mut rng = Rng::new(3);
    for (m, n, k) in [(200, 300, 700), (3, 4, 5), (64, 2100, 10), (1, 2, 3), (130, 17, 520)] {
        let a = random(&[m, k], &mut rng);
        let b = random(&[k, n], &mut rng);
        let want = matmul(&a, &b, MatmulBackend::CpuNaive).unwrap();
        assert!(close_to(&matmul(&a, &b, MatmulBackend::CpuPacked).unwrap(), &want, k), "f32 {m}x{n}x{k}");

        let wide = |t: &Tensor<f32>| {
            let data: Vec<f64> = t.to_vec().into_iter().map(f64::from).collect();
            Tensor::from_slice(&data, t.shape()).unwrap()
        };
        let c = matmul(&wide(&a), &wide(&b), MatmulBackend::CpuPacked).unwrap();
        let near = c.to_vec().iter().zip(want.to_vec()).all(|(x, y)| (x - f64::from(y)).abs() <= 1e-4);
        assert!(near, "f64 {m}x{n}x{k}");
    }
}

#[test]
fn empty_dimensions() {
    let c = matmul(&Tensor::<f32>::zeros(&[3, 0]).unwrap(), &Tensor::zeros(&[0, 4]).unwrap(), MatmulBackend::Auto)
        .unwrap();
    assert_eq!(c.to_vec(), [0.0; 12]);
    let e = matmul(&Tensor::<f32>::zeros(&[0, 5]).unwrap(), &Tensor::zeros(&[5, 2]).unwrap(), MatmulBackend::Auto)
        .unwrap();
    assert!(e.is_empty());
}

#[test]
fn bad_shapes_are_errors() {
    let z = |s: &[usize]| Tensor::<f32>::zeros(s).unwrap();
    assert!(matmul(&z(&[2, 3]), &z(&[4, 2]), MatmulBackend::Auto).is_err());
    assert!(matmul(&z(&[2, 3, 4]), &z(&[4, 2]), MatmulBackend::Auto).is_err());
}