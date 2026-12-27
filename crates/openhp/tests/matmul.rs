//! Matrix products: the tiled kernel against the naive one.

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
        for backend in [MatmulBackend::CpuTiled, MatmulBackend::Auto] {
            assert!(close_to(&matmul(&a, &b, backend).unwrap(), &reference, k), "{m}x{n}x{k} {backend:?}");
        }
    }
}

#[test]
fn transposed_inputs() {
    let mut rng = Rng::new(1);
    let at = random(&[40, 30], &mut rng); 
    let b = random(&[40, 20], &mut rng);
    let a = at.transpose(0, 1).unwrap();
    let reference = matmul(&a.contiguous(), &b, MatmulBackend::CpuNaive).unwrap();
    assert!(close_to(&matmul(&a, &b, MatmulBackend::Auto).unwrap(), &reference, 40));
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