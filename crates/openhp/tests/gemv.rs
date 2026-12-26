//! Matrix-vector products: every method against a double-precision reference.

mod common;

use common::*;
use openhp::Tensor;
use openhp::ops::{GemvMethod, matmul, matvec, vecmat, MatmulBackend};

const METHODS: [GemvMethod; 5] = [
    GemvMethod::Scalar,
    GemvMethod::Simd,
    GemvMethod::RegisterBlocked,
    GemvMethod::Multithreaded,
    GemvMethod::Auto,
];

#[test]
fn every_method_matches_the_reference() {
    let mut rng = Rng::new(7);
    let sizes = [
        (0, 5), (5, 0), (1, 1), (3, 7), (4, 16), (17, 33), (64, 64), (129, 257),
        (1000, 3), (3, 1000), (513, 2049), (2000, 1500), (1, 600_001), (600_001, 1),
    ];
    for (m, n) in sizes {
        let a = random(&[m, n], &mut rng);
        let xn = random(&[n], &mut rng);
        let xm = random(&[m], &mut rng);
        let (want_mv, want_vm) = (ref_matvec(&a, &xn), ref_vecmat(&xm, &a));
        for method in METHODS {
            assert!(close(&matvec(&a, &xn, method).unwrap(), &want_mv, n), "matvec {m}x{n} {method:?}");
            assert!(close(&vecmat(&xm, &a, method).unwrap(), &want_vm, m), "vecmat {m}x{n} {method:?}");
        }
    }
}

#[test]
fn exact_results_on_small_integers() {
    let mut rng = Rng::new(11);
    for (m, n) in [(2, 300_017), (300_017, 2), (7, 100_003)] {
        let a = small_ints(&[m, n], &mut rng);
        let xn = small_ints(&[n], &mut rng);
        let xm = small_ints(&[m], &mut rng);
        for method in METHODS {
            let mv = matvec(&a, &xn, method).unwrap().to_vec();
            let vm = vecmat(&xm, &a, method).unwrap().to_vec();
            assert!(mv.iter().zip(ref_matvec(&a, &xn)).all(|(&g, w)| f64::from(g) == w));
            assert!(vm.iter().zip(ref_vecmat(&xm, &a)).all(|(&g, w)| f64::from(g) == w));
        }
    }
}

#[test]
fn transposed_views_take_the_no_copy_path() {
    let mut rng = Rng::new(3);
    let w = random(&[300, 200], &mut rng);
    let at = w.transpose(0, 1).unwrap(); 
    let (x300, x200) = (random(&[300], &mut rng), random(&[200], &mut rng));
    for method in METHODS {
        assert!(close(&matvec(&at, &x300, method).unwrap(), &ref_matvec(&at, &x300), 300));
        assert!(close(&vecmat(&x200, &at, method).unwrap(), &ref_vecmat(&x200, &at), 200));
    }
}

#[test]
fn static_weights() {
    static W: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; 
    let w = Tensor::from_static(&W, &[2, 3]).unwrap();
    let ones3 = Tensor::full(&[3], 1.0f32).unwrap();
    assert_eq!(matvec(&w, &ones3, GemvMethod::Auto).unwrap().to_vec(), [6.0, 15.0]); 
    let ones2 = Tensor::full(&[2], 1.0f32).unwrap();
    let wt = w.transpose(0, 1).unwrap();
    assert_eq!(matvec(&wt, &ones2, GemvMethod::Auto).unwrap().to_vec(), [5.0, 7.0, 9.0]); 
}

#[test]
fn matmul_with_one_row_or_column_uses_gemv() {
    let mut rng = Rng::new(5);
    let a = random(&[70, 90], &mut rng);
    let col = random(&[90, 1], &mut rng);
    let row = random(&[1, 70], &mut rng);
    let c1 = matmul(&a, &col, MatmulBackend::Auto).unwrap();
    let r1 = matmul(&a, &col, MatmulBackend::CpuNaive).unwrap();
    assert_eq!(c1.shape(), [70, 1]);
    assert!(c1.to_vec().iter().zip(r1.to_vec()).all(|(x, y)| (x - y).abs() < 1e-3));
    let c2 = matmul(&row, &a, MatmulBackend::Auto).unwrap();
    let r2 = matmul(&row, &a, MatmulBackend::CpuNaive).unwrap();
    assert_eq!(c2.shape(), [1, 90]);
    assert!(c2.to_vec().iter().zip(r2.to_vec()).all(|(x, y)| (x - y).abs() < 1e-3));
}

#[test]
fn bad_shapes_are_errors() {
    let a = Tensor::<f32>::zeros(&[3, 4]).unwrap();
    assert!(matvec(&a, &Tensor::zeros(&[3]).unwrap(), GemvMethod::Auto).is_err());
    assert!(vecmat(&Tensor::zeros(&[4]).unwrap(), &a, GemvMethod::Auto).is_err());
    assert!(matvec(&a, &Tensor::zeros(&[4, 1]).unwrap(), GemvMethod::Auto).is_err());
}

#[test]
fn tensors_can_be_shared_across_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Tensor<f32>>();

    let mut rng = Rng::new(9);
    let a = random(&[256, 512], &mut rng);
    let xs: Vec<_> = (0..8).map(|_| random(&[512], &mut rng)).collect();
    let results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> =
            xs.iter().map(|x| s.spawn(|| matvec(&a, x, GemvMethod::Auto).unwrap())).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (x, y) in xs.iter().zip(&results) {
        assert!(close(y, &ref_matvec(&a, x), 512));
    }
}