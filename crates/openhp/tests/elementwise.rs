//! Element-wise ops and reductions, checked against plain loops over `get`.

mod common;

use common::Rng;
use openhp::ops::{self, BinaryOp, ReduceOp, UnaryOp};
use openhp::{Error, Float, Tensor};

const BINARY: [BinaryOp; 6] =
    [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div, BinaryOp::Max, BinaryOp::Min];

const UNARY: [UnaryOp; 8] = [
    UnaryOp::Neg,
    UnaryOp::Abs,
    UnaryOp::Exp,
    UnaryOp::Log,
    UnaryOp::Sqrt,
    UnaryOp::Tanh,
    UnaryOp::Sigmoid,
    UnaryOp::Relu,
];

fn random<T: Float>(shape: &[usize], rng: &mut Rng) -> Tensor<T> {
    let n = shape.iter().product();
    let data: Vec<T> = (0..n).map(|_| T::from_f64(f64::from(rng.uniform()) * 4.0)).collect();
    Tensor::from_slice(&data, shape).unwrap()
}

fn unravel(mut i: usize, shape: &[usize]) -> Vec<usize> {
    let mut index = vec![0; shape.len()];
    for d in (0..shape.len()).rev() {
        index[d] = i % shape[d];
        i /= shape[d];
    }
    index
}

fn source(t_shape: &[usize], index: &[usize]) -> Vec<usize> {
    let lead = index.len() - t_shape.len();
    t_shape.iter().enumerate().map(|(d, &n)| if n == 1 { 0 } else { index[lead + d] }).collect()
}

fn ref_binary(op: BinaryOp, x: f64, y: f64) -> f64 {
    match op {
        BinaryOp::Add => x + y,
        BinaryOp::Sub => x - y,
        BinaryOp::Mul => x * y,
        BinaryOp::Div => x / y,
        BinaryOp::Max => if x > y || x.is_nan() { x } else { y },
        BinaryOp::Min => if x < y || x.is_nan() { x } else { y },
        _ => unreachable!(),
    }
}

fn ref_unary(op: UnaryOp, x: f64) -> f64 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        UnaryOp::Relu => if x < 0.0 { 0.0 } else { x },
        _ => unreachable!(),
    }
}

fn same(x: f64, y: f64) -> bool {
    x == y || (x.is_nan() && y.is_nan())
}

fn eps<T: Float>() -> f64 {
    if T::NAME == "f32" { f64::from(f32::EPSILON) } else { f64::EPSILON }
}

fn close<T: Float>(got: f64, want: f64) -> bool {
    same(got, want) || (got - want).abs() <= 8.0 * eps::<T>() * want.abs().max(1e-30)
}

fn check_binary<T: Float>(a: &Tensor<T>, b: &Tensor<T>, want_shape: &[usize]) {
    for op in BINARY {
        let c = ops::binary(op, a, b).unwrap();
        assert_eq!(c.shape(), want_shape, "{op:?} {:?} {:?}", a.shape(), b.shape());
        for (i, got) in c.to_vec().into_iter().enumerate() {
            let index = unravel(i, want_shape);
            let x = a.get(&source(a.shape(), &index)).unwrap().to_f64();
            let y = b.get(&source(b.shape(), &index)).unwrap().to_f64();
            let want = T::from_f64(ref_binary(op, x, y)).to_f64();
            assert!(same(got.to_f64(), want), "{op:?} {:?} {:?} at {index:?}", a.shape(), b.shape());
        }
    }
}

const SHAPES: &[(&[usize], &[usize], &[usize])] = &[
    (&[5], &[5], &[5]),
    (&[37], &[37], &[37]),
    (&[2, 3], &[3], &[2, 3]),
    (&[2, 3], &[2, 1], &[2, 3]),
    (&[2, 1], &[1, 3], &[2, 3]),
    (&[3], &[4, 1], &[4, 3]),
    (&[4, 1, 3], &[5, 1], &[4, 5, 3]),
    (&[6, 7, 9], &[6, 7, 9], &[6, 7, 9]),
    (&[2, 3, 4, 5], &[1, 3, 1, 5], &[2, 3, 4, 5]),
    (&[17, 33], &[], &[17, 33]),
    (&[], &[17, 33], &[17, 33]),
    (&[], &[], &[]),
    (&[1], &[], &[1]),
    (&[0, 3], &[3], &[0, 3]),
    (&[3, 0], &[3, 1], &[3, 0]),
];

fn binary_broadcasts<T: Float>() {
    let mut rng = Rng::new(31);
    for &(sa, sb, sc) in SHAPES {
        let a = random::<T>(sa, &mut rng);
        let b = random::<T>(sb, &mut rng);
        check_binary(&a, &b, sc);
    }
}

#[test]
fn binary_broadcasts_f32() {
    binary_broadcasts::<f32>();
}

#[test]
fn binary_broadcasts_f64() {
    binary_broadcasts::<f64>();
}

#[test]
fn binary_reads_transposed_views() {
    let mut rng = Rng::new(32);
    let a = random::<f32>(&[9, 13], &mut rng);
    let b = random::<f32>(&[13, 9], &mut rng);
    let bt = b.transpose(0, 1).unwrap();
    check_binary(&a, &bt, &[9, 13]);
    check_binary(&bt, &a, &[9, 13]);
    check_binary(&bt, &bt, &[9, 13]);

    let row = random::<f32>(&[1, 9], &mut rng).transpose(0, 1).unwrap();
    check_binary(&bt, &row, &[9, 13]);

    let c = random::<f64>(&[4, 5, 6], &mut rng);
    let ct = c.transpose(0, 2).unwrap();
    let d = random::<f64>(&[5, 1], &mut rng);
    check_binary(&ct, &d, &[6, 5, 4]);
}

#[test]
fn binary_rejects_shapes_that_dont_broadcast() {
    let a = Tensor::<f32>::zeros(&[2, 3]).unwrap();
    for shape in [&[2][..], &[3, 3], &[4, 3, 2]] {
        let b = Tensor::<f32>::zeros(shape).unwrap();
        assert!(matches!(a.add(&b), Err(Error::ShapeMismatch { .. })), "{shape:?}");
        assert!(matches!(b.mul(&a), Err(Error::ShapeMismatch { .. })), "{shape:?}");
    }
}

#[test]
fn max_and_min_propagate_nan() {
    let a = Tensor::from_slice(&[f32::NAN, 1.0, 2.0, f32::NAN], &[4]).unwrap();
    let b = Tensor::from_slice(&[0.0, f32::NAN, 1.0, f32::NAN], &[4]).unwrap();
    for c in [a.maximum(&b).unwrap(), a.minimum(&b).unwrap()] {
        let v = c.to_vec();
        assert!(v[0].is_nan() && v[1].is_nan() && !v[2].is_nan() && v[3].is_nan(), "{v:?}");
    }
}

#[test]
fn methods_match_the_ops() {
    let mut rng = Rng::new(33);
    let a = random::<f32>(&[3, 4], &mut rng);
    let b = random::<f32>(&[4], &mut rng);
    assert_eq!(a.add(&b).unwrap().to_vec(), ops::binary(BinaryOp::Add, &a, &b).unwrap().to_vec());
    assert_eq!(a.div(&b).unwrap().to_vec(), ops::binary(BinaryOp::Div, &a, &b).unwrap().to_vec());

    let plus = a.add_scalar(1.5).unwrap().to_vec();
    let times = a.mul_scalar(-2.0).unwrap().to_vec();
    for (i, &x) in a.to_vec().iter().enumerate() {
        assert_eq!(plus[i], x + 1.5);
        assert_eq!(times[i], x * -2.0);
    }
}

fn unary_matches_std<T: Float>() {
    let mut rng = Rng::new(34);
    for n in [0, 1, 3, 7, 8, 9, 31, 1000] {
        let x = random::<T>(&[n], &mut rng);
        for op in UNARY {
            let y = ops::unary(op, &x).unwrap();
            assert_eq!(y.shape(), &[n]);
            for (&xi, yi) in x.to_vec().iter().zip(y.to_vec()) {
                let want = ref_unary(op, xi.to_f64());
                assert!(close::<T>(yi.to_f64(), want), "{op:?}({xi:?}) = {yi:?}, want {want}");
            }
        }
    }
}

#[test]
fn unary_matches_std_f32() {
    unary_matches_std::<f32>();
}

#[test]
fn unary_matches_std_f64() {
    unary_matches_std::<f64>();
}

#[test]
fn unary_edge_cases() {
    let x = Tensor::from_slice(&[-1000.0f64, 1000.0, 0.0, -0.0, f64::NAN, -1.0], &[6]).unwrap();
    let s = x.sigmoid().unwrap().to_vec();
    assert_eq!(&s[..4], &[0.0, 1.0, 0.5, 0.5], "sigmoid mustn't overflow to NaN");
    assert!(s[4].is_nan());

    let r = x.relu().unwrap().to_vec();
    assert_eq!(&r[..4], &[0.0, 1000.0, 0.0, 0.0]);
    assert!(r[4].is_nan(), "relu passes NaN through");

    let l = x.log().unwrap().to_vec();
    assert_eq!(l[2], f64::NEG_INFINITY);
    assert!(l[5].is_nan());
}

#[test]
fn unary_keeps_shape_and_reads_views() {
    let mut rng = Rng::new(35);
    let a = random::<f32>(&[5, 7], &mut rng).transpose(0, 1).unwrap();
    let y = a.abs().unwrap();
    assert_eq!(y.shape(), &[7, 5]);
    for i in 0..7 {
        for j in 0..5 {
            assert_eq!(y[[i, j]], a[[i, j]].abs());
        }
    }
    let s = Tensor::scalar(-2.0f32).neg().unwrap();
    assert_eq!(s.ndim(), 0);
    assert_eq!(s.item().unwrap(), 2.0);
}

fn ref_reduce<T: Float>(op: ReduceOp, x: &Tensor<T>, axis: usize) -> Vec<f64> {
    let shape = x.shape();
    let out_shape: Vec<usize> = shape.iter().enumerate().filter(|&(d, _)| d != axis).map(|(_, &n)| n).collect();
    let len = out_shape.iter().product();
    (0..len)
        .map(|i| {
            let mut index = unravel(i, &out_shape);
            index.insert(axis, 0);
            let values = (0..shape[axis]).map(|k| {
                index[axis] = k;
                x.get(&index).unwrap().to_f64()
            });
            match op {
                ReduceOp::Sum => values.sum(),
                ReduceOp::Max => values.reduce(|m, v| if m.is_nan() || m >= v { m } else { v }).unwrap(),
                ReduceOp::Min => values.reduce(|m, v| if m.is_nan() || m <= v { m } else { v }).unwrap(),
                _ => unreachable!(),
            }
        })
        .collect()
}

fn reduce_matches_reference<T: Float>() {
    let mut rng = Rng::new(36);
    for shape in [&[1][..], &[7], &[100], &[3, 5], &[4, 1, 6], &[2, 3, 4, 5], &[33, 65], &[0, 4], &[4, 0, 3]] {
        let x = random::<T>(shape, &mut rng);
        for axis in 0..shape.len() {
            let n = shape[axis];
            let out_len: usize = shape.iter().enumerate().filter(|&(d, _)| d != axis).map(|(_, &d)| d).product();
            for op in [ReduceOp::Sum, ReduceOp::Max, ReduceOp::Min] {
                if n == 0 && op != ReduceOp::Sum && out_len > 0 {
                    assert!(matches!(ops::reduce(op, &x, axis, false), Err(Error::ShapeMismatch { .. })));
                    continue;
                }
                let got = ops::reduce(op, &x, axis, false).unwrap();
                let want = ref_reduce(op, &x, axis);
                assert_eq!(got.len(), want.len());
                let tol = if op == ReduceOp::Sum { 4.0 * n as f64 * eps::<T>() } else { 0.0 };
                for (g, w) in got.to_vec().iter().zip(&want) {
                    let g = g.to_f64();
                    assert!((g - w).abs() <= tol, "{op:?} {shape:?} axis {axis}: {g} vs {w}");
                }

                let kept = ops::reduce(op, &x, axis, true).unwrap();
                let mut kept_shape = shape.to_vec();
                kept_shape[axis] = 1;
                assert_eq!(kept.shape(), &kept_shape[..]);
                assert_eq!(kept.to_vec(), got.to_vec());
            }
        }
    }
}

#[test]
fn reduce_matches_reference_f32() {
    reduce_matches_reference::<f32>();
}

#[test]
fn reduce_matches_reference_f64() {
    reduce_matches_reference::<f64>();
}

#[test]
fn whole_tensor_reductions() {
    let x = Tensor::from_slice(&[1.0f64, -2.0, 3.5, 4.0, 0.5, -1.0], &[2, 3]).unwrap();
    let s = x.sum().unwrap();
    assert_eq!(s.ndim(), 0);
    assert_eq!(s.item().unwrap(), 6.0);
    assert_eq!(x.max().unwrap().item().unwrap(), 4.0);
    assert_eq!(x.min().unwrap().item().unwrap(), -2.0);
    assert_eq!(x.mean().unwrap().item().unwrap(), 1.0);
    assert_eq!(x.transpose(0, 1).unwrap().sum().unwrap().item().unwrap(), 6.0);

    assert_eq!(x.sum_axis(0, false).unwrap().to_vec(), [5.0, -1.5, 2.5]);
    assert_eq!(x.mean_axis(1, true).unwrap().to_vec(), [2.5 / 3.0, 3.5 / 3.0]);
    assert_eq!(x.mean_axis(1, true).unwrap().shape(), &[2, 1]);
    assert_eq!(x.max_axis(1, false).unwrap().to_vec(), [3.5, 4.0]);
    assert_eq!(x.min_axis(0, false).unwrap().to_vec(), [1.0, -2.0, -1.0]);

    let centred = x.sub(&x.mean_axis(1, true).unwrap()).unwrap();
    for row in centred.sum_axis(1, false).unwrap().to_vec() {
        assert!(row.abs() < 1e-15);
    }

    assert_eq!(Tensor::scalar(7.0f32).sum().unwrap().item().unwrap(), 7.0);
}

#[test]
fn reduction_errors() {
    let x = Tensor::<f32>::zeros(&[2, 3]).unwrap();
    assert!(matches!(x.sum_axis(2, false), Err(Error::DimOutOfRange { dim: 2, ndim: 2 })));
    assert!(matches!(Tensor::scalar(1.0f32).sum_axis(0, false), Err(Error::DimOutOfRange { .. })));

    let empty = Tensor::<f32>::zeros(&[0]).unwrap();
    assert_eq!(empty.sum().unwrap().item().unwrap(), 0.0);
    assert!(matches!(empty.max(), Err(Error::ShapeMismatch { .. })));
    assert!(matches!(empty.min(), Err(Error::ShapeMismatch { .. })));
    assert!(empty.mean().unwrap().item().unwrap().is_nan());

    let empty_axis = Tensor::<f32>::zeros(&[3, 0]).unwrap();
    assert_eq!(empty_axis.sum_axis(1, false).unwrap().to_vec(), [0.0; 3]);
    assert!(empty_axis.max_axis(1, false).is_err());
    assert_eq!(empty_axis.max_axis(0, false).unwrap().shape(), &[0]);

    assert!(matches!(x.item(), Err(Error::LengthMismatch { expected: 1, actual: 6 })));
}

#[test]
fn max_and_min_reductions_propagate_nan() {
    let x = Tensor::from_slice(&[1.0f32, f32::NAN, 3.0, 2.0, 5.0, 4.0], &[2, 3]).unwrap();
    assert!(x.max().unwrap().item().unwrap().is_nan());
    assert!(x.min().unwrap().item().unwrap().is_nan());
    let rows = x.max_axis(1, false).unwrap().to_vec();
    assert!(rows[0].is_nan());
    assert_eq!(rows[1], 5.0);
}