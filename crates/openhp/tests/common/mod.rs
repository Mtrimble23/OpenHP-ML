//! Helpers shared by the integration tests.

#![allow(dead_code)] 

use openhp::Tensor;

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    pub fn trit(&mut self) -> f32 {
        (self.next_u64() % 3) as f32 - 1.0
    }
}

pub fn random(shape: &[usize], rng: &mut Rng) -> Tensor<f32> {
    let n = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| rng.uniform()).collect();
    Tensor::from_slice(&data, shape).unwrap()
}

pub fn small_ints(shape: &[usize], rng: &mut Rng) -> Tensor<f32> {
    let n = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| rng.trit()).collect();
    Tensor::from_slice(&data, shape).unwrap()
}

pub fn ref_matvec(a: &Tensor<f32>, x: &Tensor<f32>) -> Vec<f64> {
    let (m, n) = (a.shape()[0], a.shape()[1]);
    (0..m).map(|i| (0..n).map(|j| f64::from(a[[i, j]]) * f64::from(x[[j]])).sum()).collect()
}

pub fn ref_vecmat(x: &Tensor<f32>, a: &Tensor<f32>) -> Vec<f64> {
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let mut y = vec![0.0; n];
    for i in 0..m {
        for (j, yj) in y.iter_mut().enumerate() {
            *yj += f64::from(x[[i]]) * f64::from(a[[i, j]]);
        }
    }
    y
}

pub fn close(got: &Tensor<f32>, want: &[f64], sum_len: usize) -> bool {
    let tol = 1e-5 * (sum_len + 1) as f64;
    got.len() == want.len() && got.to_vec().iter().zip(want).all(|(&g, &w)| (f64::from(g) - w).abs() <= tol)
}