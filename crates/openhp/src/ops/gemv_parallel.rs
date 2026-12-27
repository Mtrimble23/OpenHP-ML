//! Multithreaded GEMV: how `y = A x` and `y = x A` are split across threads.

use alloc::vec;

use crate::kernels;
use crate::runtime::ThreadPool;
use crate::Float;

pub(crate) const THREAD_GRAIN_WORK: usize = 1 << 18;

const VECMAT_COLS_UNIT: usize = 32;

pub(crate) fn matvec<T: Float>(pool: &ThreadPool, a: &[T], x: &[T], y: &mut [T]) {
    if a.is_empty() {
        return kernels::matvec(kernels::Technique::Blocked, a, x, y); // nothing to split
    }
    let row_units = y.len().div_ceil(kernels::matvec_row_block());
    if 2 * row_units >= pool.threads() {
        matvec_split_rows(pool, a, x, y);
    } else {
        matvec_split_cols(pool, a, x, y);
    }
}

pub(crate) fn vecmat<T: Float>(pool: &ThreadPool, x: &[T], a: &[T], y: &mut [T]) {
    if a.is_empty() {
        return kernels::vecmat(kernels::Technique::Blocked, x, a, y); // nothing to split
    }
    if x.len() >= y.len() {
        vecmat_split_rows(pool, x, a, y);
    } else {
        vecmat_split_cols(pool, x, a, y);
    }
}

fn matvec_split_rows<T: Float>(pool: &ThreadPool, a: &[T], x: &[T], y: &mut [T]) {
    let n = x.len();
    let rows = kernels::matvec_row_block();
    let grain = (THREAD_GRAIN_WORK / (rows * n.max(1))).max(1);
    pool.parallel_for_mut(y, rows, grain, |r0, y_part| {
        let r1 = r0 + y_part.len();
        kernels::matvec_rows(&a[r0 * n..r1 * n], n, x, y_part);
    });
}

fn matvec_split_cols<T: Float>(pool: &ThreadPool, a: &[T], x: &[T], y: &mut [T]) {
    let (m, n) = (y.len(), x.len());
    let plan = SplitPlan::new(n, m * n, VECMAT_COLS_UNIT, pool.threads());
    if plan.parts == 1 {
        return kernels::matvec_rows(a, n, x, y);
    }
    let mut partial = vec![T::ZERO; plan.parts * m];
    pool.parallel_for_mut(&mut partial, m, 1, |start, parts| {
        for (i, y_part) in parts.chunks_mut(m).enumerate() {
            let (c0, c1) = plan.range(start / m + i, n);
            kernels::matvec_rows(&a[c0..], n, &x[c0..c1], y_part);
        }
    });
    sum_partials(&partial, y);
}

fn vecmat_split_cols<T: Float>(pool: &ThreadPool, x: &[T], a: &[T], y: &mut [T]) {
    let (m, n) = (x.len(), y.len());
    let grain = (THREAD_GRAIN_WORK / (VECMAT_COLS_UNIT * m.max(1))).max(1);
    pool.parallel_for_mut(y, VECMAT_COLS_UNIT, grain, |c0, y_part| {
        kernels::vecmat_cols(x, &a[c0..], n, y_part);
    });
}

fn vecmat_split_rows<T: Float>(pool: &ThreadPool, x: &[T], a: &[T], y: &mut [T]) {
    let (m, n) = (x.len(), y.len());
    let plan = SplitPlan::new(m, m * n, kernels::vecmat_row_block(), pool.threads());
    if plan.parts == 1 {
        return kernels::vecmat_cols(x, a, n, y);
    }
    let mut partial = vec![T::ZERO; plan.parts * n];
    pool.parallel_for_mut(&mut partial, n, 1, |start, parts| {
        for (i, y_part) in parts.chunks_mut(n).enumerate() {
            let (r0, r1) = plan.range(start / n + i, m);
            kernels::vecmat_cols(&x[r0..r1], &a[r0 * n..r1 * n], n, y_part);
        }
    });
    sum_partials(&partial, y);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SplitPlan {
    parts: usize,
    step: usize,
}

impl SplitPlan {
    fn new(length: usize, work: usize, align: usize, threads: usize) -> Self {
        let parts = (threads * 4).min(work / THREAD_GRAIN_WORK).max(1);
        let step = length.div_ceil(parts).next_multiple_of(align).max(1);
        Self { parts: length.div_ceil(step).max(1), step }
    }

    fn range(&self, p: usize, length: usize) -> (usize, usize) {
        let start = p * self.step;
        (start, (start + self.step).min(length))
    }
}

fn sum_partials<T: Float>(partial: &[T], y: &mut [T]) {
    let mut parts = partial.chunks_exact(y.len());
    y.copy_from_slice(parts.next().expect("at least one part"));
    for part in parts {
        for (yi, &pi) in y.iter_mut().zip(part) {
            *yi += pi;
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::kernels::Technique;

    fn trits<T: Float>(n: usize, seed: u64) -> Vec<T> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                T::from_f64(((s >> 33) % 3) as f64 - 1.0)
            })
            .collect()
    }

    #[test]
    fn every_split_matches_the_single_threaded_kernel() {
        check_splits::<f32>();
        check_splits::<f64>();
    }

    fn check_splits<T: Float>() {
        let pools: Vec<_> = [1, 2, 3, 5, 8].map(ThreadPool::new).into();
        let shapes = [
            (0, 7), (7, 0), (0, 1_000_001), (1_000_001, 0), (1, 1), (5, 3), (3, 100_003), (100_003, 3),
            (1, 1_000_001), (1_000_001, 1), (517, 1031), (2048, 2048),
        ];
        for (m, n) in shapes {
            let a = trits::<T>(m * n, 1);
            let (xn, xm) = (trits::<T>(n, 2), trits::<T>(m, 3));
            let mut want_mv = vec![T::ZERO; m];
            let mut want_vm = vec![T::ZERO; n];
            kernels::matvec(Technique::Blocked, &a, &xn, &mut want_mv);
            kernels::vecmat(Technique::Blocked, &xm, &a, &mut want_vm);
            for pool in &pools {
                let mut y = vec![T::from_f64(f64::NAN); m];
                matvec(pool, &a, &xn, &mut y);
                assert_eq!(y, want_mv, "{} matvec {m}x{n} on {} threads", T::NAME, pool.threads());
                let mut y = vec![T::from_f64(f64::NAN); n];
                vecmat(pool, &xm, &a, &mut y);
                assert_eq!(y, want_vm, "{} vecmat {m}x{n} on {} threads", T::NAME, pool.threads());
            }
        }
    }

    #[test]
    fn split_plan() {
        assert_eq!(SplitPlan::new(1000, 1000, 8, 16).parts, 1);
        let plan = SplitPlan::new(1_000_000, 64 * THREAD_GRAIN_WORK, 32, 8);
        assert_eq!(plan.step % 32, 0);
        assert!(plan.parts <= 32 && plan.parts * plan.step >= 1_000_000);
        assert_eq!(plan.range(plan.parts - 1, 1_000_000).1, 1_000_000);
    }
}