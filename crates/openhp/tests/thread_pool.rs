//! The thread pool: every index runs exactly once, whatever the sizes,
//! nesting, concurrent callers or panics.

use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use openhp::runtime::ThreadPool;

fn check_covers(pool: &ThreadPool, n: usize, grain: usize) {
    let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    pool.parallel_for(n, grain, |range| {
        assert!(range.start < range.end && range.end <= n);
        for i in range {
            hits[i].fetch_add(1, Ordering::Relaxed);
        }
    });
    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "n={n} grain={grain}");
}

#[test]
fn every_index_runs_exactly_once() {
    for threads in [0, 1, 2, 3, 8] {
        let pool = ThreadPool::new(threads);
        assert_eq!(pool.threads(), threads.max(1));
        for n in [0, 1, 2, 7, 64, 1000, 100_003] {
            for grain in [0, 1, 3, 100, 1_000_000] {
                check_covers(&pool, n, grain);
            }
        }
    }
}

#[test]
fn chunks_respect_the_grain() {
    let pool = ThreadPool::new(4);
    let shortest = AtomicUsize::new(usize::MAX);
    pool.parallel_for(10_000, 300, |range| {
        if range.end != 10_000 {
            shortest.fetch_min(range.len(), Ordering::Relaxed);
        }
    });
    assert!(shortest.load(Ordering::Relaxed) >= 300);
}

#[test]
fn work_is_shared_between_threads() {
    let pool = ThreadPool::new(4);
    let names = Mutex::new(std::collections::HashSet::new());
    pool.parallel_for(64, 1, |_| {
        thread::sleep(std::time::Duration::from_millis(2));
        names.lock().unwrap().insert(thread::current().id());
    });
    assert!(names.into_inner().unwrap().len() > 1);
}

#[test]
fn parallel_for_mut_gives_out_disjoint_pieces() {
    let pool = ThreadPool::new(5);
    for (len, unit) in [(0, 3), (1, 1), (10, 3), (1000, 7), (100_000, 64)] {
        let mut data = vec![0usize; len];
        pool.parallel_for_mut(&mut data, unit, 1, |start, piece| {
            assert_eq!(start % unit, 0);
            for (i, x) in piece.iter_mut().enumerate() {
                *x += start + i + 1;
            }
        });
        assert!(data.iter().enumerate().all(|(i, &x)| x == i + 1), "len={len} unit={unit}");
    }
}

#[test]
fn nested_calls_run_inline_instead_of_deadlocking() {
    let pool = ThreadPool::new(4);
    let total = AtomicUsize::new(0);
    pool.parallel_for(8, 1, |outer| {
        for _ in outer {
            pool.parallel_for(100, 1, |inner| {
                total.fetch_add(inner.len(), Ordering::Relaxed);
            });
        }
    });
    assert_eq!(total.load(Ordering::Relaxed), 800);
}

#[test]
fn many_threads_can_share_one_pool() {
    let pool = ThreadPool::new(4);
    thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for n in [10, 1000, 50_000] {
                    check_covers(&pool, n, 1);
                }
            });
        }
    });
}

#[test]
fn panics_reach_the_caller_and_the_pool_keeps_working() {
    let pool = ThreadPool::new(4);
    for _ in 0..20 {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for(1000, 1, |range| {
                if range.contains(&500) {
                    panic!("boom");
                }
            });
        }));
        let payload = result.expect_err("the panic must reach the caller");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"boom"));
        check_covers(&pool, 10_000, 1);
    }
}

#[test]
fn pools_shut_down_cleanly() {
    for _ in 0..200 {
        let pool = ThreadPool::new(3);
        check_covers(&pool, 100, 1);
    }
    let idle = ThreadPool::new(8);
    drop(idle);
}

#[test]
fn the_global_pool_exists() {
    assert!(ThreadPool::global().threads() >= 1);
    check_covers(ThreadPool::global(), 12_345, 1);
}