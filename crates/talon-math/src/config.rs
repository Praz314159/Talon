//! Explicit runtime configuration and scoped thread-pool utilities.
//!
//! Library code never reads environment variables directly; callers pass a
//! [`ProverConfig`] (or use [`with_threads`]) to control parallelism cleanly.

use rayon::prelude::*;
use std::cell::Cell;

thread_local! {
    static THREAD_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Runtime execution configuration for provers and verifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ProverConfig {
    /// Number of worker threads (`None` = use available hardware parallelism).
    pub threads: Option<usize>,
}

impl ProverConfig {
    /// Use all available hardware threads.
    pub const fn auto() -> Self {
        Self { threads: None }
    }

    /// Pin execution to an explicit thread count (`>= 1`).
    pub fn with_threads(threads: usize) -> Self {
        Self {
            threads: Some(threads.max(1)),
        }
    }

    /// Resolve the active thread count.
    pub fn resolved_threads(&self) -> usize {
        self.threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            })
            .max(1)
    }
}

/// Run closure `f` with an explicit scoped thread count on the current thread.
pub fn with_threads<R>(threads: Option<usize>, f: impl FnOnce() -> R) -> R {
    let prev = THREAD_OVERRIDE.with(|c| c.replace(threads.map(|n| n.max(1))));
    struct Guard(Option<usize>);
    impl Drop for Guard {
        fn drop(&mut self) {
            THREAD_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let _guard = Guard(prev);
    f()
}

/// Current active thread count (respecting any active [`with_threads`] scope).
#[inline]
pub fn num_threads() -> usize {
    THREAD_OVERRIDE.with(|c| {
        if let Some(n) = c.get() {
            return n;
        }
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    })
}

/// Execute two independent closures in parallel using the persistent rayon pool
/// (or sequentially when `num_threads() <= 1`).
#[inline]
pub fn par_join<A, B, FA, FB>(fa: FA, fb: FB) -> (A, B)
where
    A: Send,
    B: Send,
    FA: FnOnce() -> A + Send,
    FB: FnOnce() -> B + Send,
{
    if num_threads() <= 1 {
        (fa(), fb())
    } else {
        rayon::join(fa, fb)
    }
}

/// Execute three independent closures in parallel using the persistent rayon pool
/// (or sequentially when `num_threads() <= 1`).
#[inline]
pub fn par_join3<A, B, C, FA, FB, FC>(fa: FA, fb: FB, fc: FC) -> (A, B, C)
where
    A: Send,
    B: Send,
    C: Send,
    FA: FnOnce() -> A + Send,
    FB: FnOnce() -> B + Send,
    FC: FnOnce() -> C + Send,
{
    if num_threads() <= 1 {
        (fa(), fb(), fc())
    } else {
        let (a, (b, c)) = rayon::join(fa, || rayon::join(fb, fc));
        (a, b, c)
    }
}

/// Scoped worker handle backed by the persistent rayon thread pool (zero OS `pthread_create`),
/// falling back to direct sequential execution when `num_threads() <= 1`.
pub struct ParScope<'scope, 'env: 'scope> {
    inner: Option<&'scope rayon::Scope<'env>>,
}

impl<'scope, 'env: 'scope> ParScope<'scope, 'env> {
    #[inline]
    pub fn spawn<F: FnOnce() + Send + 'env>(&self, f: F) {
        if let Some(s) = self.inner {
            s.spawn(move |_| f());
        } else {
            f();
        }
    }
}

/// Run a scoped batch of parallel tasks on the persistent rayon pool (or sequentially if `num_threads() <= 1`).
#[inline]
pub fn par_scope<'env, R, F>(f: F) -> R
where
    F: FnOnce(&ParScope<'_, 'env>) -> R + Send,
    R: Send,
{
    if num_threads() <= 1 {
        let s = ParScope { inner: None };
        f(&s)
    } else {
        rayon::scope(|rs| {
            let s = ParScope { inner: Some(rs) };
            f(&s)
        })
    }
}

/// Execute `f(i)` for `i in 0..n` across the persistent rayon thread pool,
/// preserving index order and respecting [`with_threads`].
pub fn par_map_range<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let nt = num_threads().min(n);
    if nt <= 1 || n <= 1 {
        return (0..n).map(f).collect();
    }
    let f_ref = &f;
    (0..n).into_par_iter().map(f_ref).collect()
}

/// Execute `f(chunk_idx, slice)` in parallel across exact fixed-size chunks of `data`
/// using the persistent rayon thread pool.
pub fn par_for_chunks_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    data: &mut [T],
    chunk_size: usize,
    f: F,
) {
    assert!(chunk_size > 0);
    let n_chunks = data.len().div_ceil(chunk_size);
    let nt = num_threads().min(n_chunks);
    if nt <= 1 || n_chunks <= 1 {
        for (idx, chunk) in data.chunks_mut(chunk_size).enumerate() {
            f(idx, chunk);
        }
        return;
    }
    let f_ref = &f;
    data.par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(idx, chunk)| f_ref(idx, chunk));
}

/// Execute `f(chunk_idx, chunk_a, chunk_b)` in parallel across paired fixed-size chunks of
/// `a` and `b` using the persistent rayon thread pool, respecting [`with_threads`].
pub fn par_for_2chunks_mut<T: Send, F: Fn(usize, &mut [T], &mut [T]) + Sync>(
    a: &mut [T],
    b: &mut [T],
    chunk_size: usize,
    f: F,
) {
    assert!(chunk_size > 0);
    assert_eq!(a.len(), b.len());
    let n_chunks = a.len().div_ceil(chunk_size);
    let nt = num_threads().min(n_chunks);
    if nt <= 1 || n_chunks <= 1 {
        for (idx, (ca, cb)) in a
            .chunks_mut(chunk_size)
            .zip(b.chunks_mut(chunk_size))
            .enumerate()
        {
            f(idx, ca, cb);
        }
        return;
    }
    let f_ref = &f;
    a.par_chunks_mut(chunk_size)
        .zip(b.par_chunks_mut(chunk_size))
        .enumerate()
        .for_each(|(idx, (ca, cb))| f_ref(idx, ca, cb));
}
