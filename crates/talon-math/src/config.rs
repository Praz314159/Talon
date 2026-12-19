//! Explicit runtime configuration and scoped thread-pool utilities.
//!
//! Library code never reads environment variables directly; callers pass a
//! [`ProverConfig`] (or use [`with_threads`]) to control parallelism cleanly.

use std::cell::Cell;

thread_local! {
    static THREAD_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Runtime execution configuration for provers and verifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProverConfig {
    /// Number of worker threads (`None` = use available hardware parallelism).
    pub threads: Option<usize>,
}

impl Default for ProverConfig {
    fn default() -> Self {
        Self { threads: None }
    }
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

/// Execute `f(i)` for `i in 0..n` across up to [`num_threads()`] scoped threads,
/// preserving index order with zero external thread-pool dependencies.
pub fn par_map_range<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let nt = num_threads().min(n);
    if nt <= 1 || n <= 1 {
        return (0..n).map(f).collect();
    }
    let chunk = (n + nt - 1) / nt;
    let f_ref = &f;
    let mut parts: Vec<Vec<T>> = Vec::with_capacity(nt);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for t in 0..nt {
            let start = t * chunk;
            if start >= n {
                break;
            }
            let end = (start + chunk).min(n);
            handles.push(s.spawn(move || (start..end).map(f_ref).collect::<Vec<T>>()));
        }
        for h in handles {
            parts.push(h.join().expect("worker thread panicked"));
        }
    });
    let mut out = Vec::with_capacity(n);
    for mut p in parts {
        out.append(&mut p);
    }
    out
}

/// Execute `f(chunk_idx, slice)` in parallel across exact fixed-size chunks of `data`.
pub fn par_for_chunks_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    data: &mut [T],
    chunk_size: usize,
    f: F,
) {
    assert!(chunk_size > 0);
    let n_chunks = (data.len() + chunk_size - 1) / chunk_size;
    let nt = num_threads().min(n_chunks);
    if nt <= 1 || n_chunks <= 1 {
        for (idx, chunk) in data.chunks_mut(chunk_size).enumerate() {
            f(idx, chunk);
        }
        return;
    }
    let chunks_per_thread = (n_chunks + nt - 1) / nt;
    let f_ref = &f;
    std::thread::scope(|s| {
        for (ti, band) in data.chunks_mut(chunks_per_thread * chunk_size).enumerate() {
            let base_idx = ti * chunks_per_thread;
            s.spawn(move || {
                for (local, chunk) in band.chunks_mut(chunk_size).enumerate() {
                    f_ref(base_idx + local, chunk);
                }
            });
        }
    });
}
