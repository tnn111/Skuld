//! Threads: how many a run may use, and helpers that run independent work side by side. Results never
//! depend on the number of threads: each piece of work is computed exactly as one thread computes it, and the results
//! are combined in a fixed order.
//!
//! A run may start `--threads` - 1 threads besides its main thread. They are taken as permits: work offered while every
//! permit is in use (for instance the posterior's two passes inside a search that already runs three posteriors at
//! once) runs on the thread that offered it, so nesting never starts more threads than allowed.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Threads a run may still start (the main thread not counted).
static SPARE: AtomicUsize = AtomicUsize::new(0);

/// Threads a run may use in all.
static THREADS: AtomicUsize = AtomicUsize::new(1);

/// Allow `n` threads in all (at least 1).
pub fn set_threads(n: usize) {
    THREADS.store(n.max(1), Ordering::SeqCst);
    SPARE.store(n.max(1) - 1, Ordering::SeqCst);
}

/// The threads a run may use in all (`--threads`).
pub fn threads() -> usize {
    THREADS.load(Ordering::SeqCst)
}

/// A spare thread, given back when dropped.
struct Permit;

impl Drop for Permit {
    fn drop(&mut self) {
        SPARE.fetch_add(1, Ordering::SeqCst);
    }
}

fn permit() -> Option<Permit> {
    // fetch_update, not its new name try_update, so that older compilers build it too
    #[allow(deprecated)]
    let taken = SPARE.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
    taken.ok().map(|_| Permit)
}

/// The calling thread's share of the threads, lent while it only waits for another thread (gate.rs): taken back when
/// the guard drops, once a thread is free again (the one waited for gives its own back when it ends).
pub struct Lent;

pub fn lend() -> Lent {
    SPARE.fetch_add(1, Ordering::SeqCst);
    Lent
}

impl Drop for Lent {
    fn drop(&mut self) {
        while permit().map(std::mem::forget).is_none() {
            std::thread::yield_now();
        }
    }
}

/// `a()` and `b()`, side by side when a thread is spare.
pub fn join<RA: Send, RB: Send>(a: impl FnOnce() -> RA + Send, b: impl FnOnce() -> RB + Send) -> (RA, RB) {
    let Some(p) = permit() else {
        return (a(), b());
    };
    std::thread::scope(|s| {
        let hb = s.spawn(move || {
            let r = b();
            drop(p);
            r
        });
        let ra = a();
        (ra, hb.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
    })
}

/// `f()` on a thread of its own when one is spare (None otherwise), for work that may outlive the caller's scope; the
/// thread is given back when `f` returns.
pub fn spawn<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> Option<std::thread::JoinHandle<R>> {
    let p = permit()?;
    Some(std::thread::spawn(move || {
        let r = f();
        drop(p);
        r
    }))
}

/// `f` of every item, in item order; the items are split into consecutive runs, one per thread that is spare (and the
/// calling thread), each run computed in order.
pub fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let mut permits = Vec::new();
    while permits.len() + 1 < items.len() {
        match permit() {
            Some(p) => permits.push(p),
            None => break,
        }
    }
    if permits.is_empty() {
        return items.iter().map(&f).collect();
    }
    let size = items.len().div_ceil(permits.len() + 1);
    let f = &f;
    std::thread::scope(|s| {
        let mut runs = items.chunks(size);
        let first = runs.next().unwrap_or_default();
        let handles: Vec<_> = runs
            .zip(permits)
            .map(|(run, p)| {
                s.spawn(move || {
                    let r: Vec<R> = run.iter().map(f).collect();
                    drop(p);
                    r
                })
            })
            .collect();
        let mut out: Vec<R> = first.iter().map(f).collect();
        for h in handles {
            out.extend(h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        }
        out
    })
}

/// `f` of every item, handed to `sink` in item order as the results come in. The items are taken one at a time, in
/// order, by the spare threads and by one more in the calling thread's place, which only hands the results on, so items
/// of uneven size keep every thread busy; an item is taken only while fewer than `window` results wait to be handed on.
/// The results and their order are those of `map` (static runs with a barrier every 64 items would leave threads idle
/// on inputs of contigs of uneven length).
pub fn map_ordered<T: Sync, R: Send>(items: &[T], window: usize, f: impl Fn(&T) -> R + Sync, mut sink: impl FnMut(R)) {
    use std::collections::BTreeMap;
    use std::sync::{Condvar, Mutex};
    let n = items.len();
    let mut permits = Vec::new();
    while permits.len() + 1 < n {
        match permit() {
            Some(p) => permits.push(p),
            None => break,
        }
    }
    if permits.is_empty() {
        for x in items {
            sink(f(x));
        }
        return;
    }
    struct State<R> {
        next: usize,
        handed: usize,
        done: BTreeMap<usize, R>,
        failed: bool,
    }
    let state = Mutex::new(State { next: 0, handed: 0, done: BTreeMap::new(), failed: false });
    let cv = Condvar::new();
    let window = window.max(1);
    let lock = || state.lock().unwrap_or_else(|e| e.into_inner());
    // a worker that panics says so on its way out, so that the results are not waited for
    struct Failing<'a, R>(&'a Mutex<State<R>>, &'a Condvar);
    impl<R> Drop for Failing<'_, R> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                self.0.lock().unwrap_or_else(|e| e.into_inner()).failed = true;
                self.1.notify_all();
            }
        }
    }
    let work = || {
        let _failing = Failing(&state, &cv);
        loop {
            let k = {
                let mut st = lock();
                while st.next < n && st.next >= st.handed + window && !st.failed {
                    st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                if st.next >= n || st.failed {
                    return;
                }
                st.next += 1;
                st.next - 1
            };
            let r = f(&items[k]);
            lock().done.insert(k, r);
            cv.notify_all();
        }
    };
    let work = &work;
    std::thread::scope(|s| {
        let handles: Vec<_> = permits
            .into_iter()
            .map(Some)
            .chain(std::iter::once(None))
            .map(|p| {
                s.spawn(move || {
                    work();
                    drop(p);
                })
            })
            .collect();
        for k in 0..n {
            let r = {
                let mut st = lock();
                loop {
                    if let Some(r) = st.done.remove(&k) {
                        break Some(r);
                    }
                    if st.failed {
                        break None;
                    }
                    st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            };
            let Some(r) = r else { break };
            lock().handed = k + 1;
            cv.notify_all();
            sink(r);
        }
        for h in handles {
            h.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_ordered_keeps_the_order() {
        set_threads(4);
        let items: Vec<u64> = (0..500).collect();
        // uneven work, so that later items often finish first
        let f = |&x: &u64| -> u64 { (0..(x % 7) * 2000).fold(x, |a, b| a.wrapping_mul(31).wrapping_add(b)) };
        let want: Vec<u64> = items.iter().map(f).collect();
        for window in [1, 3, 64] {
            let mut got = Vec::new();
            map_ordered(&items, window, f, |r| got.push(r));
            assert_eq!(got, want, "window {window}");
        }
        set_threads(1);
        let mut got = Vec::new();
        map_ordered(&items, 64, f, |r| got.push(r));
        assert_eq!(got, want);
    }
}
