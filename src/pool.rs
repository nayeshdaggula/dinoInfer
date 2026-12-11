//! A small thread pool that lives as long as the model.
//!
//! Starting threads for every matrix product cost about 145 microseconds per
//! product in measurement, more than the product itself on small models.
//! Here the threads are started once and woken for each job.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Largest pool size.
const MAX_THREADS: usize = 64;

/// How long a thread keeps checking for work before it goes to sleep. Waking
/// a sleeping thread measured about as slow as starting one, and jobs arrive
/// microseconds apart while a token is being computed, so threads stay awake
/// across those gaps and sleep only when generation pauses.
const SPIN: Duration = Duration::from_micros(200);

#[derive(Clone, Copy)]
struct Job(*const (dyn Fn(usize) + Sync));

// SAFETY: the pointer is only dereferenced while `Pool::run` is blocked
// waiting for every worker to finish, so the closure it points to is alive;
// the closure is `Sync`, so calling it from several threads is allowed.
unsafe impl Send for Job {}

struct Shared {
    /// Raised by one for every job, so each worker runs each job once.
    round: AtomicU64,
    /// Workers that have not finished the current job.
    running: AtomicUsize,
    shutdown: AtomicBool,
    /// Changes to `round` and `job` happen under this lock, which is what
    /// makes sleeping on `wake` safe against a missed wake-up.
    job: Mutex<Option<Job>>,
    wake: Condvar,
    done: Condvar,
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// One job at a time, even if several sessions share the model.
    turn: Mutex<()>,
}

/// Marks a worker's job finished when dropped. A panic in a job would leave
/// the caller waiting forever on a closure that may be gone, so it ends the
/// process instead.
struct Finish<'a>(&'a Shared);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            std::process::abort();
        }
        if self.0.running.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Taking the lock means the caller is either not yet waiting and
            // will see zero, or already waiting and will get this signal.
            let _guard = self.0.job.lock().unwrap();
            self.0.done.notify_one();
        }
    }
}

/// Spin until `ready` is true or `SPIN` has passed. Returns whether it became true.
fn spin_until(ready: impl Fn() -> bool) -> bool {
    let start = Instant::now();
    loop {
        for _ in 0..64 {
            if ready() {
                return true;
            }
            std::hint::spin_loop();
        }
        if start.elapsed() > SPIN {
            return false;
        }
    }
}

fn worker(shared: &Shared, index: usize) {
    let mut seen = 0;
    loop {
        let changed = || shared.round.load(Ordering::Acquire) != seen || shared.shutdown.load(Ordering::Acquire);
        if !spin_until(changed) {
            let mut guard = shared.job.lock().unwrap();
            while !changed() {
                guard = shared.wake.wait(guard).unwrap();
            }
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        let job = {
            let guard = shared.job.lock().unwrap();
            seen = shared.round.load(Ordering::Acquire);
            guard.expect("a new round always carries a job")
        };
        let _finish = Finish(shared);
        // SAFETY: see `Job`. `run` keeps the closure alive until `_finish` drops.
        unsafe { (*job.0)(index) };
    }
}

impl Pool {
    /// A pool that runs jobs on `threads` threads: the caller plus `threads - 1` workers.
    pub fn new(threads: usize) -> Self {
        let threads = threads.clamp(1, MAX_THREADS);
        let shared = Arc::new(Shared {
            round: AtomicU64::new(0),
            running: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job: Mutex::new(None),
            wake: Condvar::new(),
            done: Condvar::new(),
        });
        let workers = (1..threads)
            .map(|index| {
                let shared = Arc::clone(&shared);
                std::thread::spawn(move || worker(&shared, index))
            })
            .collect();
        Self { shared, workers, turn: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Call `f(0)`, `f(1)`, ... `f(threads - 1)`, each on its own thread, and
    /// return when all have finished.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() {
            return f(0);
        }
        let turn = self.turn.lock().unwrap();
        let shared = &*self.shared;
        {
            let mut job = shared.job.lock().unwrap();
            // SAFETY: only erases the borrow's lifetime. This function does not
            // return until every worker has finished with the pointer.
            *job = Some(Job(unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), *const (dyn Fn(usize) + Sync)>(f) }));
            shared.running.store(self.workers.len(), Ordering::Release);
            shared.round.fetch_add(1, Ordering::AcqRel);
        }
        shared.wake.notify_all();
        // If the caller's part panics, the workers must still finish using
        // the borrowed closure before unwinding can drop it.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0)));
        let finished = || shared.running.load(Ordering::Acquire) == 0;
        if !spin_until(finished) {
            let mut guard = shared.job.lock().unwrap();
            while !finished() {
                guard = shared.done.wait(guard).unwrap();
            }
        }
        *shared.job.lock().unwrap() = None;
        drop(turn);
        if let Err(panic) = result {
            std::panic::resume_unwind(panic);
        }
    }
}

impl Pool {
    /// Call `f(row_index, row)` for every `width`-wide row of `data`, rows
    /// handed out to threads one at a time. For work done once per image or
    /// prompt; the per-token path in `model.rs` avoids the allocation here.
    pub fn for_each_row(&self, data: &mut [f32], width: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
        // The locks are never contended: each row is taken by one thread.
        let rows: Vec<Mutex<&mut [f32]>> = data.chunks_mut(width).map(Mutex::new).collect();
        let next = AtomicUsize::new(0);
        self.run(&|_| loop {
            let r = next.fetch_add(1, Ordering::Relaxed);
            let Some(row) = rows.get(r) else { break };
            f(r, &mut row.lock().unwrap());
        });
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let _guard = self.shared.job.lock().unwrap();
            self.shared.shutdown.store(true, Ordering::Release);
        }
        self.shared.wake.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Performance cores on Apple chips, asked of the system directly so it works
/// inside an iOS app as well as on a Mac. `None` on Intel Macs, which have
/// no such split.
#[cfg(target_vendor = "apple")]
fn apple_performance_cores() -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
    }
    let mut value: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    // SAFETY: `value` and `len` describe a valid 4-byte buffer, and the name is a C string.
    let status = unsafe { sysctlbyname(c"hw.perflevel0.physicalcpu".as_ptr(), (&raw mut value).cast(), &raw mut len, std::ptr::null_mut(), 0) };
    (status == 0 && value > 0).then_some(value as usize)
}

/// Memory other programs are not using right now, in bytes, when it can be
/// read: what a model can take without pushing them out to disk.
pub fn available_memory() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::{c_char, c_int, c_void};
        unsafe extern "C" {
            fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
        }
        // The share of memory free to use, 0-100, as Activity Monitor's
        // memory pressure graph shows it (free, plus file cache it can drop).
        let mut level: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        // SAFETY: `level` and `len` describe a valid 4-byte buffer, and the name is a C string.
        let status = unsafe { sysctlbyname(c"kern.memorystatus_level".as_ptr(), (&raw mut level).cast(), &raw mut len, std::ptr::null_mut(), 0) };
        (status == 0 && (1..=100).contains(&level)).then(|| physical_memory().map(|m| m / 100 * level as u64)).flatten()
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = text.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse().ok()?;
        Some((kb * 1024).min(physical_memory()?))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android")))]
    None
}

/// Run this process below normal priority: when the machine is otherwise
/// idle it still gets every core, but anything the user is doing comes
/// first, so a long generation does not make the rest of the system stutter.
pub fn lower_priority() {
    #[cfg(unix)]
    {
        use std::ffi::c_int;
        unsafe extern "C" {
            fn setpriority(which: c_int, who: u32, prio: c_int) -> c_int;
        }
        // PRIO_PROCESS (0) for this process (0); 10 is what `nice` uses.
        // SAFETY: plain system call with no pointers.
        let _ = unsafe { setpriority(0, 0, 10) };
    }
}

/// Physical memory of this device in bytes, when it can be read.
pub fn physical_memory() -> Option<u64> {
    #[cfg(target_vendor = "apple")]
    {
        use std::ffi::{c_char, c_int, c_void};
        unsafe extern "C" {
            fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
        }
        let mut value: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `value` and `len` describe a valid 8-byte buffer, and the name is a C string.
        let status = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut value).cast(), &raw mut len, std::ptr::null_mut(), 0) };
        (status == 0 && value > 0).then_some(value)
    }
    #[cfg(windows)]
    {
        // The layout Windows documents for GlobalMemoryStatusEx.
        #[repr(C)]
        struct MemoryStatus {
            length: u32,
            load: u32,
            total_physical: u64,
            rest: [u64; 6],
        }
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
        }
        let mut status = MemoryStatus { length: std::mem::size_of::<MemoryStatus>() as u32, load: 0, total_physical: 0, rest: [0; 6] };
        // SAFETY: `status` is a valid structure of the size it declares.
        let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) } != 0;
        (ok && status.total_physical > 0).then_some(status.total_physical)
    }
    #[cfg(not(any(target_vendor = "apple", windows)))]
    {
        // Linux and Android: "MemTotal:  16384256 kB"
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = text.lines().find(|l| l.starts_with("MemTotal:"))?.split_whitespace().nth(1)?.parse().ok()?;
        // A process limited by its control group (containers, some app
        // sandboxes) has only that much, whatever the machine holds: a
        // choice sized to the machine gets it killed. cgroup v2 only.
        let limit = std::fs::read_to_string("/proc/self/cgroup")
            .ok()
            .and_then(|t| t.lines().find_map(|l| l.strip_prefix("0::").map(str::to_owned)))
            .and_then(|path| std::fs::read_to_string(format!("/sys/fs/cgroup{}/memory.max", path.trim_end_matches('/'))).ok())
            .and_then(|t| t.trim().parse::<u64>().ok()); // "max" means no limit
        Some(limit.map_or(kb * 1024, |l| l.min(kb * 1024)))
    }
}

/// Number of fast cores: the ones worth giving work to. On chips that mix
/// fast and slow cores, splitting work evenly over all of them is slower than
/// using only the fast ones, because every job waits for its slowest part.
pub fn fast_cores() -> usize {
    let all = std::thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(target_vendor = "apple")]
    let detected = apple_performance_cores();
    #[cfg(not(target_vendor = "apple"))]
    let detected = {
        // Linux and Android: count the cores with the highest capacity.
        let capacities: Vec<u64> = (0..all)
            .filter_map(|cpu| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity")).ok())
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        capacities.iter().max().map(|max| capacities.iter().filter(|c| *c == max).count())
    };
    detected.filter(|&n| n >= 1 && n <= all).unwrap_or(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_thread_runs_every_job_exactly_once() {
        for threads in [1, 2, 5] {
            let pool = Pool::new(threads);
            assert_eq!(pool.threads(), threads);
            let counts: Vec<AtomicUsize> = (0..threads).map(|_| AtomicUsize::new(0)).collect();
            for round in 1..=200 {
                // A fresh closure each round, borrowing from this stack frame.
                let local = round;
                pool.run(&|i| {
                    counts[i].fetch_add(local, Ordering::Relaxed);
                });
            }
            let want = (1..=200).sum::<usize>();
            assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == want), "{threads} threads: {counts:?}");
        }
    }

    #[test]
    fn pool_can_be_reused_after_the_calling_thread_panics() {
        let pool = Pool::new(2);
        let worker_finished = AtomicBool::new(false);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(&|i| {
                if i == 0 {
                    panic!("caller panicked");
                }
                worker_finished.store(true, Ordering::Relaxed);
            });
        }));
        assert!(result.is_err());
        assert!(worker_finished.load(Ordering::Relaxed));
        let calls = AtomicUsize::new(0);
        pool.run(&|_| {
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn fast_cores_is_sane() {
        let all = std::thread::available_parallelism().unwrap().get();
        assert!((1..=all).contains(&fast_cores()));
    }
}
