include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/support/bounded_read_tests.rs"
));

/// Minimum denominator used when computing `t_2n / max(t_n, floor)` in Tier 1
/// linear-scaling tests.
///
/// - Unix (`clock_gettime(CLOCK_THREAD_CPUTIME_ID)`): microsecond/nanosecond
///   resolution; an 8 ms floor absorbs fast-path allocator/cache noise.
/// - Windows (`GetThreadTimes`): ~15.625 ms timer-tick granularity; a 20 ms
///   floor prevents division by zero on sub-tick trials and absorbs single-tick
///   quantization boundaries without masking genuine `O(N^2)` regressions.
#[cfg(windows)]
const SCALING_DENOMINATOR_FLOOR: std::time::Duration = std::time::Duration::from_millis(20);
#[cfg(not(windows))]
const SCALING_DENOMINATOR_FLOOR: std::time::Duration = std::time::Duration::from_millis(8);

/// Return the current thread's accumulated CPU time (user + kernel), or `None`
/// if the platform thread CPU clock is unavailable.
///
/// Tier 1 linear-scaling tests use this clock instead of wall-clock `Instant`
/// when computing `t_2n / t_n` so OS preemption under parallel `cargo nextest`
/// runs cannot skew scaling ratios, while wall-clock `recv_timeout` still
/// enforces hard worker deadlines.
#[cfg(unix)]
pub(crate) fn thread_cpu_time() -> Option<std::time::Duration> {
    // SAFETY: `libc::timespec` is a plain C struct; zero-initialization avoids
    // referencing platform-specific padding fields, and `clock_gettime` fills
    // `ts` on success (`rc == 0`).
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    if rc != 0 {
        return None;
    }
    let secs = u64::try_from(ts.tv_sec).ok()?;
    let nanos = u32::try_from(ts.tv_nsec).ok()?;
    Some(std::time::Duration::new(secs, nanos))
}

#[cfg(windows)]
pub(crate) fn thread_cpu_time() -> Option<std::time::Duration> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};

    let mut creation = FILETIME::default();
    let mut exit = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    // SAFETY: `GetCurrentThread` returns a valid pseudo-handle for the calling
    // thread and all four out-parameters point to initialized stack `FILETIME`
    // values.
    let ok = unsafe {
        GetThreadTimes(
            GetCurrentThread(),
            &mut creation,
            &mut exit,
            &mut kernel,
            &mut user,
        )
    };
    if ok == 0 {
        return None;
    }
    let to_100ns =
        |ft: FILETIME| (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime);
    let total_100ns = to_100ns(kernel).checked_add(to_100ns(user))?;
    let secs = total_100ns / 10_000_000;
    let nanos = ((total_100ns % 10_000_000) * 100) as u32;
    Some(std::time::Duration::new(secs, nanos))
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn thread_cpu_time() -> Option<std::time::Duration> {
    None
}

/// Execute `f` on the current thread and return its result paired with
/// per-thread CPU time (`thread_cpu_time`), falling back to wall-clock
/// `Instant` only if the OS thread CPU clock is unavailable.
pub(crate) fn measure_thread_cpu<T>(f: impl FnOnce() -> T) -> (T, std::time::Duration) {
    let cpu_start = thread_cpu_time();
    let wall_start = std::time::Instant::now();
    let out = f();
    let elapsed = match (cpu_start, thread_cpu_time()) {
        (Some(start), Some(end)) => end.saturating_sub(start),
        _ => wall_start.elapsed(),
    };
    (out, elapsed)
}

/// Compute per-pair `t_2n / max(t_n, SCALING_DENOMINATOR_FLOOR)` CPU-time
/// ratios from interleaved `(t_n, t_2n)` samples and assert that the median
/// ratio stays within `<= 3.30x`.
pub(crate) fn assert_linear_cpu_ratios(
    label: &str,
    bytes_n: usize,
    bytes_2n: usize,
    samples: &[(std::time::Duration, std::time::Duration)],
) {
    assert!(!samples.is_empty(), "no scaling samples for {label}");
    let floor = SCALING_DENOMINATOR_FLOOR;
    let mut pairs = Vec::with_capacity(samples.len());
    let mut ratios = Vec::with_capacity(samples.len());
    for &(t_n, t_2n) in samples {
        let ratio = t_2n.as_secs_f64() / t_n.max(floor).as_secs_f64();
        pairs.push((t_n, t_2n, ratio));
        ratios.push(ratio);
    }
    ratios.sort_by(f64::total_cmp);
    let median_ratio = ratios[ratios.len() / 2];
    if std::env::var_os("MARKITAI_LOG_SCALING").is_some() {
        eprintln!(
            "[scaling] {label}: N={bytes_n}B 2N={bytes_2n}B median={median_ratio:.2}x pairs={pairs:?}"
        );
    }
    assert!(
        median_ratio <= 3.3,
        "super-linear growth on {label}: N ({bytes_n} B), 2N ({bytes_2n} B), median paired CPU ratio {median_ratio:.2}x > 3.30x (pairs: {pairs:?})"
    );
}

#[test]
fn thread_cpu_time_tracks_cpu_work_and_excludes_sleep() {
    let before_work = thread_cpu_time().expect("thread_cpu_time available on Unix/Windows");
    let wall_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let mut acc = 0u64;
    let mut after_work = before_work;
    while after_work <= before_work && std::time::Instant::now() < wall_deadline {
        for i in 0..10_000u64 {
            acc = acc.wrapping_mul(6364136223846793005).wrapping_add(i);
        }
        std::hint::black_box(acc);
        after_work = thread_cpu_time().expect("thread_cpu_time remains available");
    }
    assert!(
        after_work > before_work,
        "thread_cpu_time did not advance during CPU spin: before={before_work:?}, after={after_work:?}"
    );

    let ((), sleep_cpu) = measure_thread_cpu(|| {
        std::thread::sleep(std::time::Duration::from_millis(60));
    });
    assert!(
        sleep_cpu < std::time::Duration::from_millis(35),
        "thread_cpu_time should exclude off-CPU sleep, got {sleep_cpu:?}"
    );
}
