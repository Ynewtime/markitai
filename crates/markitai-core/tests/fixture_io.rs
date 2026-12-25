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

/// Target minimum CPU time for a single calibrated `N` batch in Tier 1
/// linear-scaling tests so `t_n` clears both OS CPU-clock granularity and
/// `SCALING_DENOMINATOR_FLOOR` without denominator clipping.
///
/// On Windows, `GetThreadTimes` advances in 64 Hz (`15.625 ms`) ticks; targeting
/// `65 ms` (`> 4` ticks = `62.5 ms`) keeps calibrated `N` batches well above
/// `SCALING_DENOMINATOR_FLOOR` even under negative tick-phase jitter.
#[cfg(windows)]
const SCALING_TARGET_MIN_CPU: std::time::Duration = std::time::Duration::from_millis(65);
#[cfg(not(windows))]
const SCALING_TARGET_MIN_CPU: std::time::Duration = std::time::Duration::from_millis(14);

/// Maximum batch repetitions used during calibration so near-instant fast paths
/// remain fast while still scaling cleanly above clock noise.
const MAX_SCALING_BATCH_ITERS: usize = 64;

/// Tighter fast-path ceiling (`min(t_2n) <= floor * 2.4`) enforced when an
/// uncalibrated caller observes `median(t_n) < floor`, preventing a sub-floor 4x
/// quadratic jump (e.g. `5 ms -> 20 ms` under an `8 ms` floor) from slipping
/// past `MAX_LINEAR_CPU_RATIO * floor`.
const FAST_PATH_MAX_FLOOR_MULTIPLE: f64 = 2.4;

/// Number of interleaved ABBA `(N, 2N), (2N, N), ...` pairs collected by Tier 1
/// linear-scaling gates after the warmup pair.
///
/// Seven pairs add only milliseconds while letting the steal-resistant lower
/// envelope absorb up to 5 hypervisor-stalled `2N` trials on contended
/// virtualized CI runners (such as `macos-15-intel` MacCloud VMs).
pub(crate) const SCALING_ABBA_PAIRS: usize = 7;

/// Upper bound on the `2N / N` thread-CPU scaling ratio expected for linear
/// `O(N)` algorithms (`~2.0x`), well below quadratic `O(N^2)` (`~4.0x`).
const MAX_LINEAR_CPU_RATIO: f64 = 3.3;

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

/// Calibrate a shared batch iteration count (`1..=MAX_SCALING_BATCH_ITERS`) so
/// the smaller `N` workload exceeds `SCALING_TARGET_MIN_CPU` (safely above
/// `SCALING_DENOMINATOR_FLOOR` and OS timer-tick granularity). Measuring the
/// exact same iteration count at `N` and `2N` eliminates denominator clipping so
/// deterministic `O(N^2)` (`~4x`) regressions fail reliably even on fast inputs.
#[allow(dead_code)]
pub(crate) fn calibrate_scaling_batch_iters(
    mut measure_n_batch: impl FnMut(usize) -> std::time::Duration,
) -> usize {
    let mut iters = 1usize;
    loop {
        let elapsed = measure_n_batch(iters);
        if elapsed >= SCALING_TARGET_MIN_CPU || iters >= MAX_SCALING_BATCH_ITERS {
            return iters;
        }
        let scale = if elapsed.is_zero() {
            // Coarse clocks (e.g. Windows ~15.625 ms ticks) can report 0 ms on
            // sub-tick probes; grow smoothly rather than jumping straight to max.
            4usize
        } else {
            let elapsed_us = elapsed.as_micros().max(1);
            let target_us = SCALING_TARGET_MIN_CPU.as_micros();
            // Aim 25% above target so faster post-warmup trials still clear the floor.
            ((target_us.saturating_mul(5) / 4).div_ceil(elapsed_us) as usize).clamp(2, 16)
        };
        iters = iters.saturating_mul(scale).min(MAX_SCALING_BATCH_ITERS);
    }
}

#[derive(Debug, Clone)]
struct LinearRatioSummary {
    pairs: Vec<(std::time::Duration, std::time::Duration, f64)>,
    median_ratio: f64,
    second_lowest_ratio: f64,
    min_ratio: f64,
    median_t_n: std::time::Duration,
    min_t_2n: std::time::Duration,
    floor: std::time::Duration,
}

impl LinearRatioSummary {
    /// Sanity bound for uncalibrated ultra-fast linear parsers whose
    /// `median(t_n)` stays below `floor`: require `min(t_2n) <= floor * 2.4`
    /// so a deterministic `4x` jump from below the floor (e.g. `5ms -> 20ms`
    /// vs an `8ms` floor, or `15ms -> 60ms` vs a `20ms` floor) is rejected
    /// rather than masked by `3.3 * floor`.
    ///
    /// Gating on `median(t_n)` rather than `min(t_n)` prevents a single coarse
    /// Windows `GetThreadTimes` 15.625 ms tick-quantization dip from tripping
    /// the guard on a genuinely above-floor `O(N)` workload, while still
    /// rejecting sub-floor `O(N^2)` regressions even when up to 3/7 `N` trials
    /// suffer additive stalls.
    fn fast_path_ok(&self) -> bool {
        if self.median_t_n >= self.floor {
            return true;
        }
        self.min_t_2n.as_secs_f64() <= self.floor.as_secs_f64() * FAST_PATH_MAX_FLOOR_MULTIPLE
    }

    /// Accept samples as linear `O(N)` when the fast-path floor guard passes AND
    /// either:
    /// 1. The paired median ratio is `<= MAX_LINEAR_CPU_RATIO` (preserving
    ///    ABBA cancellation of stepped background load / quantization shifts),
    ///    OR
    /// 2. The steal-resistant lower envelope passes: both
    ///    `min(t_2n) / max(min(t_n), floor) <= MAX_LINEAR_CPU_RATIO` AND the
    ///    2nd-lowest paired ratio `ratios[1] <= MAX_LINEAR_CPU_RATIO`.
    ///
    /// Because VM hypervisor steal and SMT/L3 contention are strictly additive
    /// (`T_obs = T_true + steal >= T_true`), `min(t_2n) / max(min(t_n), floor)`
    /// recovers `T_true(2N) / T_true(N)` once at least one `N` and one `2N`
    /// trial avoid a stall, while requiring `ratios[1] <= MAX_LINEAR_CPU_RATIO`
    /// prevents a single mid-pair speed transition from masking `O(N^2)`.
    fn is_linear(&self) -> bool {
        if !self.fast_path_ok() {
            return false;
        }
        let linear_by_median = self.median_ratio <= MAX_LINEAR_CPU_RATIO;
        let linear_by_lower_envelope = self.min_ratio <= MAX_LINEAR_CPU_RATIO
            && self.second_lowest_ratio <= MAX_LINEAR_CPU_RATIO;
        linear_by_median || linear_by_lower_envelope
    }
}

fn evaluate_linear_cpu_ratios(
    samples: &[(std::time::Duration, std::time::Duration)],
    floor: std::time::Duration,
) -> LinearRatioSummary {
    assert!(!samples.is_empty(), "scaling samples must be non-empty");
    let mut pairs = Vec::with_capacity(samples.len());
    let mut ratios = Vec::with_capacity(samples.len());
    let mut t_ns = Vec::with_capacity(samples.len());
    let mut min_t_n = std::time::Duration::MAX;
    let mut min_t_2n = std::time::Duration::MAX;
    for &(t_n, t_2n) in samples {
        let ratio = t_2n.as_secs_f64() / t_n.max(floor).as_secs_f64();
        pairs.push((t_n, t_2n, ratio));
        ratios.push(ratio);
        t_ns.push(t_n);
        min_t_n = min_t_n.min(t_n);
        min_t_2n = min_t_2n.min(t_2n);
    }
    ratios.sort_by(f64::total_cmp);
    t_ns.sort_unstable();
    let median_ratio = ratios[ratios.len() / 2];
    let median_t_n = t_ns[t_ns.len() / 2];
    let second_lowest_ratio = ratios[1.min(ratios.len() - 1)];
    let min_ratio = min_t_2n.as_secs_f64() / min_t_n.max(floor).as_secs_f64();
    LinearRatioSummary {
        pairs,
        median_ratio,
        second_lowest_ratio,
        min_ratio,
        median_t_n,
        min_t_2n,
        floor,
    }
}

/// Evaluate per-pair `t_2n / max(t_n, SCALING_DENOMINATOR_FLOOR)` CPU-time
/// ratios from interleaved `(t_n, t_2n)` samples using a steal-resistant
/// complexity estimator (`median <= 3.30x` or both `min(t_2n) / max(min(t_n),
/// floor) <= 3.30x` and 2nd-lowest paired ratio `<= 3.30x`), plus a tighter
/// fast-path guard (`min(t_2n) <= floor * 2.4`) whenever `median(t_n) < floor`.
pub(crate) fn assert_linear_cpu_ratios(
    label: &str,
    bytes_n: usize,
    bytes_2n: usize,
    samples: &[(std::time::Duration, std::time::Duration)],
) {
    assert!(!samples.is_empty(), "no scaling samples for {label}");
    let summary = evaluate_linear_cpu_ratios(samples, SCALING_DENOMINATOR_FLOOR);
    if std::env::var_os("MARKITAI_LOG_SCALING").is_some() {
        eprintln!(
            "[scaling] {label}: N={bytes_n}B 2N={bytes_2n}B median={:.2}x lower2={:.2}x min={:.2}x median_t_n={:?} fast_ok={} pairs={:?}",
            summary.median_ratio,
            summary.second_lowest_ratio,
            summary.min_ratio,
            summary.median_t_n,
            summary.fast_path_ok(),
            summary.pairs
        );
    }
    assert!(
        summary.is_linear(),
        "super-linear growth on {label}: N ({bytes_n} B), 2N ({bytes_2n} B), median paired CPU ratio {:.2}x, 2nd-lowest paired ratio {:.2}x, min(2N)/min(N) ratio {:.2}x, median_t_n={:?}, fast_path_ok={} (limit <= {MAX_LINEAR_CPU_RATIO:.2}x, floor {:?}; pairs: {:?})",
        summary.median_ratio,
        summary.second_lowest_ratio,
        summary.min_ratio,
        summary.median_t_n,
        summary.fast_path_ok(),
        summary.floor,
        summary.pairs
    );
}

#[test]
fn linear_ratio_estimator_absorbs_additive_hypervisor_steal_on_2n_trials() {
    use std::time::Duration;

    // Synthetic O(N) (~2.0x) with +150ms additive hypervisor steal on 4 of 7
    // `2N` trials: median spikes to ~7.77x, while min(2N)/min(N) and the
    // 2nd-lowest paired ratio both stay at ~2.0x and pass.
    let base_n = Duration::from_millis(26);
    let base_2n = Duration::from_millis(52);
    let steal = Duration::from_millis(150);
    let linear_4_stalls = [
        (base_n, base_2n + steal),
        (base_n, base_2n),
        (base_n, base_2n + steal),
        (base_n, base_2n + steal),
        (base_n, base_2n),
        (base_n, base_2n + steal),
        (base_n, base_2n),
    ];
    let summary = evaluate_linear_cpu_ratios(&linear_4_stalls, Duration::from_millis(8));
    assert!(summary.median_ratio > MAX_LINEAR_CPU_RATIO);
    assert!(summary.min_ratio <= 2.05);
    assert!(summary.second_lowest_ratio <= 2.05);
    assert!(summary.is_linear());
    assert_linear_cpu_ratios(
        "synthetic-linear-4-of-7-steal",
        26_000,
        52_000,
        &linear_4_stalls,
    );

    // Even 5 of 7 stalled `2N` trials leave 2 clean pairs, so the lower
    // envelope still classifies O(N) accurately.
    let linear_5_stalls = [
        (base_n, base_2n + steal),
        (base_n, base_2n + steal),
        (base_n, base_2n),
        (base_n, base_2n + steal),
        (base_n, base_2n + steal),
        (base_n, base_2n),
        (base_n, base_2n + steal),
    ];
    let summary_5 = evaluate_linear_cpu_ratios(&linear_5_stalls, Duration::from_millis(8));
    assert!(summary_5.median_ratio > MAX_LINEAR_CPU_RATIO);
    assert!(summary_5.is_linear());

    // Replay the observed 5-pair Intel MacCloud VM contention trace where 3/5
    // `2N` trials took host stalls while clean pairs measured 1.99x and 2.28x.
    let maccloud_intel_trace = [
        (Duration::from_micros(26_690), Duration::from_micros(88_460)),
        (
            Duration::from_micros(31_340),
            Duration::from_micros(204_460),
        ),
        (Duration::from_micros(35_120), Duration::from_micros(69_930)),
        (Duration::from_micros(26_000), Duration::from_micros(59_230)),
        (
            Duration::from_micros(27_780),
            Duration::from_micros(163_370),
        ),
    ];
    let intel_summary = evaluate_linear_cpu_ratios(&maccloud_intel_trace, Duration::from_millis(8));
    assert!(intel_summary.median_ratio > MAX_LINEAR_CPU_RATIO);
    assert!(intel_summary.min_ratio < 2.30);
    assert!(intel_summary.second_lowest_ratio < 2.30);
    assert!(intel_summary.is_linear());
}

#[test]
fn linear_ratio_estimator_preserves_abba_pairing_under_stepped_load() {
    use std::time::Duration;

    // Stepped 2x host contention during pairs 0..6 that clears right before
    // the final `N` trial makes unpaired `min(2N)/min(N) = 4.0x`, while the
    // ABBA-paired median stays 2.0x and still passes.
    let stepped = [
        (Duration::from_millis(40), Duration::from_millis(80)),
        (Duration::from_millis(40), Duration::from_millis(80)),
        (Duration::from_millis(40), Duration::from_millis(80)),
        (Duration::from_millis(40), Duration::from_millis(80)),
        (Duration::from_millis(40), Duration::from_millis(80)),
        (Duration::from_millis(40), Duration::from_millis(80)),
        (Duration::from_millis(20), Duration::from_millis(80)),
    ];
    let summary = evaluate_linear_cpu_ratios(&stepped, Duration::from_millis(8));
    assert!(summary.min_ratio > MAX_LINEAR_CPU_RATIO);
    assert!(summary.median_ratio <= 2.05);
    assert!(summary.is_linear());
}

#[test]
fn linear_ratio_estimator_rejects_quadratic_even_with_steal_on_n_trials() {
    use std::time::Duration;

    let base_n = Duration::from_millis(26);
    let base_2n = Duration::from_millis(104); // true O(N^2) = 4.0x
    let steal = Duration::from_millis(150);

    // 1 of 7 `N` trials spiked by +150ms steal: `ratios[0]` drops to 0.59x,
    // yet median, 2nd-lowest paired ratio, and `min(2N)/min(N)` all remain 4.0x.
    let quadratic_1_n_steal = [
        (base_n + steal, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
    ];
    let s1 = evaluate_linear_cpu_ratios(&quadratic_1_n_steal, Duration::from_millis(8));
    assert!(!s1.is_linear(), "O(N^2) with 1 N-stall must fail: {s1:?}");

    // Even with 2 of 7 `N` trials spiked (pushing `ratios[1]` down to 0.59x),
    // `min(t_n)` stays at 26ms so `min_ratio` = 4.0x still rejects O(N^2).
    let quadratic_2_n_steal = [
        (base_n + steal, base_2n),
        (base_n + steal, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
    ];
    let s2 = evaluate_linear_cpu_ratios(&quadratic_2_n_steal, Duration::from_millis(8));
    assert!(s2.second_lowest_ratio < 1.0);
    assert!(s2.min_ratio >= 3.95);
    assert!(!s2.is_linear(), "O(N^2) with 2 N-stalls must fail: {s2:?}");

    // Stepped 2x load ending mid-pair right before the final `2N` trial lowers
    // `min_ratio` to 2.0x, yet `second_lowest_ratio` and `median_ratio` stay
    // 4.0x so the coupled lower envelope still rejects O(N^2).
    let quadratic_midpair_step = [
        (Duration::from_millis(52), Duration::from_millis(208)),
        (Duration::from_millis(52), Duration::from_millis(208)),
        (Duration::from_millis(52), Duration::from_millis(208)),
        (Duration::from_millis(52), Duration::from_millis(208)),
        (Duration::from_millis(52), Duration::from_millis(208)),
        (Duration::from_millis(52), Duration::from_millis(208)),
        (Duration::from_millis(52), Duration::from_millis(104)),
    ];
    let s3 = evaluate_linear_cpu_ratios(&quadratic_midpair_step, Duration::from_millis(8));
    assert!(s3.min_ratio <= 2.05);
    assert!(s3.second_lowest_ratio >= 3.95);
    assert!(
        !s3.is_linear(),
        "O(N^2) with mid-pair step-down must fail: {s3:?}"
    );
}

#[test]
#[should_panic(expected = "super-linear growth")]
fn assert_linear_cpu_ratios_panics_on_quadratic_with_n_steal() {
    use std::time::Duration;

    // Uses 26ms/104ms (above both the 8ms Unix and 20ms Windows floors).
    let base_n = Duration::from_millis(26);
    let base_2n = Duration::from_millis(104);
    let steal = Duration::from_millis(150);
    let samples = [
        (base_n + steal, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
        (base_n, base_2n),
    ];
    assert_linear_cpu_ratios(
        "synthetic-quadratic-1-of-7-n-steal",
        26_000,
        52_000,
        &samples,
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

#[test]
fn fast_path_guard_and_batch_calibration_reject_subfloor_quadratic_regressions() {
    use std::time::Duration;

    // Sub-floor 4x regression (`5ms -> 20ms` under an 8ms Unix floor) used to
    // slip through as `20/8 = 2.5x <= 3.3x`; the fast-path guard now rejects it.
    let subfloor_quad_unix = [(Duration::from_millis(5), Duration::from_millis(20)); 7];
    let s_unix = evaluate_linear_cpu_ratios(&subfloor_quad_unix, Duration::from_millis(8));
    assert!(!s_unix.fast_path_ok());
    assert!(!s_unix.is_linear());

    // Sub-floor 4x regression (`15ms -> 60ms` under a 20ms Windows floor) fails too.
    let subfloor_quad_win = [(Duration::from_millis(15), Duration::from_millis(60)); 7];
    let s_win = evaluate_linear_cpu_ratios(&subfloor_quad_win, Duration::from_millis(20));
    assert!(!s_win.fast_path_ok());
    assert!(!s_win.is_linear());

    // Genuinely ultra-fast linear parsers (`1.2ms -> 2.4ms`) remain accepted.
    let ultrafast_linear = [(Duration::from_micros(1_200), Duration::from_micros(2_400)); 7];
    let s_fast = evaluate_linear_cpu_ratios(&ultrafast_linear, Duration::from_millis(8));
    assert!(s_fast.fast_path_ok());
    assert!(s_fast.is_linear());

    // Batch calibration raises a fast 2ms/iter workload above SCALING_TARGET_MIN_CPU
    // so the exact same 4x quadratic workload (`2ms -> 8ms` per iter) runs unclipped
    // above the denominator floor and fails reliably on both Unix and Windows.
    let iters = calibrate_scaling_batch_iters(|n| Duration::from_millis(2 * n as u64));
    assert!(iters >= 7, "expected batching >= 7, got {iters}");
    let batched_n = Duration::from_millis(2 * iters as u64);
    let batched_2n_quad = Duration::from_millis(8 * iters as u64);
    assert!(batched_n >= SCALING_TARGET_MIN_CPU);
    assert!(batched_n >= SCALING_DENOMINATOR_FLOOR);
    let quad_summary = evaluate_linear_cpu_ratios(
        &[(batched_n, batched_2n_quad); 7],
        SCALING_DENOMINATOR_FLOOR,
    );
    assert!(quad_summary.min_ratio >= 3.95);
    assert!(!quad_summary.is_linear());

    // Coarse-clock 0ms first probe grows safely without panicking or stalling.
    let zero_iters = calibrate_scaling_batch_iters(|n| {
        if n < 4 {
            Duration::ZERO
        } else {
            Duration::from_millis(4 * n as u64)
        }
    });
    assert!((4..=MAX_SCALING_BATCH_ITERS).contains(&zero_iters));
}

#[test]
fn fast_path_guard_tolerates_windows_tick_dip_and_rejects_stalled_subfloor_quadratic() {
    use std::time::Duration;

    let win_floor = Duration::from_millis(20);
    let tick = Duration::from_micros(15_625);

    // Replay the exact observed `windows-11-arm` `GetThreadTimes` 64 Hz
    // (15.625ms tick) trace on `adversarial-mjx-nested-munderover`: 6/7 `N`
    // trials landed at 31.25ms or 46.875ms (`median_t_n = 31.25ms >= 20ms`,
    // `median_ratio = 2.00x`), while a single 1-tick dip (`15.625ms`) used to
    // trip `fast_path_ok()` because `min_t_2n = 62.5ms > 20ms * 2.4`.
    let windows_arm_trace = [
        (tick * 2, tick * 4),
        (tick * 3, tick * 4),
        (tick * 3, tick * 4),
        (tick * 2, tick * 4),
        (tick * 3, tick * 4),
        (tick, tick * 4),
        (tick * 2, tick * 4),
    ];
    let tick_summary = evaluate_linear_cpu_ratios(&windows_arm_trace, win_floor);
    assert_eq!(tick_summary.median_t_n, tick * 2);
    assert!(tick_summary.median_t_n >= win_floor);
    assert!(tick_summary.fast_path_ok());
    assert!((tick_summary.median_ratio - 2.0).abs() < 1e-9);
    assert!(tick_summary.is_linear());

    // A genuine sub-floor `O(N^2)` regression (`15ms -> 60ms` under a 20ms
    // floor) still fails even when 3 of 7 `N` trials suffer `150ms` stalls,
    // because `median_t_n = 15ms < 20ms` and `min_t_2n = 60ms > 48ms`.
    let subfloor_quad_with_n_stalls = [
        (Duration::from_millis(150), Duration::from_millis(60)),
        (Duration::from_millis(15), Duration::from_millis(60)),
        (Duration::from_millis(150), Duration::from_millis(60)),
        (Duration::from_millis(15), Duration::from_millis(60)),
        (Duration::from_millis(150), Duration::from_millis(60)),
        (Duration::from_millis(15), Duration::from_millis(60)),
        (Duration::from_millis(15), Duration::from_millis(60)),
    ];
    let quad_summary = evaluate_linear_cpu_ratios(&subfloor_quad_with_n_stalls, win_floor);
    assert_eq!(quad_summary.median_t_n, Duration::from_millis(15));
    assert!(quad_summary.median_t_n < win_floor);
    assert!(!quad_summary.fast_path_ok());
    assert!(
        !quad_summary.is_linear(),
        "sub-floor O(N^2) with 3/7 stalled N trials must fail: {quad_summary:?}"
    );
}
