use super::*;

#[test]
fn try_map_keeps_item_order_and_first_error() {
    let items: Vec<u32> = (0..37).collect();
    assert_eq!(
        try_map(&items, |&i| Ok::<_, String>(i * 2)).unwrap()[36],
        72
    );
    let err = try_map(&items, |&i| {
        if i == 5 || i == 30 {
            Err(format!("bad {i}"))
        } else {
            Ok(i)
        }
    });
    assert_eq!(err.unwrap_err(), "bad 5");
}

#[test]
fn slabs_are_disjoint_windows_in_item_order() {
    let items: Vec<usize> = (0..11).collect();
    let mut out = vec![0usize; 11 * 4];
    try_for_each_slab(&mut out, 4, &items, |&i, dst| {
        dst.iter_mut().for_each(|v| *v = i);
        Ok::<_, String>(())
    })
    .unwrap();
    assert!(
        out.chunks(4)
            .enumerate()
            .all(|(i, c)| c.iter().all(|&v| v == i))
    );
}

#[test]
fn zero_slab_runs_every_item_with_an_empty_window() {
    let items = [1, 2, 3];
    let seen = std::sync::atomic::AtomicUsize::new(0);
    try_for_each_slab(&mut Vec::<u8>::new(), 0, &items, |_, dst| {
        assert!(dst.is_empty());
        seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok::<_, String>(())
    })
    .unwrap();
    assert_eq!(seen.into_inner(), 3);
}

#[test]
fn slab_error_names_the_failing_item() {
    let items: Vec<usize> = (0..9).collect();
    let mut out = vec![0u8; 9];
    let r = try_for_each_slab(&mut out, 1, &items, |&i, _| {
        if i == 7 {
            Err(format!("item {i}"))
        } else {
            Ok(())
        }
    });
    assert_eq!(r, Err("item 7".to_string()));
}

impl From<BadThreads> for String {
    fn from(e: BadThreads) -> Self {
        e.0
    }
}

#[test]
fn thread_env_accepts_counts_and_zero_and_rejects_the_rest() {
    let cases: [(Option<&str>, Option<Option<usize>>); 7] = [
        (None, Some(None)),
        (Some("3"), Some(Some(3))),
        (Some("0"), Some(None)),
        (Some("abc"), None),
        (Some(""), None),
        (Some(" 2"), None),
        (Some("-1"), None),
    ];
    for (v, want) in cases {
        let got = parse_threads(v.map(std::ffi::OsStr::new));
        assert_eq!(got.as_ref().ok().copied(), want, "RAYON_NUM_THREADS={v:?}");
        if let Err(e) = got {
            assert!(e.0.contains("RAYON_NUM_THREADS"), "{}", e.0);
        }
    }
}

#[test]
fn a_worker_panic_reaches_the_caller_with_its_message() {
    let items: Vec<u32> = (0..64).collect();
    let r = std::panic::catch_unwind(|| {
        let _ = try_map(&items, |&i| {
            assert!(i != 63, "planted panic in item {i}");
            Ok::<_, String>(i)
        });
    });
    let payload = r.expect_err("the panic must propagate");
    let msg = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .unwrap_or_default();
    assert!(msg.contains("planted panic in item 63"), "{msg:?}");
}

#[test]
fn team_runs_nested_calls_and_reraises_panics() {
    let mut out = vec![0usize; 64 * 8];
    try_for_each_run(&mut out, 64, 8, |first, run| {
        // A nested parallel call from a team thread runs inline and still covers its run.
        try_for_each_run(run, 8, 4, |f2, r2| {
            r2.iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = first * 64 + f2 * 8 + i);
            Ok::<_, String>(())
        })
    })
    .unwrap();
    assert!(out.iter().enumerate().all(|(i, &v)| i == v));
    let caught = std::panic::catch_unwind(|| {
        map_runs(&[1, 2, 3, 4], 4, |c| assert!(c[0] != 3, "planted"));
    });
    let msg = caught.unwrap_err();
    let text = msg
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| msg.downcast_ref::<String>().cloned());
    assert_eq!(text.as_deref(), Some("planted"));
    // The team survives a panicking call.
    assert_eq!(
        map_runs(&[1, 2, 3, 4], 4, |c| c[0] * 10),
        vec![10, 20, 30, 40]
    );
}

#[test]
fn concurrent_callers_share_the_team() {
    let hs: Vec<_> = (0..6)
        .map(|k| {
            std::thread::spawn(move || {
                let x: Vec<u64> = (0..10_000).collect();
                for _ in 0..50 {
                    let s: u64 = map_runs(&x, 4, |c| c.iter().sum::<u64>()).iter().sum();
                    assert_eq!(s, 49_995_000, "caller {k}");
                }
            })
        })
        .collect();
    hs.into_iter().for_each(|h| h.join().unwrap());
}

#[cfg(unix)]
/// Runs `child` in a forked child (killed by SIGALRM after 20 s, so a hang fails instead of
/// blocking) and returns its exit status; the child leaves through `_exit`.
pub(crate) fn in_forked_child(child: impl FnOnce() -> bool) -> i32 {
    // SAFETY: the child runs only `child` and `_exit`, no harness code or destructors.
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork failed");
    if pid == 0 {
        // SAFETY: `alarm` and `_exit` have no preconditions.
        unsafe { libc::alarm(20) };
        let ok = child();
        unsafe { libc::_exit(i32::from(!ok)) };
    }
    let mut status = 0;
    // SAFETY: `pid` is this process's child and `status` a valid out pointer.
    assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);
    assert!(
        libc::WIFEXITED(status),
        "the child died (signal {})",
        libc::WTERMSIG(status)
    );
    libc::WEXITSTATUS(status)
}

#[cfg(unix)]
/// A kernel call in a child forked after the parent used the team: the child builds its own team.
#[test]
fn a_forked_child_runs_parallel_calls_on_its_own_team() {
    let x: Vec<u64> = (0..100_000).collect();
    assert_eq!(
        map_runs(&x, 4, |c| c.len()).len(),
        4,
        "the parent's team is up"
    );
    let status = in_forked_child(|| {
        let z: Vec<num_complex::Complex<f32>> = (0..400_000)
            .map(|i| num_complex::Complex::new(i as f32, 1.0))
            .collect();
        let mut m = vec![0f32; z.len()];
        let mags = crate::kernels::math::elementwise::magnitude_threads(&z, &mut m, 4);
        let sums = map_runs(&x, 4, |c| c.iter().sum::<u64>());
        mags.is_ok() && m[3] == 10f32.sqrt() && sums.iter().sum::<u64>() == 4_999_950_000
    });
    assert_eq!(status, 0, "the child's parallel call failed");
}

#[cfg(target_os = "linux")]
/// CPU ticks (user + system) of this process's team threads, from `/proc/self/task/*/stat`.
fn team_ticks() -> (usize, u64) {
    let mut threads_ticks = (0, 0);
    for task in std::fs::read_dir("/proc/self/task").unwrap().flatten() {
        let Ok(stat) = std::fs::read_to_string(task.path().join("stat")) else {
            continue;
        };
        let (Some(open), Some(close)) = (stat.find('('), stat.rfind(')')) else {
            continue;
        };
        if !stat[open + 1..close].starts_with("spectramr-team") {
            continue;
        }
        let f: Vec<&str> = stat[close + 2..].split(' ').collect();
        threads_ticks.0 += 1;
        threads_ticks.1 += f[11].parse::<u64>().unwrap() + f[12].parse::<u64>().unwrap();
    }
    threads_ticks
}

#[cfg(target_os = "linux")]
/// Idle team threads park: over half a second they burn at most a couple of clock ticks.
/// Measured in a forked child, so no other test's calls keep the team busy.
#[test]
fn an_idle_team_burns_no_cpu() {
    let status = in_forked_child(|| {
        let x: Vec<u64> = (0..1_000_000).collect();
        map_runs(&x, 1, |c| c.len());
        if team_ticks().0 != 0 {
            return false; // a one-thread call starts no thread
        }
        for _ in 0..20 {
            map_runs(&x, 4, |c| c.iter().sum::<u64>());
        }
        let (n, before) = team_ticks();
        std::thread::sleep(std::time::Duration::from_millis(500));
        let (_, after) = team_ticks();
        n == 3 && after - before <= 2
    });
    assert_eq!(
        status, 0,
        "the team was not 3 threads, or burned CPU while idle"
    );
}

#[cfg(target_arch = "x86_64")]
fn mxcsr(set: Option<u32>) -> u32 {
    let mut v = 0u32;
    // SAFETY: stmxcsr/ldmxcsr on a stack slot; a loaded value only differs from a read one in the
    // FTZ (bit 15) and DAZ (bit 6) control bits.
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut v);
        if let Some(s) = set {
            std::arch::asm!("ldmxcsr [{}]", in(reg) &s);
        }
    }
    v
}

#[cfg(unix)]
/// Workers spawned under the default mode follow a caller that later sets flush-to-zero, and go
/// back when it clears it: every index sees the caller's mode, as a per-call thread would.
#[cfg(target_arch = "x86_64")]
#[test]
fn team_tasks_run_under_the_callers_float_mode() {
    let status = in_forked_child(|| {
        let tiny = |_: &[u8]| std::hint::black_box(1e-30f32) * std::hint::black_box(1e-10f32);
        let x = [0u8; 64];
        let subnormal = |v: &[f32]| v.len() == 4 && v.iter().all(|&r| r != 0.0 && !r.is_normal());
        let before = map_runs(&x, 4, tiny);
        let default = mxcsr(None);
        mxcsr(Some(default | 0x8040));
        let flushed = map_runs(&x, 4, tiny);
        mxcsr(Some(default));
        let after = map_runs(&x, 4, tiny);
        subnormal(&before) && flushed.iter().all(|&r| r == 0.0) && subnormal(&after)
    });
    assert_eq!(status, 0);
}

#[cfg(unix)]
/// A forked child obeys the `RAYON_NUM_THREADS` it was given over the count its parent chose,
/// keeps that count when it was given none, and may choose its own again.
#[test]
fn a_forked_child_obeys_its_own_thread_variable() {
    let status = in_forked_child(|| {
        // This child plays the parent, so the test process's own count stays as it is.
        CHOSEN.store(0, Ordering::SeqCst);
        FIXED.store(false, Ordering::SeqCst);
        let name = c"RAYON_NUM_THREADS".as_ptr();
        // SAFETY: a forked child has one thread, so nothing reads the environment meanwhile.
        unsafe { libc::unsetenv(name) };
        if set_threads(4).is_err() || threads().ok() != Some(4) {
            return false;
        }
        let kept = in_forked_child(|| threads().ok() == Some(4));
        let own = in_forked_child(|| {
            // SAFETY: as above.
            unsafe { libc::setenv(name, c"1".as_ptr(), 1) };
            threads().ok() == Some(1)
        });
        let again = in_forked_child(|| set_threads(2).is_ok() && threads().ok() == Some(2));
        eprintln!("kept {kept}, own variable {own}, chosen again {again} (0 = ok)");
        (kept, own, again, threads().ok()) == (0, 0, 0, Some(4))
    });
    assert_eq!(status, 0, "see the statuses above");
}

#[test]
fn threads_for_never_exceeds_the_cores() {
    assert_eq!(threads_for(PAR_MIN_BYTES - 1, usize::MAX), 1);
    assert_eq!(threads_for(PAR_MIN_BYTES, usize::MAX), cores());
    assert_eq!(threads_for(PAR_MIN_BYTES, 0), 1);
}
