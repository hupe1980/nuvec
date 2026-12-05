//! Diagnostic overlay for frozen qualification workspaces.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

static EPOCH: AtomicU64 = AtomicU64::new(0);
static SEQUENCE: AtomicU64 = AtomicU64::new(0);
static NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static CALLS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static GPU: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
static REPORT: Mutex<Option<Report>> = Mutex::new(None);

pub(crate) fn epoch() -> u64 { EPOCH.load(Relaxed) }

pub(crate) struct Timer(usize, Option<Instant>);
impl Timer {
    pub(crate) fn new(kind: usize) -> Self {
        Self(kind, (epoch() != 0).then(Instant::now))
    }
}
impl Drop for Timer {
    fn drop(&mut self) {
        if let Some(start) = self.1 {
            NS[self.0].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
            CALLS[self.0].fetch_add(1, Relaxed);
        }
    }
}

pub(crate) fn completed(epoch: u64, start: f64, end: f64) {
    if epoch != 0 {
        assert!(start.is_finite() && start > 0.0 && end.is_finite() && end >= start);
        GPU.lock().unwrap().push((epoch, (start * 1e9).round() as u64, (end * 1e9).round() as u64));
    }
}

fn memory() -> [u64; 4] {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: libproc writes the requested version into an equally sized, aligned structure.
    let ok = unsafe { libc::proc_pid_rusage(std::process::id() as i32, libc::RUSAGE_INFO_V4,
        usage.as_mut_ptr().cast::<libc::rusage_info_t>()) };
    assert_eq!(ok, 0, "could not sample process resource usage");
    let usage = unsafe { usage.assume_init() };
    let mut pressure: libc::c_int = 0;
    let mut bytes = std::mem::size_of_val(&pressure);
    // SAFETY: sysctl reads a kernel integer into this correctly sized local variable.
    let ok = unsafe { libc::sysctlbyname(c"kern.memorystatus_vm_pressure_level".as_ptr(),
        std::ptr::from_mut(&mut pressure).cast(), &mut bytes, std::ptr::null_mut(), 0) };
    assert_eq!(ok, 0, "could not sample system memory pressure");
    [usage.ri_pageins, usage.ri_diskio_bytesread, usage.ri_phys_footprint, pressure as u64]
}

struct Report { id: u64, ns: u64, before: [u64; 4], after: [u64; 4] }
pub struct Begin { id: u64, start: Instant, before: [u64; 4] }
pub fn begin() -> Begin {
    let before = memory();
    for x in NS.iter().chain(CALLS.iter()) { x.store(0, Relaxed); }
    let id = SEQUENCE.fetch_add(1, Relaxed) + 1;
    let detailed = std::env::var("NUVEC_PREFIX_OBSERVER").as_deref() == Ok("detail");
    EPOCH.store(if detailed { id } else { 0 }, Relaxed);
    Begin { id, before, start: Instant::now() }
}
pub fn end(b: Begin) {
    let ns = b.start.elapsed().as_nanos() as u64;
    EPOCH.store(0, Relaxed);
    let after = memory();
    *REPORT.lock().unwrap() = Some(Report { id: b.id, ns, before: b.before, after });
}
pub fn report() -> String {
    let r = REPORT.lock().unwrap().take().expect("expected one prefix evaluation");
    let mut gpu = GPU.lock().unwrap();
    let mut intervals: Vec<_> = gpu.drain(..).filter(|x| x.0 == r.id).map(|x| [x.1, x.2]).collect();
    intervals.sort_unstable();
    let origin = intervals.first().map_or(0, |v| v[0]);
    for t in &mut intervals { t[0] -= origin; t[1] -= origin; }
    let counters = |a: &[AtomicU64]| a.iter().map(|n| n.load(Relaxed)).collect::<Vec<_>>();
    format!("{{\"wall_ns\":{},\"before\":{:?},\"after\":{:?},\"call_ns\":{:?},\"call_counts\":{:?},\"gpu_intervals_ns\":{:?}}}",
            r.ns, r.before, r.after, counters(&NS), counters(&CALLS), intervals)
}
