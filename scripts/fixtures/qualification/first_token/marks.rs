//! Reporting-only overlay. No extra evaluations, waits, or output inside a measured request.
use std::cell::RefCell;
use std::time::Instant;
thread_local! {
    static MARKS: RefCell<Vec<(&'static str, Instant)>> = RefCell::new(Vec::with_capacity(9));
}
/// Record a boundary in the calling thread.
pub fn stage_mark(name: &'static str) {
    MARKS.with(|marks| marks.borrow_mut().push((name, Instant::now())));
}
/// Drain the elapsed intervals after the first token was observed.
pub fn stage_report() -> String {
    MARKS.with(|marks| {
        let mut marks = marks.borrow_mut();
        let value = marks.windows(2).map(|p| {
            format!("{}={}", p[1].0, (p[1].1 - p[0].1).as_nanos())
        }).collect::<Vec<_>>().join(" ");
        marks.clear();
        value
    })
}
