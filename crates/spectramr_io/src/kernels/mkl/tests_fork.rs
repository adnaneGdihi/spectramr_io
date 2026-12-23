//! A child forked while another thread holds a lock of the MKL backend must not inherit it held.

use super::super::super::core::scoped_par::tests::in_forked_child;
use super::super::fft::Dir;
use super::dft;
use num_complex::Complex;
use std::any::Any;
use std::sync::mpsc;
use std::time::Duration;

/// Forks while `hold`'s guard lives on another thread; the child's transform must finish.
fn child_transforms_while(hold: impl FnOnce() -> Box<dyn Any> + Send + 'static) {
    let transform = || {
        let mut x = vec![Complex::new(1f32, 0.0); 2 * 16 * 16];
        dft::centred(None, &mut x, &[16, 16], Dir::Forward, 1).is_ok()
    };
    assert!(transform(), "the parent's MKL is open");
    let (held_tx, held_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        let g = hold();
        held_tx.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        drop(g);
    });
    held_rx.recv().unwrap();
    let status = in_forked_child(transform);
    holder.join().unwrap();
    assert_eq!(status, 0, "the child's transform failed");
}

#[test]
fn a_child_forked_while_the_descriptor_pool_is_held_transforms() {
    child_transforms_while(|| Box::new(dft::POOL.lock().unwrap()));
}

#[test]
fn a_child_forked_while_the_library_is_opened_transforms() {
    child_transforms_while(|| Box::new(super::fork::opening().unwrap()));
}
