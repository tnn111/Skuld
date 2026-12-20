//! Multiply-adds at the sites where the arm64 build of Prodigal 2.6.3 fuses a·b + c into one rounding (spec 07 §7.1):
//! the upstream score, the missing-stop penalty, the intergenic modifier, the opposite-strand overlap, the GC score and
//! the start-training values. Prodigal's x86-64 build rounds the product and the sum separately, and the two builds
//! differ where that last bit decides a comparison: on 615 genomes, in the training of 10 and in a few start choices
//! (such as two start-tweak candidates of one gene that are equal in exact arithmetic and one ulp apart). Prodigal mode
//! follows the x86-64 build; Skuld's model and metagenome mode keep the fused form they were developed with.

use std::sync::atomic::{AtomicBool, Ordering};

static FUSED: AtomicBool = AtomicBool::new(true);

/// Fused (one rounding) or separate product and sum (two roundings), for the whole run.
pub fn set_fused(on: bool) {
    FUSED.store(on, Ordering::Relaxed);
}

/// a·b + c at one of the sites above.
#[inline]
pub fn madd(a: f64, b: f64, c: f64) -> f64 {
    if FUSED.load(Ordering::Relaxed) { a.mul_add(b, c) } else { a * b + c }
}
