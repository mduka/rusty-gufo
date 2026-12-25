//! The front end, without a device:
//! cargo test -p gufo-titanet --test host

#![allow(clippy::unwrap_used)]

mod support;

use gufo_titanet::features::{BINS, Features};

#[test]
fn the_front_end_matches_the_reference() {
    let features = Features::new().unwrap();
    let actual = features.compute(&support::clip("short"));
    let expected = support::golden("short.features");
    assert_eq!((actual.len(), actual.len() / BINS), (expected.len(), 250));
    let largest = actual.iter().zip(&expected).map(|(a, e)| (a - e).abs()).fold(0.0, f32::max);
    println!("largest difference {largest:.2e}");
    assert!(largest < 2e-3, "{largest}");

    assert_eq!(
        [159, 160, 320].map(|len| features.compute(&vec![0.0; len]).len() / BINS),
        [0, 1, 2]
    );
    // Silence has the same value everywhere, so nothing is left of it.
    assert!(features.compute(&[0.0; 1600]).iter().all(|value| *value == 0.0));
}
