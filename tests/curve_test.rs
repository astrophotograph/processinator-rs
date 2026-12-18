//! The tone curve must be the one the browser draws.

use processinator::{apply_curve, Curve, Image, CURVE_LUT_SIZE};
use serde_json::Value;

/// Copied from stretchinator (`fixtures/curve-vectors.json`), where
/// `src/fixtures.ts` generates it from the TypeScript implementation. When
/// that file changes, copy it here again.
const VECTORS: &str = include_str!("fixtures/curve-vectors.json");

fn pairs(v: &Value) -> Vec<(f64, f64)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
        .collect()
}

#[test]
fn matches_every_stretchinator_vector() {
    let sets: Value = serde_json::from_str(VECTORS).unwrap();
    let sets = sets.as_array().unwrap();
    assert!(
        sets.len() >= 8,
        "fixture looks truncated: {} sets",
        sets.len()
    );
    let mut checked = 0;
    for set in sets {
        let name = set["name"].as_str().unwrap();
        let curve = Curve::new(&pairs(&set["points"]));
        for (x, want) in pairs(&set["samples"]) {
            let got = curve.eval(x);
            assert!(
                (got - want).abs() <= 1e-12,
                "{name}: curve({x}) = {got}, stretchinator has {want}"
            );
            checked += 1;
        }
    }
    assert!(checked >= 8 * 33, "only {checked} samples checked");
}

#[test]
fn no_points_is_identity_and_one_point_is_constant() {
    let none = Curve::new(&[]);
    assert_eq!(none.eval(0.37), 0.37);
    assert!(none.is_identity());
    let one = Curve::new(&[(0.4, 0.7)]);
    assert_eq!(one.eval(0.0), 0.7);
    assert_eq!(one.eval(0.9), 0.7);
    assert!(!one.is_identity());
}

#[test]
fn points_may_come_in_any_order() {
    let sorted = Curve::new(&[(0.0, 0.0), (0.3, 0.5), (1.0, 1.0)]);
    let shuffled = Curve::new(&[(1.0, 1.0), (0.0, 0.0), (0.3, 0.5)]);
    assert_eq!(sorted, shuffled);
}

#[test]
fn passes_through_its_points_and_holds_the_ends() {
    let pts = [(0.1, 0.2), (0.4, 0.7), (0.8, 0.9)];
    let curve = Curve::new(&pts);
    for (x, y) in pts {
        assert!((curve.eval(x) - y).abs() < 1e-12);
    }
    assert_eq!(curve.eval(0.0), 0.2);
    assert_eq!(curve.eval(1.0), 0.9);
}

#[test]
fn rising_points_give_a_rising_curve() {
    // A steep step between flat runs is where an ordinary cubic overshoots.
    let curve = Curve::new(&[(0.0, 0.0), (0.45, 0.02), (0.55, 0.98), (1.0, 1.0)]);
    let mut prev = curve.eval(0.0);
    for i in 1..=1000 {
        let y = curve.eval(i as f64 / 1000.0);
        assert!(y >= prev, "falls at {i}: {prev} -> {y}");
        assert!((0.0..=1.0).contains(&y));
        prev = y;
    }
}

#[test]
fn lut_ends_are_the_end_points() {
    let curve = Curve::new(&[(0.0, 0.1), (0.5, 0.6), (1.0, 0.9)]);
    let lut = curve.lut(CURVE_LUT_SIZE);
    assert_eq!(lut.len(), 1024);
    assert_eq!(lut[0], 0.1);
    assert_eq!(lut[1023], 0.9);
    assert_eq!(lut[400], curve.eval(400.0 / 1023.0));
    assert!(curve.lut(0).is_empty());
}

#[test]
fn apply_curve_changes_every_channel_and_identity_changes_nothing() {
    let data: Vec<f64> = (0..12).map(|i| i as f64 / 11.0).collect();
    let mut image = Image::new_rgb(4, 3, [data.clone(), data.clone(), data.clone()]);
    apply_curve(&mut image, &Curve::identity());
    assert_eq!(image.channel(1), &data[..]);

    let curve = Curve::new(&[(0.0, 0.0), (0.5, 0.8), (1.0, 1.0)]);
    apply_curve(&mut image, &curve);
    for c in 0..3 {
        for (got, x) in image.channel(c).iter().zip(&data) {
            assert_eq!(*got, curve.eval(*x));
        }
    }
    assert!(image.channel(2)[5] > data[5]);
}
