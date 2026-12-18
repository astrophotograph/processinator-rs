//! One normalization range for all channels, as an option.

mod common;

use processinator::{normalize, prepare, process, Image, PipelineConfig};

fn ramp(n: usize, scale: f64) -> Vec<f64> {
    // 100..1100 ADU-like, with a few bright pixels
    (0..n)
        .map(|i| scale * (100.0 + 1000.0 * (i as f64 / n as f64)))
        .collect()
}

fn scaled_rgb() -> Image {
    let n = 200 * 100;
    Image::new_rgb(200, 100, [ramp(n, 1.0), ramp(n, 0.5), ramp(n, 0.25)])
}

#[test]
fn linked_keeps_channel_ratios_and_per_channel_loses_them() {
    let mut linked = scaled_rgb();
    normalize(&mut linked, (0, 0, 0, 0), true);
    let mut own = scaled_rgb();
    normalize(&mut own, (0, 0, 0, 0), false);

    // The shared range runs from the lowest channel's low end (25) to the
    // highest channel's high end (1100): the three stay one plane scaled
    // by 1, 0.5 and 0.25, offset by the shared black point.
    let n = 200 * 100;
    let (vmin, vmax) = (0.25 * 100.0, 1100.0);
    for i in [n / 4, n / 2, 3 * n / 4] {
        for (c, scale) in [1.0, 0.5, 0.25].into_iter().enumerate() {
            let raw = scale * (100.0 + 1000.0 * (i as f64 / n as f64));
            let want = (raw - vmin) / (vmax - vmin);
            let got = linked.channel(c)[i];
            assert!(
                (got - want).abs() < 2e-3,
                "channel {c} pixel {i}: {got} vs {want}"
            );
        }
        // per-channel: each fills its own 0..1, so the three coincide
        let (r, g, b) = (own.channel(0)[i], own.channel(1)[i], own.channel(2)[i]);
        assert!((r - g).abs() < 1e-9 && (g - b).abs() < 1e-9);
    }
    // linked: red still twice green above the black point, mid-frame
    let i = n / 2;
    let ratio = linked.channel(0)[i] / linked.channel(1)[i];
    assert!(ratio > 1.9, "red/green {ratio}");
}

#[test]
fn off_is_bit_identical_to_the_default_pipeline() {
    let field = common::rgb_field();
    let default = PipelineConfig::default();
    assert!(!default.linked_normalization);
    let explicit = PipelineConfig {
        linked_normalization: false,
        ..Default::default()
    };
    let a = process(field.data.clone(), &default);
    let b = process(field.data.clone(), &explicit);
    assert_eq!(a.channels(), b.channels());
    // and the public entry point with linked off is what prepare does
    let cfg = PipelineConfig {
        gradient_removal: false,
        autocrop: false,
        ..Default::default()
    };
    let prepared = prepare(field.data.clone(), &cfg);
    let mut manual = field.data.clone();
    normalize(&mut manual, (0, 0, 0, 0), false);
    assert_eq!(prepared.channels(), manual.channels());
}

#[test]
fn the_pipeline_option_reaches_both_normalization_passes() {
    let field = common::rgb_field();
    for gradient_removal in [false, true] {
        let cfg = |linked| PipelineConfig {
            gradient_removal,
            autocrop: false,
            linked_normalization: linked,
            ..Default::default()
        };
        let own = prepare(field.data.clone(), &cfg(false));
        let linked = prepare(field.data.clone(), &cfg(true));
        // per channel: every channel reaches (nearly) 1; linked: only the brightest does
        let max = |img: &Image, c: usize| img.channel(c).iter().copied().fold(0.0, f64::max);
        for c in 0..3 {
            assert!(max(&own, c) > 0.999, "own channel {c}");
        }
        assert!(max(&linked, 0) > 0.999);
        // the fixture's blue is the weakest channel (balance 1, 0.85, 0.7): its
        // 99.99th percentile sits below the shared white point
        let p9999 = |img: &Image, c: usize| {
            let mut v = img.channel(c).to_vec();
            v.sort_by(f64::total_cmp);
            v[(v.len() as f64 * 0.9999) as usize - 1]
        };
        assert!(
            p9999(&linked, 2) < 0.9 && p9999(&own, 2) > 0.99,
            "gradient_removal={gradient_removal}: blue p99.99 linked {} own {}",
            p9999(&linked, 2),
            p9999(&own, 2)
        );
    }
}

#[test]
fn mono_is_the_same_either_way() {
    let n = 100 * 50;
    let mut a = Image::new_mono(100, 50, ramp(n, 1.0));
    let mut b = a.clone();
    normalize(&mut a, (0, 0, 0, 0), false);
    normalize(&mut b, (0, 0, 0, 0), true);
    assert_eq!(a.channel(0), b.channel(0));
}

#[test]
fn a_constant_channel_makes_no_nan() {
    let n = 100 * 50;
    // one flat channel among real ones
    for linked in [false, true] {
        let mut image = Image::new_rgb(100, 50, [ramp(n, 1.0), vec![300.0; n], ramp(n, 0.5)]);
        normalize(&mut image, (0, 0, 0, 0), linked);
        assert!(image
            .channels()
            .iter()
            .all(|ch| ch.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))));
        if !linked {
            assert!(image.channel(1).iter().all(|v| *v == 0.0));
        } else {
            // on the shared scale the flat channel keeps its level
            let want = (300.0 - 50.0) / (1100.0 - 50.0);
            assert!((image.channel(1)[0] - want).abs() < 2e-3);
        }
    }
    // everything flat
    for linked in [false, true] {
        let mut image = Image::new_rgb(100, 50, [vec![5.0; n], vec![5.0; n], vec![5.0; n]]);
        normalize(&mut image, (0, 0, 0, 0), linked);
        assert!(image
            .channels()
            .iter()
            .all(|ch| ch.iter().all(|v| *v == 0.0)));
    }
}

#[test]
fn statistics_come_from_the_interior() {
    // A bright border must not set the white point when the bounds exclude it.
    let (w, h) = (60, 40);
    let mut data = vec![100.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let border = y < 5 || y >= h - 5 || x < 5 || x >= w - 5;
            data[y * w + x] = if border {
                50_000.0
            } else {
                100.0 + (x + y) as f64
            };
        }
    }
    let mut image = Image::new_rgb(w, h, [data.clone(), data.clone(), data]);
    normalize(&mut image, (5, 5, 5, 5), true);
    // interior spans the range; the border clips to 1
    assert_eq!(image.channel(0)[0], 1.0);
    let mid = image.channel(0)[20 * w + 30];
    assert!(mid > 0.3 && mid < 0.8, "interior pixel {mid}");
}
