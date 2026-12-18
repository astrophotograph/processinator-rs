//! Star-based white balance for raw sensor frames.

use processinator::{
    make_test_image, white_balance_from_stars, Image, SyntheticParams, WhiteBalanceParams,
};

/// A field of `n` pixels at `level` with a small ripple, plus one star of
/// height `star` every 20 pixels. (The fixture ESC's tests use.)
fn field(n: usize, level: f64, star: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let ripple = ((i % 7) as f64 - 3.0) * 0.0002;
            level + ripple + if i % 20 == 0 { star } else { 0.0 }
        })
        .collect()
}

fn rgb(r: Vec<f64>, g: Vec<f64>, b: Vec<f64>) -> Image {
    let n = r.len();
    Image::new_rgb(n / 40, 40, [r, g, b])
}

fn star_light(ch: &[f64], level: f64) -> f64 {
    ch.iter().step_by(20).map(|v| v - level).sum()
}

fn median(data: &[f64]) -> f64 {
    let mut v = data.to_vec();
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

// ---- ESC's three tests ----------------------------------------------------

#[test]
fn stars_come_out_white() {
    // Green twice as strong as red, four times as strong as blue.
    let mut image = rgb(
        field(4000, 0.015, 0.10),
        field(4000, 0.015, 0.20),
        field(4000, 0.015, 0.05),
    );
    let wb = white_balance_from_stars(&mut image, &WhiteBalanceParams::default());
    assert!(wb.measured);
    assert!((wb.red_gain - 2.0).abs() < 0.02, "red gain {}", wb.red_gain);
    assert!(
        (wb.blue_gain - 4.0).abs() < 0.04,
        "blue gain {}",
        wb.blue_gain
    );
    assert_eq!(wb.star_pixels, 200);
    let g = star_light(image.channel(1), 0.015);
    for c in [0, 2] {
        let ratio = star_light(image.channel(c), 0.015) / g;
        assert!((ratio - 1.0).abs() < 0.02, "star light ratio {ratio}");
    }
}

#[test]
fn unequal_backgrounds_end_up_level() {
    let mut image = rgb(
        field(4000, 0.010, 0.10),
        field(4000, 0.015, 0.10),
        field(4000, 0.020, 0.10),
    );
    white_balance_from_stars(&mut image, &WhiteBalanceParams::default());
    let levels: Vec<f64> = image.channels().iter().map(|ch| median(ch)).collect();
    for level in &levels {
        // green's level is the pedestal
        assert!((level - 0.015).abs() < 1e-9, "levels {levels:?}");
    }
}

#[test]
fn a_frame_without_stars_gets_the_fallback_gains_and_says_so() {
    let flat = field(4000, 0.015, 0.0);
    let before = flat.clone();
    let mut image = rgb(flat.clone(), flat.clone(), flat);
    // the default fallback changes nothing
    let wb = white_balance_from_stars(&mut image, &WhiteBalanceParams::default());
    assert_eq!((wb.red_gain, wb.blue_gain, wb.measured), (1.0, 1.0, false));
    for c in 0..3 {
        for (a, b) in image.channel(c).iter().zip(&before) {
            assert!((a - b).abs() < 1e-15);
        }
    }
    // a caller's fallback (ESC's Seestar values) is what gets used
    let params = WhiteBalanceParams {
        fallback_gains: (1.3, 2.2),
        ..Default::default()
    };
    let wb = white_balance_from_stars(&mut image, &params);
    assert_eq!((wb.red_gain, wb.blue_gain, wb.measured), (1.3, 2.2, false));
}

// ---- beyond ESC's ---------------------------------------------------------

#[test]
fn a_synthetic_star_field_with_known_attenuation_comes_back_neutral() {
    // Every channel is the same sky; red is at half strength and blue at 0.3.
    let field = make_test_image(&SyntheticParams {
        rgb: true,
        channel_balance: (0.5, 1.0, 0.3),
        n_stars: 150,
        seed: 7,
        ..Default::default()
    });
    let mut image = field.data;
    let wb = white_balance_from_stars(&mut image, &WhiteBalanceParams::default());
    assert!(wb.measured, "{wb:?}");
    assert!(wb.star_pixels >= 50);
    assert!((wb.red_gain - 2.0).abs() < 0.06, "red gain {}", wb.red_gain);
    assert!(
        (wb.blue_gain - 1.0 / 0.3).abs() < 0.1,
        "blue gain {}",
        wb.blue_gain
    );

    // backgrounds level
    let levels: Vec<f64> = image.channels().iter().map(|ch| median(ch)).collect();
    for l in &levels {
        assert!((l - levels[1]).abs() < 1e-6, "levels {levels:?}");
    }
    // star light (well above the background) equal across channels, within a few percent
    let above = |c: usize| -> f64 {
        image
            .channel(c)
            .iter()
            .zip(image.channel(1))
            .filter(|(_, g)| **g - levels[1] > 2000.0)
            .map(|(v, _)| v - levels[c])
            .sum()
    };
    let g = above(1);
    assert!(g > 0.0);
    for c in [0, 2] {
        let ratio = above(c) / g;
        assert!(
            (ratio - 1.0).abs() < 0.03,
            "channel {c} star light ratio {ratio}"
        );
    }
}

#[test]
fn too_few_star_pixels_is_not_trusted() {
    // two stars only
    let mut r = field(4000, 0.015, 0.0);
    let mut g = r.clone();
    let b = r.clone();
    for i in [100, 2000] {
        r[i] += 0.05;
        g[i] += 0.2;
    }
    let mut image = rgb(r, g, b);
    let params = WhiteBalanceParams {
        fallback_gains: (1.5, 2.0),
        ..Default::default()
    };
    let wb = white_balance_from_stars(&mut image, &params);
    assert!(!wb.measured);
    assert_eq!(wb.star_pixels, 2);
    assert_eq!((wb.red_gain, wb.blue_gain), (1.5, 2.0));
    // lowering the bar lets the same frame be measured
    let mut again = rgb(
        field(4000, 0.015, 0.1),
        field(4000, 0.015, 0.2),
        field(4000, 0.015, 0.1),
    );
    let lenient = WhiteBalanceParams {
        min_star_pixels: 1,
        ..Default::default()
    };
    assert!(white_balance_from_stars(&mut again, &lenient).measured);
}

#[test]
fn an_implausible_gain_falls_back() {
    // green ten times red: a gain of 10 is outside 0.5..4
    let mut image = rgb(
        field(4000, 0.015, 0.02),
        field(4000, 0.015, 0.20),
        field(4000, 0.015, 0.20),
    );
    let wb = white_balance_from_stars(&mut image, &WhiteBalanceParams::default());
    assert!(!wb.measured);
    assert_eq!((wb.red_gain, wb.blue_gain), (1.0, 1.0));
    assert_eq!(wb.star_pixels, 200);
    // widen the range and it is accepted
    let mut image = rgb(
        field(4000, 0.015, 0.02),
        field(4000, 0.015, 0.20),
        field(4000, 0.015, 0.20),
    );
    let wide = WhiteBalanceParams {
        gain_range: (0.1, 20.0),
        ..Default::default()
    };
    let wb = white_balance_from_stars(&mut image, &wide);
    assert!(wb.measured);
    assert!((wb.red_gain - 10.0).abs() < 0.2);
}

#[test]
fn colour_above_the_background_is_not_changed_by_levelling() {
    // Same star light in every channel, different backgrounds: gains are 1,
    // so what is above each background must be untouched.
    let mut image = rgb(
        field(4000, 0.010, 0.10),
        field(4000, 0.015, 0.10),
        field(4000, 0.030, 0.10),
    );
    let wb = white_balance_from_stars(&mut image, &WhiteBalanceParams::default());
    assert!(wb.measured);
    assert!((wb.red_gain - 1.0).abs() < 1e-9 && (wb.blue_gain - 1.0).abs() < 1e-9);
    for c in 0..3 {
        // a star pixel sits 0.10 (less its ripple) above the common level
        let star = image.channel(c)[20];
        let ripple = ((20 % 7) as f64 - 3.0) * 0.0002;
        assert!(
            (star - (0.015 + ripple + 0.10)).abs() < 1e-9,
            "channel {c}: {star}"
        );
    }
}

#[test]
fn nothing_goes_negative() {
    let mut r = field(4000, 0.015, 0.05);
    r[3] = 0.0; // far below the background, and red is scaled up
    let mut image = rgb(r, field(4000, 0.015, 0.2), field(4000, 0.015, 0.1));
    white_balance_from_stars(&mut image, &WhiteBalanceParams::default());
    assert!(image
        .channels()
        .iter()
        .all(|ch| ch.iter().all(|v| *v >= 0.0)));
    assert_eq!(image.channel(0)[3], 0.0);
}

#[test]
fn mono_is_untouched() {
    let data = field(4000, 0.015, 0.1);
    let mut image = Image::new_mono(100, 40, data.clone());
    let wb = white_balance_from_stars(&mut image, &WhiteBalanceParams::default());
    assert_eq!(
        (wb.red_gain, wb.blue_gain, wb.measured, wb.star_pixels),
        (1.0, 1.0, false, 0)
    );
    assert_eq!(image.channel(0), &data[..]);
}

// ---- the whole raw-frame path ----------------------------------------------

/// Mean of each channel over the bright star cores of a processed image.
fn star_core_means(out: &Image) -> [f64; 3] {
    let cores: Vec<usize> = (0..out.pixels_per_channel())
        .filter(|&i| out.channel(1)[i] > 0.5 && out.channel(1)[i] < 0.98)
        .collect();
    assert!(cores.len() > 100, "only {} star-core pixels", cores.len());
    [0, 1, 2].map(|c| cores.iter().map(|&i| out.channel(c)[i]).sum::<f64>() / cores.len() as f64)
}

#[test]
fn balance_then_shared_range_gives_white_stars() {
    use processinator::{process, PipelineConfig, ShadowRule};
    // A raw-like frame: red at half strength, blue at 0.3.
    let field = make_test_image(&SyntheticParams {
        rgb: true,
        channel_balance: (0.5, 1.0, 0.3),
        n_stars: 150,
        seed: 7,
        ..Default::default()
    });
    let cfg = |linked_normalization| PipelineConfig {
        autocrop: false,
        gradient_removal: false,
        linked_normalization,
        shadow_rule: ShadowRule::Noisiest,
        green_removal: 0.0,
        saturation: 1.0,
        ..Default::default()
    };

    // Unbalanced: stars are green.
    let raw = star_core_means(&process(field.data.clone(), &cfg(true)));
    assert!(
        raw[1] - raw[0] > 0.05 && raw[1] - raw[2] > 0.1,
        "unbalanced star cores {raw:?}"
    );

    let mut balanced = field.data.clone();
    assert!(white_balance_from_stars(&mut balanced, &WhiteBalanceParams::default()).measured);

    // Balanced and normalized with one range: white.
    let good = star_core_means(&process(balanced.clone(), &cfg(true)));
    assert!(
        (good[0] - good[1]).abs() < 0.02 && (good[2] - good[1]).abs() < 0.02,
        "balanced star cores {good:?}"
    );
}
