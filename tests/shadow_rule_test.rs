//! Which channel sets the shadow point of a linked MTF stretch.

use processinator::{
    mtf_display_solution, mtf_display_solution_with, process, Image, PipelineConfig, ShadowRule,
    StretchAlgorithm,
};

/// Deterministic standard-normal-ish noise (sum of uniforms).
struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

const W: usize = 240;
const H: usize = 160;
const BACKGROUND: f64 = 0.10;
/// Noise per channel: green quiet, red 1.8x, blue 3.1x — a raw Bayer frame
/// after white balance multiplied red and blue up.
const NOISE: [f64; 3] = [0.0018, 0.0010, 0.0031];

/// Balanced channels (same background, same white stars), unequal noise.
/// Already in 0..1, so the pipeline's normalization is skipped by the caller.
fn frame() -> (Image, Vec<bool>) {
    let mut rng = Rng(11);
    let n = W * H;
    let mut star = vec![false; n];
    let mut signal = vec![BACKGROUND; n];
    for s in 0..60 {
        let (cx, cy) = (7 + (s * 37) % (W - 14), 7 + (s * 53) % (H - 14));
        let amp = 0.05 + 0.5 * ((s % 7) as f64 / 7.0);
        for dy in -4i32..=4 {
            for dx in -4i32..=4 {
                let i = (cy as i32 + dy) as usize * W + (cx as i32 + dx) as usize;
                signal[i] += amp * (-((dx * dx + dy * dy) as f64) / 4.0).exp();
                star[i] = true;
            }
        }
    }
    let channels: [Vec<f64>; 3] = std::array::from_fn(|c| {
        signal
            .iter()
            .map(|v| (v + NOISE[c] * rng.normal()).clamp(0.0, 1.0))
            .collect()
    });
    (Image::new_rgb(W, H, channels), star)
}

fn config(rule: ShadowRule) -> PipelineConfig {
    PipelineConfig {
        autocrop: false,
        gradient_removal: false,
        // the frame is balanced and on one scale already; keep it that way
        linked_normalization: true,
        stretch: StretchAlgorithm::Mtf {
            bg_percent: 0.22,
            sigma: 2.0,
            linked: true,
        },
        shadow_rule: rule,
        green_removal: 0.0,
        saturation: 1.0,
        ..Default::default()
    }
}

fn background_stats(image: &Image, star: &[bool], c: usize) -> (f64, f64) {
    let mut bg: Vec<f64> = image
        .channel(c)
        .iter()
        .zip(star)
        .filter(|(_, s)| !**s)
        .map(|(v, _)| *v)
        .collect();
    let clipped = bg.iter().filter(|v| **v == 0.0).count() as f64 / bg.len() as f64;
    bg.sort_by(f64::total_cmp);
    (bg[bg.len() / 2], clipped)
}

#[test]
fn the_noisiest_rule_stops_the_noisy_channels_clipping_to_black() {
    let (image, star) = frame();
    let quiet = process(image.clone(), &config(ShadowRule::Quietest));
    let noisy = process(image, &config(ShadowRule::Noisiest));

    let (_, blue_clipped_quiet) = background_stats(&quiet, &star, 2);
    let (_, blue_clipped_noisy) = background_stats(&noisy, &star, 2);
    println!("blue background clipped to zero: quietest {blue_clipped_quiet:.4}, noisiest {blue_clipped_noisy:.4}");
    assert!(
        blue_clipped_quiet > 0.05,
        "expected visible clipping with the default rule: {blue_clipped_quiet}"
    );
    assert!(
        blue_clipped_noisy * 5.0 < blue_clipped_quiet,
        "noisiest rule should clip several times less: {blue_clipped_noisy} vs {blue_clipped_quiet}"
    );
    let (_, red_q) = background_stats(&quiet, &star, 0);
    let (_, red_n) = background_stats(&noisy, &star, 0);
    assert!(red_n <= red_q);
}

#[test]
fn the_background_stays_neutral_under_both_rules() {
    let (image, star) = frame();
    for rule in [ShadowRule::Quietest, ShadowRule::Noisiest] {
        let out = process(image.clone(), &config(rule));
        let medians: Vec<f64> = (0..3).map(|c| background_stats(&out, &star, c).0).collect();
        println!("{rule:?}: background medians {medians:?}");
        for m in &medians {
            assert!(
                (m - medians[1]).abs() < 0.02,
                "{rule:?}: background medians {medians:?}"
            );
        }
        // green, the reference, lands on the requested background
        assert!((medians[1] - 0.22).abs() < 0.02, "{rule:?}: {medians:?}");
    }
}

#[test]
fn stars_stay_neutral_under_both_rules() {
    let (image, star) = frame();
    for rule in [ShadowRule::Quietest, ShadowRule::Noisiest] {
        let out = process(image.clone(), &config(rule));
        // mean over the bright star cores
        let mean = |c: usize| {
            let v: Vec<f64> = out
                .channel(c)
                .iter()
                .zip(&star)
                .zip(out.channel(1))
                .filter(|((_, s), g)| **s && **g > 0.6)
                .map(|((v, _), _)| *v)
                .collect();
            assert!(v.len() > 50);
            v.iter().sum::<f64>() / v.len() as f64
        };
        let (r, g, b) = (mean(0), mean(1), mean(2));
        assert!(
            (r - g).abs() < 0.01 && (b - g).abs() < 0.01,
            "{rule:?}: star cores {r} {g} {b}"
        );
    }
}

#[test]
fn the_default_is_quietest_and_unchanged() {
    assert_eq!(ShadowRule::default(), ShadowRule::Quietest);
    assert_eq!(PipelineConfig::default().shadow_rule, ShadowRule::Quietest);
    let (image, _) = frame();
    assert_eq!(
        mtf_display_solution(&image, 0.22, 2.0),
        mtf_display_solution_with(&image, 0.22, 2.0, ShadowRule::Quietest)
    );
}

#[test]
fn the_noisiest_rule_lowers_shadows_never_raises_them() {
    let (image, _) = frame();
    let q = mtf_display_solution(&image, 0.22, 2.0);
    let n = mtf_display_solution_with(&image, 0.22, 2.0, ShadowRule::Noisiest);
    for (a, b) in n.shadows.iter().zip(&q.shadows) {
        assert!(a < b, "noisiest {:?} quietest {:?}", n.shadows, q.shadows);
    }
    // every channel's median sits the same distance above its shadow, in both
    let dist = |sol: &processinator::MtfSolution| -> Vec<f64> {
        (0..3)
            .map(|c| {
                let mut v = image.channel(c).to_vec();
                v.sort_by(f64::total_cmp);
                v[v.len() / 2] - sol.shadows[c]
            })
            .collect()
    };
    for d in [dist(&q), dist(&n)] {
        assert!(
            (d[0] - d[1]).abs() < 2e-4 && (d[2] - d[1]).abs() < 2e-4,
            "{d:?}"
        );
    }
}

#[test]
fn other_stretches_ignore_the_rule() {
    let (image, _) = frame();
    for stretch in [
        StretchAlgorithm::Mtf {
            bg_percent: 0.22,
            sigma: 2.0,
            linked: false,
        },
        StretchAlgorithm::Arcsinh { factor: 0.1 },
    ] {
        let cfg = |rule| PipelineConfig {
            stretch: stretch.clone(),
            ..config(rule)
        };
        let a = process(image.clone(), &cfg(ShadowRule::Quietest));
        let b = process(image.clone(), &cfg(ShadowRule::Noisiest));
        assert_eq!(a.channels(), b.channels());
    }
}
