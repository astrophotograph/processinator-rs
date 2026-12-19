//! A view applied here must give the picture the browser draws from it.

use processinator::{
    apply_view, apply_view_to_image, auto_stretch, mtf_display_solution, stretch, ChannelStretch,
    ChannelView, Image, StretchAlgorithm, StretchOptions, View, ViewPlane,
};
use serde_json::Value;

/// Both copied from stretchinator's `fixtures/` directory, where
/// `src/fixtures.ts` generates them (`pixel-vectors.json` from
/// `src/gl/reference.ts`, the definition of the pipeline). When they change
/// there, copy them here again.
const PIXEL_VECTORS: &str = include_str!("fixtures/pixel-vectors.json");
const VIEW_EXAMPLES: &str = include_str!("fixtures/view-examples.json");
/// Also from stretchinator's `fixtures/`: small whole pictures before and
/// after contrast (`contrastImage` in `src/gl/reference.ts`).
const CONTRAST_VECTORS: &str = include_str!("fixtures/contrast-vectors.json");

fn channel(id: &str, color: [f64; 3]) -> ChannelView {
    ChannelView {
        id: id.into(),
        enabled: true,
        color,
        auto: false,
        black: 0.0,
        white: 1.0,
        mid: 0.5,
        curve: vec![(0.0, 0.0), (1.0, 1.0)],
    }
}

fn rgb_view() -> View {
    View {
        channels: vec![
            channel("R", [1.0, 0.0, 0.0]),
            channel("G", [0.0, 1.0, 0.0]),
            channel("B", [0.0, 0.0, 1.0]),
        ],
        linked: false,
        master: vec![(0.0, 0.0), (1.0, 1.0)],
        saturation: 1.0,
        green_removal: 0.0,
        background: 0.2,
    }
}

fn pixel(image: &Image) -> [f64; 3] {
    [
        image.channel(0)[0],
        image.channel(1)[0],
        image.channel(2)[0],
    ]
}

fn assert_rgb(got: [f64; 3], want: [f64; 3]) {
    for c in 0..3 {
        assert!(
            (got[c] - want[c]).abs() < 1e-12,
            "got {got:?}, wanted {want:?}"
        );
    }
}

fn median(data: &[f64]) -> f64 {
    let mut v = data.to_vec();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// A sky-like plane: a background level with deterministic noise and a few bright pixels.
fn sky(level: f64, noise: f64, n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f64) / (1u64 << 31) as f64 - 0.5;
            if i % 97 == 0 {
                0.6
            } else {
                level + noise * u
            }
        })
        .collect()
}

#[test]
fn matches_every_stretchinator_pixel_vector() {
    let cases: Value = serde_json::from_str(PIXEL_VECTORS).unwrap();
    let cases = cases.as_array().unwrap();
    assert!(
        cases.len() >= 20,
        "fixture looks truncated: {} cases",
        cases.len()
    );
    let mut with_contrast = 0;
    for case in cases {
        let name = case["name"].as_str().unwrap();
        // A case with `contrast` pins stretchinator's shader to a mean it is
        // handed. Contrast here is a separate step that takes the mean from
        // the picture itself, and `contrast-vectors.json` pins that (below).
        if case.get("contrast").is_some() {
            with_contrast += 1;
            continue;
        }
        let ids: Vec<String> = (0..case["channels"].as_array().unwrap().len())
            .map(|i| format!("c{i}"))
            .collect();
        let mut channels = Vec::new();
        let mut samples = Vec::new();
        for (ch, id) in case["channels"].as_array().unwrap().iter().zip(&ids) {
            let f = |v: &Value| v.as_f64().unwrap();
            channels.push(ChannelView {
                id: id.clone(),
                enabled: true,
                color: [f(&ch["color"][0]), f(&ch["color"][1]), f(&ch["color"][2])],
                auto: false,
                black: f(&ch["stretch"]["black"]),
                white: f(&ch["stretch"]["white"]),
                mid: f(&ch["stretch"]["mid"]),
                curve: serde_json::from_value(ch["curve"].clone()).unwrap(),
            });
            // The vector's stretch is used as given (the reference does not
            // raise white above black), so it goes in as an override.
            samples.push((
                [f(&ch["x"])],
                ChannelStretch {
                    black: f(&ch["stretch"]["black"]),
                    white: f(&ch["stretch"]["white"]),
                    mid: f(&ch["stretch"]["mid"]),
                },
            ));
        }
        let view = View {
            channels,
            linked: false,
            master: serde_json::from_value(case["master"].clone()).unwrap(),
            saturation: case["saturation"].as_f64().unwrap(),
            green_removal: case["greenRemoval"].as_f64().unwrap(),
            background: 0.2,
        };
        let planes: Vec<ViewPlane> = ids
            .iter()
            .zip(&samples)
            .map(|(id, (data, stretch))| ViewPlane {
                id,
                data,
                stretch: Some(*stretch),
            })
            .collect();
        let out = apply_view(&planes, 1, 1, &view);
        for c in 0..3 {
            let want = case["rgb"][c].as_f64().unwrap();
            let got = out.channel(c)[0];
            assert!(
                (got - want).abs() <= 1e-6,
                "{name}: component {c} is {got}, stretchinator has {want}"
            );
        }
    }
    assert!(
        cases.len() - with_contrast >= 20,
        "too few cases left without contrast"
    );
}

#[test]
fn reads_the_stretchinator_example_views() {
    let examples: Value = serde_json::from_str(VIEW_EXAMPLES).unwrap();
    let examples = examples.as_array().unwrap();
    assert!(examples.len() >= 3);
    for ex in examples {
        let name = ex["name"].as_str().unwrap();
        let view: View =
            serde_json::from_value(ex["view"].clone()).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!view.channels.is_empty(), "{name}");
        // and what it writes reads back the same (JSON numbers: 1 and 1.0 are one value)
        let written = serde_json::to_string(&view).unwrap();
        assert_eq!(
            serde_json::from_str::<View>(&written).unwrap(),
            view,
            "{name}"
        );
        assert!(
            written.contains("\"greenRemoval\""),
            "{name}: field names are stretchinator's"
        );
    }
}

#[test]
fn ignores_fields_an_application_added() {
    let mut json = serde_json::to_value(rgb_view()).unwrap();
    json["target"] = "M31".into();
    json["channels"][0]["source"] = "maia".into();
    let view: View = serde_json::from_value(json).unwrap();
    assert_eq!(view, rgb_view());
}

#[test]
fn a_neutral_view_returns_the_image() {
    let n = 6 * 4;
    let planes: [Vec<f64>; 3] = [
        (0..n).map(|i| i as f64 / n as f64).collect(),
        (0..n).map(|i| 1.0 - i as f64 / n as f64).collect(),
        (0..n).map(|i| (i % 5) as f64 / 5.0).collect(),
    ];
    let image = Image::new_rgb(6, 4, planes.clone());
    let out = apply_view_to_image(&image, &rgb_view());
    assert_eq!((out.width(), out.height(), out.num_channels()), (6, 4, 3));
    for c in 0..3 {
        for (got, want) in out.channel(c).iter().zip(&planes[c]) {
            assert!((got - want).abs() < 1e-12);
        }
    }
}

#[test]
fn auto_puts_each_channels_background_at_the_views_level() {
    // Three channels with very different sky levels: a colour cast.
    let n = 200 * 100;
    let image = Image::new_rgb(
        200,
        100,
        [
            sky(0.010, 0.002, n, 1),
            sky(0.030, 0.004, n, 2),
            sky(0.004, 0.001, n, 3),
        ],
    );
    let mut view = rgb_view();
    for c in &mut view.channels {
        c.auto = true;
    }
    for background in [0.2, 0.35] {
        view.background = background;
        let out = apply_view_to_image(&image, &view);
        for c in 0..3 {
            let m = median(out.channel(c));
            assert!(
                (m - background).abs() < 0.01,
                "channel {c}: background came out at {m}, wanted {background}"
            );
        }
    }
}

#[test]
fn auto_stretch_is_stretchinators() {
    // autoStretch(0.1, 0.01, 0.2) in stretchinator's maths.test.ts
    let s = auto_stretch(0.1, 0.01, 0.2);
    let black = 0.1 - 2.8 * 0.01 * 1.4826;
    assert!((s.black - black).abs() < 1e-15);
    assert_eq!(s.white, 1.0);
    // mid is the value for which mtf(mid, median - black) = background
    let above = 0.1 - black;
    let shown = (s.mid - 1.0) * above / ((2.0 * s.mid - 1.0) * above - s.mid);
    assert!((shown - 0.2).abs() < 1e-12);
    // nothing above the black point: a neutral midtone
    assert_eq!(auto_stretch(0.0, 0.0, 0.2).mid, 0.5);
}

#[test]
fn one_channels_settings_do_not_touch_the_others() {
    let n = 50;
    let data: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
    let image = Image::new_rgb(10, 5, [data.clone(), data.clone(), data.clone()]);
    let base = apply_view_to_image(&image, &rgb_view());
    let mut view = rgb_view();
    view.channels[0].black = 0.2;
    view.channels[0].mid = 0.25;
    view.channels[0].curve = vec![(0.0, 0.0), (0.4, 0.7), (1.0, 1.0)];
    let out = apply_view_to_image(&image, &view);
    assert_ne!(out.channel(0), base.channel(0));
    assert_eq!(out.channel(1), base.channel(1));
    assert_eq!(out.channel(2), base.channel(2));
}

#[test]
fn mono_filters_mix_by_colour() {
    // Hand-computed: H-alpha to red, OIII to green and blue (HOO), one pixel.
    let (ha, oiii) = ([0.5], [0.25]);
    let mut view = rgb_view();
    view.channels = vec![
        channel("Ha", [1.0, 0.0, 0.0]),
        channel("OIII", [0.0, 1.0, 1.0]),
    ];
    view.channels[1].white = 0.5; // 0.25 / 0.5 = 0.5
    let planes = [ViewPlane::new("OIII", &oiii), ViewPlane::new("Ha", &ha)];
    let out = apply_view(&planes, 1, 1, &view);
    assert_rgb(pixel(&out), [0.5, 0.5, 0.5]);

    // a single mono plane shown grey
    view.channels = vec![channel("L", [1.0, 1.0, 1.0])];
    let image = Image::new_mono(1, 1, vec![0.3]);
    let out = apply_view_to_image(&image, &view);
    assert_rgb(pixel(&out), [0.3, 0.3, 0.3]);
}

#[test]
fn disabled_channels_and_missing_planes_are_left_out() {
    let (r, g, b) = ([0.4], [0.5], [0.6]);
    let mut view = rgb_view();
    view.channels[1].enabled = false;
    let planes = [
        ViewPlane::new("R", &r),
        ViewPlane::new("G", &g),
        ViewPlane::new("B", &b),
    ];
    let out = apply_view(&planes, 1, 1, &view);
    assert_rgb(pixel(&out), [0.4, 0.0, 0.6]);

    // green enabled again but its plane is not supplied; a plane nobody names is ignored
    view.channels[1].enabled = true;
    let extra = [0.9];
    let planes = [
        ViewPlane::new("R", &r),
        ViewPlane::new("B", &b),
        ViewPlane::new("X", &extra),
    ];
    let out = apply_view(&planes, 1, 1, &view);
    assert_rgb(pixel(&out), [0.4, 0.0, 0.6]);
}

#[test]
#[should_panic(expected = "plane R is not 2x2")]
fn a_plane_of_the_wrong_size_is_refused() {
    let short = [0.1, 0.2];
    apply_view(&[ViewPlane::new("R", &short)], 2, 2, &rgb_view());
}

#[test]
fn a_linked_stretch_goes_in_as_overrides_and_matches_the_mtf_stretch() {
    // The linked solution, drawn through a view, is the library's own linked
    // MTF stretch: v' = MTF(midtone, clamp((v - shadows[c]) * scale)).
    let n = 120 * 80;
    let image = Image::new_rgb(
        120,
        80,
        [
            sky(0.012, 0.003, n, 4),
            sky(0.020, 0.003, n, 5),
            sky(0.008, 0.003, n, 6),
        ],
    );
    let sol = mtf_display_solution(&image, 0.22, 2.0);
    let mut view = rgb_view();
    view.linked = true;
    let ids = ["R", "G", "B"];
    let planes: Vec<ViewPlane> = (0..3)
        .map(|c| ViewPlane {
            id: ids[c],
            data: image.channel(c),
            stretch: Some(ChannelStretch {
                black: sol.shadows[c],
                white: sol.shadows[c] + 1.0 / sol.scale,
                mid: sol.midtone,
            }),
        })
        .collect();
    let out = apply_view(&planes, 120, 80, &view);

    // pre_normalized: stretch the data as it is, as mtf_display_solution saw it
    let mut options = StretchOptions::new(StretchAlgorithm::Mtf {
        bg_percent: 0.22,
        sigma: 2.0,
        linked: true,
    });
    options.autocrop = false;
    options.pre_normalized = true;
    let want = stretch(image.clone(), &options);
    let mut worst: f64 = 0.0;
    for c in 0..3 {
        for (a, b) in out.channel(c).iter().zip(want.channel(c)) {
            worst = worst.max((a - b).abs());
        }
    }
    assert!(
        worst < 1e-9,
        "differs from the linked MTF stretch by {worst}"
    );
}

/// The live editor previews contrast in the browser and the recipe's
/// `contrast` step renders it here; the two must be the same arithmetic.
#[test]
fn contrast_matches_every_stretchinator_contrast_vector() {
    let cases: Value = serde_json::from_str(CONTRAST_VECTORS).unwrap();
    let cases = cases.as_array().unwrap();
    assert!(cases.len() >= 5, "fixture looks truncated");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let channels: Vec<Vec<f64>> = serde_json::from_value(case["channels"].clone()).unwrap();
        let want: Vec<Vec<f64>> = serde_json::from_value(case["out"].clone()).unwrap();
        let width = channels[0].len();
        let mut image = Image::from_channels(width, 1, channels);
        processinator::contrast(&mut image, case["amount"].as_f64().unwrap());
        for (c, want) in want.iter().enumerate() {
            for (i, want) in want.iter().enumerate() {
                let got = image.channel(c)[i];
                assert!(
                    (got - want).abs() <= 1e-12,
                    "{name}: channel {c} sample {i} is {got}, stretchinator has {want}"
                );
            }
        }
    }
}
