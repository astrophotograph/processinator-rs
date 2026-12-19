//! Recipes: the format (pinned by `fixtures/recipe-examples.json`), and the
//! guarantee that a recipe made from a `PipelineConfig` gives exactly what
//! `process` gives.

mod common;

use common::*;
use processinator::synthetic::{make_test_image, SyntheticImage, SyntheticParams};
use processinator::{
    apply_mtf_solution, apply_view_to_image, finish_recipe, mtf_display_solution_with, normalize,
    prepare, prepare_recipe, process, run_recipe, white_balance_from_stars, Image, PipelineConfig,
    Recipe, ShadowRule, Step, StepOp, StretchAlgorithm, ThresholdMode, View, WhiteBalanceParams,
    RECIPE_VERSION,
};
use serde_json::{json, Value};

fn examples() -> Value {
    serde_json::from_str(include_str!("fixtures/recipe-examples.json")).unwrap()
}

/// Gradient, nebula, dark edges, hot pixels, a colour cast.
fn full_frame() -> SyntheticImage {
    make_test_image(&SyntheticParams {
        rgb: true,
        gradient_amplitude: 300.0,
        nebula_amplitude: 150.0,
        dark_edges: (10, 0, 14, 0),
        hot_pixels: 20,
        seed: 13,
        ..Default::default()
    })
}

fn assert_identical(a: &Image, b: &Image, what: &str) {
    assert_eq!(a.num_channels(), b.num_channels(), "{what}: channels");
    assert_eq!(a.width(), b.width(), "{what}: width");
    for c in 0..a.num_channels() {
        let (x, y) = (a.channel(c), b.channel(c));
        let differing = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "{what}: channel {c} differs in {differing} samples"
        );
    }
}

fn max_difference(a: &Image, b: &Image) -> f64 {
    let mut worst = 0.0f64;
    for c in 0..a.num_channels() {
        for (p, q) in a.channel(c).iter().zip(b.channel(c)) {
            worst = worst.max((p - q).abs());
        }
    }
    worst
}

fn stretch_step(algorithm: StretchAlgorithm) -> Step {
    StepOp::Stretch {
        algorithm,
        shadow_rule: ShadowRule::Quietest,
    }
    .into()
}

fn recipe(steps: Vec<Step>) -> Recipe {
    Recipe {
        version: RECIPE_VERSION,
        name: None,
        autocrop: true,
        linked_normalization: false,
        steps,
    }
}

// ── the format ──────────────────────────────────────────────────────────

#[test]
fn every_valid_example_is_accepted_and_survives_a_round_trip() {
    let examples = examples();
    let valid = examples["valid"].as_array().unwrap();
    assert!(valid.len() >= 6);
    for case in valid {
        let name = case["name"].as_str().unwrap();
        let recipe = Recipe::from_value(case["recipe"].clone())
            .unwrap_or_else(|e| panic!("\"{name}\" was refused: {e}"));
        let written = serde_json::to_value(&recipe).unwrap();
        let again = Recipe::from_value(written.clone())
            .unwrap_or_else(|e| panic!("\"{name}\" was refused after a round trip: {e}"));
        assert_eq!(recipe, again, "\"{name}\" changed in a round trip");
        // and from text, the way it is stored
        assert_eq!(Recipe::from_json(&written.to_string()).unwrap(), recipe);
    }
}

#[test]
fn every_invalid_example_is_refused_for_the_stated_reason() {
    let examples = examples();
    let invalid = examples["invalid"].as_array().unwrap();
    assert!(invalid.len() >= 18);
    for case in invalid {
        let name = case["name"].as_str().unwrap();
        let want = case["error"].as_str().unwrap();
        match Recipe::from_value(case["recipe"].clone()) {
            Ok(_) => panic!("\"{name}\" was accepted"),
            Err(e) => assert!(
                e.message.contains(want),
                "\"{name}\": expected an error containing {want:?}, got {:?}",
                e.message
            ),
        }
    }
}

#[test]
fn an_error_names_the_step() {
    let bad = json!({ "version": 1, "steps": [
        { "op": "gradient" },
        { "op": "stretch", "algorithm": { "method": "arcsinh", "factor": 0.1 } },
        { "op": "saturation", "amount": 9 }
    ]});
    let err = Recipe::from_value(bad).unwrap_err();
    assert_eq!(err.step, Some(2));
    assert_eq!(
        err.to_string(),
        "step 2 (saturation): amount must be between 0 and 4, not 9"
    );
    // a problem with the recipe as a whole names none
    let err = Recipe::from_value(json!({ "version": 1, "steps": [] })).unwrap_err();
    assert_eq!(err.step, None);
}

#[test]
fn defaults_are_the_pipeline_defaults_and_are_written_out() {
    let r = Recipe::from_value(json!({ "version": 1, "steps": [
        { "op": "gradient" },
        { "op": "stretch", "algorithm": { "method": "arcsinh", "factor": 0.1 } },
        { "op": "denoise" },
        { "op": "starReduction" }
    ]}))
    .unwrap();
    let d = PipelineConfig::default();
    assert!(r.autocrop);
    assert!(!r.linked_normalization);
    assert_eq!(
        r.steps[0].op,
        StepOp::Gradient {
            order: d.gradient_order,
            sigma: d.gradient_sigma
        }
    );
    assert_eq!(
        r.steps[2].op,
        StepOp::Denoise {
            scales: d.denoise_scales,
            threshold: d.denoise_threshold,
            mode: ThresholdMode::Hard
        }
    );
    assert_eq!(
        r.steps[3].op,
        StepOp::StarReduction {
            threshold: d.star_threshold
        }
    );
    // Stored recipes carry every number, so a changed default cannot change them.
    let written = serde_json::to_value(&r).unwrap();
    assert_eq!(
        written["steps"][0],
        json!({ "op": "gradient", "order": 2, "sigma": 2.5 })
    );
    assert_eq!(
        written["steps"][1],
        json!({ "op": "stretch", "algorithm": { "method": "arcsinh", "factor": 0.1 }, "shadowRule": "quietest" })
    );
    assert_eq!(written["autocrop"], json!(true));
    // `enabled` is written only when a step is off
    assert!(written["steps"][0].get("enabled").is_none());
}

#[test]
fn a_disabled_step_is_kept_and_skipped() {
    let frame = full_frame();
    let on = json!({ "version": 1, "steps": [
        { "op": "stretch", "algorithm": { "method": "mtf", "bgPercent": 0.2, "sigma": 2.0, "linked": true } },
        { "op": "saturation", "amount": 2.0 }
    ]});
    let mut off = on.clone();
    off["steps"][1]["enabled"] = json!(false);
    let mut without = on.clone();
    without["steps"].as_array_mut().unwrap().pop();

    let off = Recipe::from_value(off).unwrap();
    assert!(!off.steps[1].enabled);
    assert_eq!(off.steps[1].op, StepOp::Saturation { amount: 2.0 });
    assert_eq!(
        serde_json::to_value(&off).unwrap()["steps"][1]["enabled"],
        json!(false)
    );

    let a = run_recipe(frame.data.clone(), &off).unwrap();
    let b = run_recipe(frame.data.clone(), &Recipe::from_value(without).unwrap()).unwrap();
    assert_identical(&a, &b, "disabled step");
    let c = run_recipe(frame.data.clone(), &Recipe::from_value(on).unwrap()).unwrap();
    assert!(
        max_difference(&a, &c) > 0.01,
        "the enabled step did nothing"
    );
}

#[test]
fn running_an_invalid_recipe_is_an_error_not_a_panic() {
    let frame = mono_field();
    let bad = recipe(vec![StepOp::Gradient {
        order: 2,
        sigma: 2.5,
    }
    .into()]);
    assert!(run_recipe(frame.data.clone(), &bad).is_err());
    assert!(prepare_recipe(frame.data.clone(), &bad).is_err());
    assert!(finish_recipe(frame.data.clone(), &bad).is_err());
}

// ── the guarantee: a config's recipe is the config's picture ────────────

fn configs() -> Vec<(&'static str, PipelineConfig)> {
    let d = PipelineConfig::default;
    vec![
        ("default", d()),
        (
            "astra live stretch",
            PipelineConfig {
                stretch: StretchAlgorithm::Mtf {
                    bg_percent: 0.15,
                    sigma: 3.0,
                    linked: true,
                },
                ..d()
            },
        ),
        (
            "astra processing dialog, everything on",
            PipelineConfig {
                color_calibration: true,
                stretch: StretchAlgorithm::Statistical {
                    target_median: 0.18,
                    low_percentile: 0.5,
                    high_percentile: 99.9,
                },
                contrast: 1.3,
                star_reduction: true,
                denoise: true,
                denoise_threshold: 3.5,
                ..d()
            },
        ),
        (
            "arcsinh, soft denoise, no cosmetics",
            PipelineConfig {
                stretch: StretchAlgorithm::Arcsinh { factor: 0.12 },
                denoise: true,
                denoise_mode: ThresholdMode::Soft,
                denoise_scales: 3,
                green_removal: 0.0,
                saturation: 1.0,
                ..d()
            },
        ),
        (
            "log, cubic gradient",
            PipelineConfig {
                stretch: StretchAlgorithm::Log { factor: 0.2 },
                gradient_order: 3,
                gradient_sigma: 2.0,
                ..d()
            },
        ),
        (
            "nothing but a linear stretch",
            PipelineConfig {
                autocrop: false,
                gradient_removal: false,
                stretch: StretchAlgorithm::Linear {
                    low_percentile: 1.0,
                    high_percentile: 99.5,
                },
                green_removal: 0.0,
                saturation: 1.0,
                ..d()
            },
        ),
        (
            "raw frame: one range, noisiest channel",
            PipelineConfig {
                gradient_removal: false,
                linked_normalization: true,
                shadow_rule: ShadowRule::Noisiest,
                stretch: StretchAlgorithm::Mtf {
                    bg_percent: 0.2,
                    sigma: 2.0,
                    linked: true,
                },
                ..d()
            },
        ),
        (
            "unlinked MTF, contrast below one and green above one",
            PipelineConfig {
                stretch: StretchAlgorithm::Mtf {
                    bg_percent: 0.2,
                    sigma: 2.0,
                    linked: false,
                },
                contrast: 0.8,
                green_removal: 1.7,
                saturation: 0.6,
                ..d()
            },
        ),
    ]
}

#[test]
fn a_recipe_from_a_config_gives_exactly_what_process_gives() {
    let colour = full_frame();
    let mono = edged_field();
    for (name, config) in configs() {
        let recipe = Recipe::from_config(&config);
        recipe
            .validate()
            .unwrap_or_else(|e| panic!("{name}: from_config made an invalid recipe: {e}"));
        for (kind, frame) in [("colour", &colour), ("mono", &mono)] {
            let want = process(frame.data.clone(), &config);
            let got = run_recipe(frame.data.clone(), &recipe).unwrap();
            assert_identical(&got, &want, &format!("{name}, {kind}"));

            // and the same after the recipe has been stored and read back
            let stored = serde_json::to_string(&recipe).unwrap();
            let reread = Recipe::from_json(&stored).unwrap();
            assert_eq!(reread, recipe, "{name}: changed when stored");
        }
    }
}

#[test]
fn the_linear_phase_is_prepare() {
    let frame = full_frame();
    for (name, config) in configs() {
        // `prepare` stops before colour calibration, which a recipe counts as linear
        if config.color_calibration {
            continue;
        }
        let recipe = Recipe::from_config(&config);
        let want = prepare(frame.data.clone(), &config);
        let got = prepare_recipe(frame.data.clone(), &recipe).unwrap();
        assert_identical(&got, &want, name);
        let whole = run_recipe(frame.data.clone(), &recipe).unwrap();
        let finished = finish_recipe(got, &recipe).unwrap();
        assert_identical(&finished, &whole, name);
    }
}

// ── what a recipe can do that a config cannot ───────────────────────────

#[test]
fn the_order_of_display_steps_is_the_recipes() {
    let frame = full_frame();
    let stretch = || stretch_step(StretchAlgorithm::mtf());
    let a = recipe(vec![
        stretch(),
        StepOp::Contrast { amount: 1.8 }.into(),
        StepOp::Saturation { amount: 1.6 }.into(),
    ]);
    let b = recipe(vec![
        stretch(),
        StepOp::Saturation { amount: 1.6 }.into(),
        StepOp::Contrast { amount: 1.8 }.into(),
    ]);
    let ra = run_recipe(frame.data.clone(), &a).unwrap();
    let rb = run_recipe(frame.data.clone(), &b).unwrap();
    assert_unit_range(&ra);
    assert_unit_range(&rb);
    assert!(
        max_difference(&ra, &rb) > 1e-3,
        "reordering two steps changed nothing"
    );
}

#[test]
fn a_curve_step_bends_the_picture() {
    let frame = full_frame();
    let plain = recipe(vec![stretch_step(StretchAlgorithm::mtf())]);
    let mut curved = plain.clone();
    curved.steps.push(
        StepOp::Curve {
            points: vec![(0.0, 0.0), (0.5, 0.8), (1.0, 1.0)],
        }
        .into(),
    );
    let a = run_recipe(frame.data.clone(), &plain).unwrap();
    let b = run_recipe(frame.data.clone(), &curved).unwrap();
    assert_unit_range(&b);
    // a curve above the diagonal brightens, and never darkens
    for c in 0..3 {
        assert!(median(b.channel(c)) > median(a.channel(c)));
        assert!(a.channel(c).iter().zip(b.channel(c)).all(|(p, q)| q >= p));
    }
}

fn view_json(linked: bool) -> Value {
    let ch = |id: &str, color: [f64; 3]| {
        json!({ "id": id, "enabled": true, "color": color, "auto": true,
                "black": 0.0, "white": 1.0, "mid": 0.5, "curve": [[0, 0], [1, 1]] })
    };
    json!({
        "channels": [ch("R", [1.0, 0.0, 0.0]), ch("G", [0.0, 1.0, 0.0]), ch("B", [0.0, 0.0, 1.0])],
        "linked": linked, "master": [[0, 0], [1, 1]],
        "saturation": 1.0, "greenRemoval": 0.0, "background": 0.2
    })
}

#[test]
fn a_view_step_is_apply_view_on_the_prepared_image() {
    let frame = full_frame();
    let mut view = view_json(false);
    view["channels"][1]["curve"] = json!([[0, 0], [0.5, 0.35], [1, 1]]);
    view["saturation"] = json!(1.3);
    view["greenRemoval"] = json!(0.5);
    let r = Recipe::from_value(json!({ "version": 1, "steps": [
        { "op": "gradient" },
        { "op": "view", "view": view.clone() }
    ]}))
    .unwrap();
    let got = run_recipe(frame.data.clone(), &r).unwrap();

    let linear = prepare(frame.data.clone(), &PipelineConfig::default());
    let view: View = serde_json::from_value(view).unwrap();
    let want = apply_view_to_image(&linear, &view);
    assert_identical(&got, &want, "view step");
    assert_unit_range(&got);
}

#[test]
fn a_linked_view_is_the_linked_stretch() {
    let frame = full_frame();
    for (rule_name, rule) in [
        ("quietest", ShadowRule::Quietest),
        ("noisiest", ShadowRule::Noisiest),
    ] {
        let r = Recipe::from_value(json!({ "version": 1, "steps": [
            { "op": "gradient" },
            { "op": "view", "view": view_json(true), "sigma": 2.5, "shadowRule": rule_name }
        ]}))
        .unwrap();
        let got = run_recipe(frame.data.clone(), &r).unwrap();

        let mut want = prepare(frame.data.clone(), &PipelineConfig::default());
        let solution = mtf_display_solution_with(&want, 0.2, 2.5, rule);
        apply_mtf_solution(&mut want, &solution);
        // same function, written as (x - black) / (white - black) on one side
        // and (x - shadow) * scale on the other
        let worst = max_difference(&got, &want);
        assert!(worst < 1e-9, "{rule_name}: linked view differs by {worst}");
    }
}

#[test]
fn a_view_step_gives_a_mono_image_three_channels() {
    let frame = mono_field();
    let view = json!({
        "channels": [{ "id": "L", "enabled": true, "color": [1, 1, 1], "auto": true,
                       "black": 0.0, "white": 1.0, "mid": 0.5, "curve": [[0, 0], [1, 1]] }],
        "linked": false, "master": [[0, 0], [1, 1]],
        "saturation": 1.0, "greenRemoval": 0.0, "background": 0.2
    });
    let r = Recipe::from_value(json!({ "version": 1, "steps": [{ "op": "view", "view": view }] }))
        .unwrap();
    let got = run_recipe(frame.data.clone(), &r).unwrap();
    assert_eq!(got.num_channels(), 3);
    assert_identical(
        &Image::new_mono(got.width(), got.height(), got.channel(0).to_vec()),
        &Image::new_mono(got.width(), got.height(), got.channel(2).to_vec()),
        "grey",
    );
}

#[test]
fn white_balance_runs_before_normalization() {
    // A frame whose red and blue are weak, as a raw sensor frame's are.
    let mut frame = full_frame().data;
    for v in frame.channel_mut(0).iter_mut() {
        *v *= 0.6;
    }
    for v in frame.channel_mut(2).iter_mut() {
        *v *= 0.45;
    }
    let algorithm = StretchAlgorithm::Mtf {
        bg_percent: 0.2,
        sigma: 2.0,
        linked: true,
    };
    let r = Recipe {
        linked_normalization: true,
        autocrop: false,
        ..recipe(vec![
            StepOp::WhiteBalanceStars {
                star_sigma: 10.0,
                min_star_pixels: 50,
                gain_range: (0.5, 4.0),
                fallback_gains: (1.0, 1.0),
            }
            .into(),
            StepOp::Stretch {
                algorithm: algorithm.clone(),
                shadow_rule: ShadowRule::Noisiest,
            }
            .into(),
        ])
    };
    let got = run_recipe(frame.clone(), &r).unwrap();

    let mut by_hand = frame.clone();
    let balance = white_balance_from_stars(&mut by_hand, &WhiteBalanceParams::default());
    assert!(balance.measured, "the test frame has no measurable stars");
    assert!(balance.red_gain > 1.2 && balance.blue_gain > 1.5);
    normalize(&mut by_hand, (0, 0, 0, 0), true);
    let solution = mtf_display_solution_with(&by_hand, 0.2, 2.0, ShadowRule::Noisiest);
    apply_mtf_solution(&mut by_hand, &solution);
    assert_identical(&got, &by_hand, "white balance first");

    // and it did something: without the step the picture is different
    let mut without = r.clone();
    without.steps.remove(0);
    let plain = run_recipe(frame, &without).unwrap();
    assert!(max_difference(&got, &plain) > 0.01);
}
