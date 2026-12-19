//! A processing recipe: the pipeline as data.
//!
//! [`process`](crate::process) runs a fixed order of steps switched on and off
//! by a flat [`PipelineConfig`]. A [`Recipe`] is the same thing written down as
//! an ordered list of steps with their parameters, so it can be stored next to
//! the image it produced, opened again, edited, reordered and re-run:
//!
//! ```json
//! {
//!   "version": 1,
//!   "steps": [
//!     { "op": "gradient", "order": 2, "sigma": 2.5 },
//!     { "op": "stretch",
//!       "algorithm": { "method": "mtf", "bgPercent": 0.15, "sigma": 3.0, "linked": true } },
//!     { "op": "denoise", "threshold": 3.0, "enabled": false },
//!     { "op": "greenRemoval", "amount": 0.5 },
//!     { "op": "saturation", "amount": 1.25 }
//!   ]
//! }
//! ```
//!
//! # Shape
//!
//! A recipe has three phases, and [`Recipe::validate`] enforces them:
//!
//! 1. **Linear** steps work on the linear data: `whiteBalanceStars` (only as
//!    the first step, because it must see the data before normalization),
//!    `gradient`, `colorCalibrate`.
//! 2. Exactly one **tone** step takes the linear data to display values:
//!    `stretch` (one algorithm for the image) or `view` (per-channel stretch
//!    and curves, the document the browser library stretchinator edits).
//! 3. **Display** steps work on the stretched picture, in whatever order the
//!    recipe gives: `denoise`, `contrast`, `starReduction`, `greenRemoval`,
//!    `saturation`, `curve`.
//!
//! Normalization to 0..1 is not a step. It happens once before the first
//! `gradient`/`colorCalibrate`/tone step and again after every `gradient`
//! (which shifts the range), exactly as in [`process`](crate::process).
//!
//! A step with `"enabled": false` is kept, with its parameters, and skipped.
//! Every parameter has a default, so `{"op": "gradient"}` is a whole step;
//! serializing writes every parameter out, so a stored recipe does not change
//! meaning when a default changes.
//!
//! # Guarantee
//!
//! [`Recipe::from_config`] turns a [`PipelineConfig`] into the recipe with the
//! same result, sample for sample (`tests/recipe_test.rs`). That is what lets a
//! caller move from the flat configuration to recipes without any picture
//! changing.
//!
//! # Previews
//!
//! [`prepare_recipe`] runs the linear phase and returns the image the tone
//! step consumes, which is what
//! [`build_display_payload`](crate::build_display_payload) takes for a live
//! stretch in the browser; [`finish_recipe`] runs the rest. Running a whole
//! recipe on a downscaled copy is a fair preview of every step, but its
//! statistics are those of the copy, so an automatic stretch lands slightly
//! differently than at full size.

use std::fmt;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::autocrop::{self, AutocropParams, CropBounds};
use crate::balance::{white_balance_from_stars, WhiteBalanceParams};
use crate::curve::{apply_curve, Curve};
use crate::denoise::{self, DenoiseParams, ThresholdMode};
use crate::enhance;
use crate::gradient::{self, GradientParams};
use crate::image::Image;
use crate::pipeline::PipelineConfig;
use crate::stretch::{self, ShadowRule, StretchAlgorithm, StretchOptions};
use crate::view::{apply_view, image_planes, ChannelStretch, View};

/// The only recipe version there is.
pub const RECIPE_VERSION: u32 = 1;

/// The most steps a recipe may hold, switched off ones included.
///
/// A recipe can come from anyone who can reach an application's API, and
/// steps after the stretch may repeat, so without a bound one request could
/// hold a core for as long as it liked. No recipe an editor or
/// [`Recipe::from_config`] makes comes near this (the longest has ten).
pub const MAX_RECIPE_STEPS: usize = 32;

/// An ordered list of processing steps. See the [module docs](self).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Recipe {
    /// Must be [`RECIPE_VERSION`].
    pub version: u32,
    /// A label for people; nothing reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Detect dark stacking edges and keep them out of every statistic (the
    /// frame is never cropped).
    #[serde(default = "yes")]
    pub autocrop: bool,
    /// Normalize all channels with one range instead of one each. For data
    /// that is already colour balanced: a recipe that starts with
    /// `whiteBalanceStars` wants this on.
    #[serde(default)]
    pub linked_normalization: bool,
    pub steps: Vec<Step>,
}

/// One step of a recipe: an operation, and whether it runs.
///
/// In JSON the two are one object, `{"op": "gradient", "order": 2}`, with
/// `"enabled": false` added when the step is switched off.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub enabled: bool,
    pub op: StepOp,
}

impl Step {
    /// An enabled step.
    pub fn new(op: StepOp) -> Self {
        Self { enabled: true, op }
    }
}

impl From<StepOp> for Step {
    fn from(op: StepOp) -> Self {
        Self::new(op)
    }
}

impl Serialize for Step {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut value = serde_json::to_value(&self.op).map_err(serde::ser::Error::custom)?;
        if !self.enabled {
            if let Some(map) = value.as_object_mut() {
                map.insert("enabled".to_string(), serde_json::Value::Bool(false));
            }
        }
        value.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Step {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // `enabled` belongs to every step, and the operations refuse fields
        // they do not know, so it is taken out before the operation is read.
        let mut map = serde_json::Map::deserialize(deserializer)?;
        let enabled = match map.remove("enabled") {
            None => true,
            Some(serde_json::Value::Bool(b)) => b,
            Some(other) => {
                return Err(D::Error::custom(format!(
                    "enabled must be true or false, not {other}"
                )))
            }
        };
        let op = StepOp::deserialize(serde_json::Value::Object(map)).map_err(D::Error::custom)?;
        Ok(Self { enabled, op })
    }
}

/// What a step does. The JSON tag is `op`; names and fields are camelCase.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "op",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
pub enum StepOp {
    /// Linear, first step only. White balance measured from the stars
    /// ([`white_balance_from_stars`]), for a raw sensor frame. Leaves a mono
    /// image alone.
    WhiteBalanceStars {
        #[serde(default = "wb_star_sigma")]
        star_sigma: f64,
        #[serde(default = "wb_min_star_pixels")]
        min_star_pixels: usize,
        /// A measured gain outside `[low, high]` is not believed.
        #[serde(default = "wb_gain_range")]
        gain_range: (f64, f64),
        /// `[red, blue]` gains used when nothing can be measured.
        #[serde(default = "wb_fallback_gains")]
        fallback_gains: (f64, f64),
    },
    /// Linear. Background gradient removal ([`gradient::remove_gradient`]),
    /// then normalization again.
    Gradient {
        /// Polynomial order, 1 to 3.
        #[serde(default = "gradient_order")]
        order: usize,
        /// Sigma clip for the background samples.
        #[serde(default = "gradient_sigma")]
        sigma: f64,
    },
    /// Linear. Offset-only background colour neutralization
    /// ([`enhance::color_calibrate`]).
    ColorCalibrate {},
    /// Tone. One stretch for the image.
    Stretch {
        algorithm: StretchAlgorithm,
        /// For a linked MTF stretch of a colour image; ignored otherwise.
        #[serde(default)]
        shadow_rule: ShadowRule,
    },
    /// Tone. A stretchinator view: per-channel stretch, colour and curve,
    /// then green removal, saturation and a master curve
    /// ([`apply_view`]). The result is always three channels.
    ///
    /// When `view.linked` is set, the channels' own stretch numbers are
    /// replaced by one linked MTF stretch with `view.background` as the
    /// target and the `sigma` and `shadowRule` given here: the view document
    /// records that the stretch is linked but not these two.
    View {
        view: View,
        #[serde(default = "view_sigma")]
        sigma: f64,
        #[serde(default)]
        shadow_rule: ShadowRule,
    },
    /// Display. Starlet wavelet denoise ([`denoise::denoise`]).
    Denoise {
        #[serde(default = "denoise_scales")]
        scales: usize,
        /// In noise sigmas.
        #[serde(default = "denoise_threshold")]
        threshold: f64,
        #[serde(default)]
        mode: ThresholdMode,
    },
    /// Display. Mean-anchored contrast ([`enhance::contrast`]); 1 does nothing.
    Contrast { amount: f64 },
    /// Display. Dim the stars ([`enhance::reduce_stars`]).
    StarReduction {
        /// Luminance above which a pixel counts as a star, 0..1.
        #[serde(default = "star_threshold")]
        threshold: f64,
    },
    /// Display. SCNR green suppression, 0..1 ([`stretch::remove_green`]).
    GreenRemoval { amount: f64 },
    /// Display. Chroma scale, 1 does nothing ([`stretch::saturate`]).
    Saturation { amount: f64 },
    /// Display. A tone curve through `points`, applied to every channel
    /// ([`apply_curve`]).
    Curve { points: Vec<(f64, f64)> },
}

fn yes() -> bool {
    true
}
fn wb_star_sigma() -> f64 {
    WhiteBalanceParams::default().star_sigma
}
fn wb_min_star_pixels() -> usize {
    WhiteBalanceParams::default().min_star_pixels
}
fn wb_gain_range() -> (f64, f64) {
    WhiteBalanceParams::default().gain_range
}
fn wb_fallback_gains() -> (f64, f64) {
    WhiteBalanceParams::default().fallback_gains
}
fn gradient_order() -> usize {
    PipelineConfig::default().gradient_order
}
fn gradient_sigma() -> f64 {
    PipelineConfig::default().gradient_sigma
}
fn view_sigma() -> f64 {
    2.0
}
fn denoise_scales() -> usize {
    PipelineConfig::default().denoise_scales
}
fn denoise_threshold() -> f64 {
    PipelineConfig::default().denoise_threshold
}
fn star_threshold() -> f64 {
    PipelineConfig::default().star_threshold
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Phase {
    Linear,
    Tone,
    Display,
}

impl StepOp {
    /// The step's `op` name, as in JSON.
    pub fn name(&self) -> &'static str {
        match self {
            Self::WhiteBalanceStars { .. } => "whiteBalanceStars",
            Self::Gradient { .. } => "gradient",
            Self::ColorCalibrate {} => "colorCalibrate",
            Self::Stretch { .. } => "stretch",
            Self::View { .. } => "view",
            Self::Denoise { .. } => "denoise",
            Self::Contrast { .. } => "contrast",
            Self::StarReduction { .. } => "starReduction",
            Self::GreenRemoval { .. } => "greenRemoval",
            Self::Saturation { .. } => "saturation",
            Self::Curve { .. } => "curve",
        }
    }

    fn phase(&self) -> Phase {
        match self {
            Self::WhiteBalanceStars { .. } | Self::Gradient { .. } | Self::ColorCalibrate {} => {
                Phase::Linear
            }
            Self::Stretch { .. } | Self::View { .. } => Phase::Tone,
            _ => Phase::Display,
        }
    }

    /// Checks this step's own numbers.
    fn check(&self) -> Result<(), String> {
        match self {
            Self::WhiteBalanceStars {
                star_sigma,
                gain_range,
                fallback_gains,
                ..
            } => {
                positive("starSigma", *star_sigma)?;
                positive("gainRange low", gain_range.0)?;
                positive("gainRange high", gain_range.1)?;
                if gain_range.0 > gain_range.1 {
                    return Err("gainRange must be [low, high]".into());
                }
                positive("fallbackGains red", fallback_gains.0)?;
                positive("fallbackGains blue", fallback_gains.1)
            }
            Self::Gradient { order, sigma } => {
                if !(1..=3).contains(order) {
                    return Err(format!("order must be 1, 2 or 3, not {order}"));
                }
                positive("sigma", *sigma)
            }
            Self::ColorCalibrate {} => Ok(()),
            Self::Stretch { algorithm, .. } => check_algorithm(algorithm),
            Self::View { view, sigma, .. } => {
                at_least("sigma", *sigma, 0.0)?;
                check_view(view)
            }
            Self::Denoise {
                scales, threshold, ..
            } => {
                if !(1..=8).contains(scales) {
                    return Err(format!("scales must be 1 to 8, not {scales}"));
                }
                positive("threshold", *threshold)
            }
            Self::Contrast { amount } => within("amount", *amount, 1.0, 5.0),
            Self::StarReduction { threshold } => within("threshold", *threshold, 0.0, 1.0),
            Self::GreenRemoval { amount } => within("amount", *amount, 0.0, 1.0),
            Self::Saturation { amount } => within("amount", *amount, 0.0, 4.0),
            Self::Curve { points } => check_points("points", points),
        }
    }
}

fn finite(name: &str, v: f64) -> Result<(), String> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(format!("{name} must be a finite number"))
    }
}

fn positive(name: &str, v: f64) -> Result<(), String> {
    finite(name, v)?;
    if v > 0.0 {
        Ok(())
    } else {
        Err(format!("{name} must be greater than 0, not {v}"))
    }
}

fn at_least(name: &str, v: f64, low: f64) -> Result<(), String> {
    finite(name, v)?;
    if v >= low {
        Ok(())
    } else {
        Err(format!("{name} must be at least {low}, not {v}"))
    }
}

fn within(name: &str, v: f64, low: f64, high: f64) -> Result<(), String> {
    finite(name, v)?;
    if (low..=high).contains(&v) {
        Ok(())
    } else {
        Err(format!("{name} must be between {low} and {high}, not {v}"))
    }
}

/// Strictly inside 0..1: a background target or a median of exactly 0 or 1
/// has no stretch that reaches it.
fn fraction(name: &str, v: f64) -> Result<(), String> {
    finite(name, v)?;
    if v > 0.0 && v < 1.0 {
        Ok(())
    } else {
        Err(format!(
            "{name} must be between 0 and 1 (exclusive), not {v}"
        ))
    }
}

fn check_points(name: &str, points: &[(f64, f64)]) -> Result<(), String> {
    for (i, &(x, y)) in points.iter().enumerate() {
        within(&format!("{name}[{i}] x"), x, 0.0, 1.0)?;
        within(&format!("{name}[{i}] y"), y, 0.0, 1.0)?;
    }
    let mut xs: Vec<f64> = points.iter().map(|p| p.0).collect();
    xs.sort_by(f64::total_cmp);
    if xs.windows(2).any(|w| w[0] == w[1]) {
        return Err(format!("{name} has two points with the same x"));
    }
    Ok(())
}

fn check_percentiles(low: f64, high: f64) -> Result<(), String> {
    within("lowPercentile", low, 0.0, 100.0)?;
    within("highPercentile", high, 0.0, 100.0)?;
    if low >= high {
        return Err("lowPercentile must be below highPercentile".into());
    }
    Ok(())
}

fn check_algorithm(algorithm: &StretchAlgorithm) -> Result<(), String> {
    match *algorithm {
        StretchAlgorithm::Mtf {
            bg_percent, sigma, ..
        } => {
            fraction("bgPercent", bg_percent)?;
            at_least("sigma", sigma, 0.0)
        }
        StretchAlgorithm::Arcsinh { factor } | StretchAlgorithm::Log { factor } => {
            positive("factor", factor)
        }
        StretchAlgorithm::Linear {
            low_percentile,
            high_percentile,
        } => check_percentiles(low_percentile, high_percentile),
        StretchAlgorithm::Statistical {
            target_median,
            low_percentile,
            high_percentile,
        } => {
            fraction("targetMedian", target_median)?;
            check_percentiles(low_percentile, high_percentile)
        }
    }
}

fn check_view(view: &View) -> Result<(), String> {
    if view.channels.is_empty() {
        return Err("view has no channels".into());
    }
    fraction("view.background", view.background)?;
    within("view.saturation", view.saturation, 0.0, 4.0)?;
    within("view.greenRemoval", view.green_removal, 0.0, 1.0)?;
    check_points("view.master", &view.master)?;
    for ch in &view.channels {
        let id = &ch.id;
        for c in ch.color {
            finite(&format!("view channel {id} color"), c)?;
        }
        finite(&format!("view channel {id} black"), ch.black)?;
        finite(&format!("view channel {id} white"), ch.white)?;
        fraction(&format!("view channel {id} mid"), ch.mid)?;
        check_points(&format!("view channel {id} curve"), &ch.curve)?;
    }
    Ok(())
}

/// What is wrong with a recipe, and where.
#[derive(Debug, Clone, PartialEq)]
pub struct RecipeError {
    /// Index into [`Recipe::steps`], when one step is at fault.
    pub step: Option<usize>,
    pub message: String,
}

impl RecipeError {
    fn whole(message: impl Into<String>) -> Self {
        Self {
            step: None,
            message: message.into(),
        }
    }

    fn at(index: usize, op: &StepOp, message: impl fmt::Display) -> Self {
        Self {
            step: Some(index),
            message: format!("step {index} ({}): {message}", op.name()),
        }
    }
}

impl fmt::Display for RecipeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RecipeError {}

impl Recipe {
    /// A recipe from JSON, checked ([`Recipe::validate`]). The error says
    /// which step is wrong, in words meant to be shown to whoever wrote it.
    pub fn from_json(json: &str) -> Result<Self, RecipeError> {
        let recipe: Self =
            serde_json::from_str(json).map_err(|e| RecipeError::whole(e.to_string()))?;
        recipe.validate()?;
        Ok(recipe)
    }

    /// [`Recipe::from_json`] for a value already parsed.
    pub fn from_value(value: serde_json::Value) -> Result<Self, RecipeError> {
        let recipe: Self =
            serde_json::from_value(value).map_err(|e| RecipeError::whole(e.to_string()))?;
        recipe.validate()?;
        Ok(recipe)
    }

    /// The steps that run, with their index in [`Recipe::steps`].
    fn enabled(&self) -> impl Iterator<Item = (usize, &StepOp)> {
        self.steps
            .iter()
            .enumerate()
            .filter(|(_, s)| s.enabled)
            .map(|(i, s)| (i, &s.op))
    }

    /// Checks the version, every step's numbers (disabled steps too: they can
    /// be switched on), and the order of the enabled steps.
    pub fn validate(&self) -> Result<(), RecipeError> {
        if self.version != RECIPE_VERSION {
            return Err(RecipeError::whole(format!(
                "recipe version {} is not supported (this is version {RECIPE_VERSION})",
                self.version
            )));
        }
        if self.steps.len() > MAX_RECIPE_STEPS {
            return Err(RecipeError::whole(format!(
                "recipe has {} steps; at most {MAX_RECIPE_STEPS} are allowed",
                self.steps.len()
            )));
        }
        for (i, step) in self.steps.iter().enumerate() {
            step.op
                .check()
                .map_err(|m| RecipeError::at(i, &step.op, m))?;
        }

        let mut phase = Phase::Linear;
        let mut tone: Option<usize> = None;
        for (position, (i, op)) in self.enabled().enumerate() {
            if matches!(op, StepOp::WhiteBalanceStars { .. }) && position != 0 {
                return Err(RecipeError::at(
                    i,
                    op,
                    "must be the first step: it needs the data before normalization",
                ));
            }
            match op.phase() {
                Phase::Linear if phase != Phase::Linear => {
                    return Err(RecipeError::at(
                        i,
                        op,
                        "works on linear data, so it must come before the stretch or view step",
                    ));
                }
                Phase::Tone => {
                    if let Some(first) = tone {
                        return Err(RecipeError::at(
                            i,
                            op,
                            format!(
                                "step {first} already stretched the image; a recipe has one stretch or view step"
                            ),
                        ));
                    }
                    tone = Some(i);
                    phase = Phase::Display;
                }
                Phase::Display if phase != Phase::Display => {
                    return Err(RecipeError::at(
                        i,
                        op,
                        "works on the stretched picture, so it must come after the stretch or view step",
                    ));
                }
                _ => {}
            }
        }
        if tone.is_none() {
            return Err(RecipeError::whole(
                "recipe has no enabled stretch or view step",
            ));
        }
        Ok(())
    }

    /// The recipe that gives exactly what [`process`](crate::process) gives
    /// for `config`.
    pub fn from_config(config: &PipelineConfig) -> Self {
        let mut steps: Vec<Step> = Vec::new();
        if config.gradient_removal {
            steps.push(
                StepOp::Gradient {
                    order: config.gradient_order,
                    sigma: config.gradient_sigma,
                }
                .into(),
            );
        }
        if config.color_calibration {
            steps.push(StepOp::ColorCalibrate {}.into());
        }
        steps.push(
            StepOp::Stretch {
                algorithm: config.stretch.clone(),
                shadow_rule: config.shadow_rule,
            }
            .into(),
        );
        if config.denoise {
            steps.push(
                StepOp::Denoise {
                    scales: config.denoise_scales,
                    threshold: config.denoise_threshold,
                    mode: config.denoise_mode,
                }
                .into(),
            );
        }
        // `process` skips contrast at or below 1, green removal at or below
        // 0 and saturation at exactly 1; so does the recipe, by leaving the
        // step out.
        if config.contrast > 1.0 {
            steps.push(
                StepOp::Contrast {
                    amount: config.contrast,
                }
                .into(),
            );
        }
        if config.star_reduction {
            steps.push(
                StepOp::StarReduction {
                    threshold: config.star_threshold,
                }
                .into(),
            );
        }
        if config.green_removal > 0.0 {
            steps.push(
                StepOp::GreenRemoval {
                    amount: config.green_removal.min(1.0),
                }
                .into(),
            );
        }
        if config.saturation != 1.0 {
            steps.push(
                StepOp::Saturation {
                    amount: config.saturation,
                }
                .into(),
            );
        }
        Self {
            version: RECIPE_VERSION,
            name: None,
            autocrop: config.autocrop,
            linked_normalization: config.linked_normalization,
            steps,
        }
    }
}

/// Runs the linear phase: everything before the stretch or view step.
///
/// The result is normalized to 0..1 and is what the tone step consumes; hand
/// it to [`finish_recipe`], or to
/// [`build_display_payload`](crate::build_display_payload) for a live stretch
/// in the browser. Consumes the input and works in place, as
/// [`prepare`](crate::prepare) does.
pub fn prepare_recipe(mut image: Image, recipe: &Recipe) -> Result<Image, RecipeError> {
    recipe.validate()?;

    // Detect dark stacking edges once; use the interior for all statistics.
    let crop: CropBounds = if recipe.autocrop {
        autocrop::detect_edges(&image, &AutocropParams::default())
    } else {
        (0, 0, 0, 0)
    };

    let mut normalized = false;
    for (_, op) in recipe.enabled() {
        if op.phase() != Phase::Linear {
            break;
        }
        // White balance is the one step that wants the data as it came.
        if let StepOp::WhiteBalanceStars {
            star_sigma,
            min_star_pixels,
            gain_range,
            fallback_gains,
        } = op
        {
            white_balance_from_stars(
                &mut image,
                &WhiteBalanceParams {
                    star_sigma: *star_sigma,
                    min_star_pixels: *min_star_pixels,
                    gain_range: *gain_range,
                    fallback_gains: *fallback_gains,
                },
            );
            continue;
        }
        if !normalized {
            stretch::normalize(&mut image, crop, recipe.linked_normalization);
            normalized = true;
        }
        match op {
            StepOp::Gradient { order, sigma } => {
                gradient::remove_gradient(
                    &mut image,
                    &GradientParams {
                        order: *order,
                        sigma_clip: *sigma,
                        ..Default::default()
                    },
                );
                // Gradient removal shifts the range; renormalize so the
                // stretch sees the full 0..1 span.
                stretch::normalize(&mut image, crop, recipe.linked_normalization);
            }
            StepOp::ColorCalibrate {} => enhance::color_calibrate(&mut image, crop),
            _ => unreachable!("not a linear step"),
        }
    }
    if !normalized {
        stretch::normalize(&mut image, crop, recipe.linked_normalization);
    }
    Ok(image)
}

/// Runs the stretch or view step and everything after it, on the output of
/// [`prepare_recipe`] for the same recipe.
pub fn finish_recipe(linear: Image, recipe: &Recipe) -> Result<Image, RecipeError> {
    recipe.validate()?;
    let mut steps = recipe
        .enabled()
        .map(|(_, op)| op)
        .skip_while(|op| op.phase() == Phase::Linear);
    let tone = steps
        .next()
        .expect("a valid recipe has a stretch or view step");
    let mut image = apply_tone(linear, tone);
    for op in steps {
        apply_display(&mut image, op);
    }
    Ok(image)
}

/// Runs a whole recipe on raw image data and returns the picture, in 0..1.
///
/// The result has the input's channel count, except after a `view` step,
/// which always gives three.
pub fn run_recipe(image: Image, recipe: &Recipe) -> Result<Image, RecipeError> {
    let linear = prepare_recipe(image, recipe)?;
    finish_recipe(linear, recipe)
}

fn apply_tone(mut image: Image, op: &StepOp) -> Image {
    match op {
        StepOp::Stretch {
            algorithm,
            shadow_rule,
        } => {
            // As in `process`: the linked MTF stretch of a colour image is the
            // only stretch a shadow rule applies to.
            if let StretchAlgorithm::Mtf {
                bg_percent,
                sigma,
                linked: true,
            } = *algorithm
            {
                if *shadow_rule == ShadowRule::Noisiest && image.is_color() {
                    let solution = stretch::mtf_display_solution_with(
                        &image,
                        bg_percent,
                        sigma,
                        ShadowRule::Noisiest,
                    );
                    stretch::apply_mtf_solution(&mut image, &solution);
                    return image;
                }
            }
            stretch::stretch(
                image,
                &StretchOptions {
                    algorithm: algorithm.clone(),
                    autocrop: false,
                    pre_normalized: true,
                },
            )
        }
        StepOp::View {
            view,
            sigma,
            shadow_rule,
        } => {
            let mut planes = image_planes(&image);
            if view.linked {
                let solution = stretch::mtf_display_solution_with(
                    &image,
                    view.background,
                    *sigma,
                    *shadow_rule,
                );
                for (c, plane) in planes.iter_mut().enumerate() {
                    let black = solution.shadows[c.min(solution.shadows.len() - 1)];
                    plane.stretch = Some(ChannelStretch {
                        black,
                        white: black + 1.0 / solution.scale,
                        mid: solution.midtone,
                    });
                }
            }
            apply_view(&planes, image.width(), image.height(), view)
        }
        _ => unreachable!("not a tone step"),
    }
}

fn apply_display(image: &mut Image, op: &StepOp) {
    match op {
        StepOp::Denoise {
            scales,
            threshold,
            mode,
        } => {
            *image = denoise::denoise(
                image,
                &DenoiseParams {
                    n_scales: *scales,
                    threshold: *threshold,
                    mode: *mode,
                },
            );
            // Starlet reconstruction can overshoot slightly at hard edges.
            for ch in image.channels_mut() {
                for v in ch.iter_mut() {
                    *v = v.clamp(0.0, 1.0);
                }
            }
        }
        StepOp::Contrast { amount } => enhance::contrast(image, *amount),
        StepOp::StarReduction { threshold } => enhance::reduce_stars(image, *threshold),
        StepOp::GreenRemoval { amount } => stretch::remove_green(image, *amount),
        StepOp::Saturation { amount } => stretch::saturate(image, *amount),
        StepOp::Curve { points } => apply_curve(image, &Curve::new(points)),
        _ => unreachable!("not a display step"),
    }
}
