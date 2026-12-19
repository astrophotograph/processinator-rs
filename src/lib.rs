//! Processinator — astronomy image processing library.
//!
//! Converts linear FITS data into visually useful images using nonlinear
//! stretch algorithms, with optional background gradient removal, starlet
//! wavelet denoising, and dark stacking-edge detection. A Rust port of the
//! Python `processinator` package, seeded from the native pipeline in the
//! astra desktop app.
//!
//! ```no_run
//! use processinator::{fits_to_image, PipelineConfig};
//!
//! // High-level: FITS file → PNG, with gradient removal and denoising
//! let config = PipelineConfig {
//!     denoise: true,
//!     ..Default::default()
//! };
//! let image = fits_to_image(
//!     "my_image.fits",
//!     Some(std::path::Path::new("stretched.png")),
//!     &config,
//! )?;
//! # Ok::<(), processinator::Error>(())
//! ```
//!
//! Lower-level entry points: [`stretch`] for a plain stretch, [`process`]
//! for full pipeline control over in-memory data, and [`make_test_image`]
//! for synthetic frames with known ground truth.

pub mod autocrop;
pub mod balance;
pub mod curve;
pub mod denoise;
pub mod display;
pub mod enhance;
mod error;
pub mod fits_io;
pub mod gradient;
pub mod image;
pub mod pipeline;
pub mod recipe;
mod stats;
pub mod stretch;
pub mod synthetic;
pub mod view;

pub use self::autocrop::{autocrop, detect_edges, AutocropParams, CropBounds};
pub use self::balance::{white_balance_from_stars, WhiteBalance, WhiteBalanceParams};
pub use self::curve::{apply_curve, Curve, CURVE_LUT_SIZE};
pub use self::denoise::{denoise, DenoiseParams, ThresholdMode};
pub use self::display::{
    build_display_payload, build_display_payload_from_fits, DisplayPayloadOptions, PixelFormat,
    DISPLAY_PAYLOAD_VERSION,
};
pub use self::enhance::{color_calibrate, contrast, reduce_stars};
pub use self::error::Error;
pub use self::fits_io::{fits_to_image, read_fits, to_dynamic_image, write_fits};
pub use self::gradient::{remove_gradient, GradientParams};
pub use self::image::Image;
pub use self::pipeline::{prepare, prepare_with_bounds, process, PipelineConfig};
pub use self::recipe::{
    finish_recipe, prepare_recipe, run_recipe, Recipe, RecipeError, Step, StepOp, MAX_RECIPE_STEPS,
    RECIPE_VERSION,
};
pub use self::stretch::{
    apply_mtf_solution, mtf_display_solution, mtf_display_solution_with, mtf_stats_channel,
    mtf_stats_linked, normalize, remove_green, saturate, stretch, MtfSolution, MtfStats,
    ShadowRule, StretchAlgorithm, StretchOptions,
};
pub use self::synthetic::{make_test_image, Star, SyntheticImage, SyntheticParams};
pub use self::view::{
    apply_view, apply_view_to_image, auto_stretch, image_planes, ChannelStretch, ChannelView, View,
    ViewPlane,
};
