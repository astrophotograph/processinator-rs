# processinator

Astronomy image processing library. Converts linear FITS data into visually useful images using nonlinear stretch algorithms.

A Rust port of the Python [processinator](../processinator) package, seeded from the native stretch pipeline in the [astra](../astra) desktop app (`src-tauri/src/stretch/`). Compute-heavy stages are parallelized with rayon; there is no GPU/JAX backend — the Rust implementation fills that performance role.

## Usage

```rust
use processinator::{fits_to_image, PipelineConfig};
use std::path::Path;

// High-level: FITS file → PNG (stretch only, like the Python defaults)
let config = PipelineConfig { gradient_removal: false, ..Default::default() };
fits_to_image("my_image.fits", Some(Path::new("stretched.png")), &config)?;

// With gradient removal and denoising
let config = PipelineConfig { denoise: true, ..Default::default() };
fits_to_image("my_image.fits", Some(Path::new("stretched.png")), &config)?;

// Low-level: in-memory data → stretched data
use processinator::{read_fits, stretch, StretchOptions, StretchAlgorithm};

let data = read_fits("my_image.fits")?;
let stretched = stretch(&data, &StretchOptions::new(StretchAlgorithm::mtf()));

// Full pipeline control
use processinator::process;

let result = process(&data, &PipelineConfig {
    gradient_removal: true,
    denoise: true,
    denoise_threshold: 3.0,
    ..Default::default()
});
```

Images are the planar [`Image`] type: one or three row-major `f64` channel planes, mirroring the `(H, W)` / `(H, W, 3)` numpy layouts of the Python library and the channel-first layout of astro FITS files.

## Display payload (browser-side stretching)

For a renderer that stretches in the browser (the
[stretchinator](https://code.middlefork.org/astrophotograph/stretchinator)
package: real-time stretch and curves on the GPU), `build_display_payload`
packs a **linear** image, statistics and histograms into one binary blob:

```rust
use processinator::{
    build_display_payload, prepare, read_fits, DisplayPayloadOptions, PipelineConfig, PixelFormat,
};

// A stacked image: normalize and remove the gradient, but do not stretch
let prepared = prepare(read_fits("stack.fits")?, &PipelineConfig::default());
let payload = build_display_payload(
    &prepared,
    &DisplayPayloadOptions { max_dim: 2048, pixel_format: PixelFormat::F16, ..Default::default() },
);
```

The input must be in [0, 1] and unstretched: the output of `prepare`, or a live
frame divided by its full-scale value. `build_display_payload_from_fits` does
the read and `prepare` for you.

Layout, version 2, little-endian:
`[u32 header_len][JSON header, padded to 4 bytes][u32 × histBins × channels][pixels]`.
Pixels are planar, row 0 first, `f32` or half floats, block-averaged so the
longer edge fits `max_dim`. The header carries, for **every** channel and
computed at full resolution, `stats` (`mtf_stats_channel`: for stretching each
channel on its own) and, for color, `linkedStats` (`mtf_stats_linked`: for the
linked stretch), each `{median, p25, mad, count}`. See `src/display.rs` for the
field list.

Version 1 was astra's private format, with one set of statistics and a
histogram of the green channel only, so a client could solve only a linked
stretch. Version 2 is what makes per-channel stretching possible client-side.

## Applying a view (what the browser showed, at full resolution)

The browser library [stretchinator](https://code.middlefork.org/astrophotograph/stretchinator)
edits a *view* — per-channel black / white / midtone and a tone curve each, a
colour per channel, green removal, saturation and a master curve — and draws it
on the GPU from the display payload above. `apply_view` renders the same view
here, so a saved image matches its preview:

```rust
use processinator::{apply_view_to_image, prepare, read_fits, PipelineConfig, View};

let image = prepare(read_fits("stack.fits")?, &PipelineConfig::default());
let view: View = serde_json::from_str(&view_json)?; // as saved by the page
let shown = apply_view_to_image(&image, &view);     // 3 channels, 0..1
```

`apply_view` takes planes by id instead (`ViewPlane`), for mono filter images
mixed by colour (`"Ha"`, `"OIII"`, …) and for a stretch decided elsewhere: a
linked stretch goes in as `ViewPlane::stretch` on each plane (`black =
shadows[c]`, `white = shadows[c] + 1/scale`, `mid = midtone` from
`mtf_display_solution`). A channel with `auto` set takes its black point and
midtone from the statistics of the plane it is given, so give it the full image
(the payload's statistics are the full image's too).

The order of operations is fixed and is written out at the top of `src/view.rs`.
Three files copied from stretchinator pin the two implementations together:
`tests/fixtures/curve-vectors.json` (the tone curve, to 1e-12),
`tests/fixtures/pixel-vectors.json` (the whole pipeline for one pixel, to 1e-6)
and `tests/fixtures/contrast-vectors.json` (the `contrast` step over a small
picture, to 1e-12: stretchinator previews contrast after a view, around the
picture's mean, and the `contrast` step is what renders it). The pixel vectors
that carry a `contrast` are for stretchinator's shader, which is handed the
mean; they are skipped here. When the files change in stretchinator, copy them
here again. `Curve` and
`apply_curve` are usable on their own.

## Recipes (the pipeline as data)

`process` runs a fixed order of steps switched by a flat `PipelineConfig`. A
`Recipe` is the same thing written down: an ordered list of steps with their
parameters, as JSON. Store it beside the image it made and the user can open
it again, change one number or reorder two steps, and run it again.

```json
{
  "version": 1,
  "steps": [
    { "op": "gradient", "order": 2, "sigma": 2.5 },
    { "op": "stretch",
      "algorithm": { "method": "mtf", "bgPercent": 0.15, "sigma": 3.0, "linked": true } },
    { "op": "denoise", "threshold": 3.0, "enabled": false },
    { "op": "greenRemoval", "amount": 0.5 },
    { "op": "saturation", "amount": 1.25 }
  ]
}
```

```rust
use processinator::{read_fits, run_recipe, Recipe};

let recipe = Recipe::from_json(&stored)?;      // parsed and checked
let picture = run_recipe(read_fits(path)?, &recipe)?;
```

| Phase | Steps | Rule |
| --- | --- | --- |
| linear | `whiteBalanceStars`, `gradient`, `colorCalibrate` | before the tone step; `whiteBalanceStars` only first |
| tone | `stretch` (one algorithm) or `view` (per-channel stretch and curves) | exactly one enabled |
| display | `denoise`, `contrast`, `starReduction`, `greenRemoval`, `saturation`, `curve` | after the tone step, in the recipe's order |

- `"enabled": false` keeps a step and its numbers but skips it.
- Every parameter has a default (`{"op": "gradient"}` is a whole step), and
  writing a recipe out writes every parameter, so a stored recipe does not
  change when a default does. The stretch `algorithm` has no defaults.
- A recipe holds at most 32 steps (`MAX_RECIPE_STEPS`), switched-off ones
  included: recipes arrive over APIs, and steps after the stretch may repeat.
- Unknown operations and misspelt fields are refused. Errors name the step:
  `step 2 (saturation): amount must be between 0 and 4, not 9`. They are
  written to be shown to whoever, or whatever, wrote the recipe.
- `tests/fixtures/recipe-examples.json` lists recipes that must be accepted
  and recipes that must be refused, with the reason. Another reader of the
  format (a TypeScript schema, a chat tool) should pass the same file.
- `Recipe::from_config(&config)` is the recipe that gives exactly what
  `process(image, &config)` gives, sample for sample. Callers can move to
  recipes without a picture changing.
- `prepare_recipe` runs the linear phase (its result is what
  `build_display_payload` takes for a live stretch in the browser) and
  `finish_recipe` the rest.
- A `view` step whose view is `linked` solves one linked MTF stretch from
  `view.background` and the step's own `sigma` and `shadowRule`; the view
  document records that the stretch is linked but not those two numbers.

## Raw sensor frames (live previews)

A raw Bayer frame from a camera (a Seestar's star-view preview, say) is not a
stack: it has no white balance, and after balancing its channels are unequally
noisy. Three options, off by default, handle that. They came from the ESC
telescope app's fork of this code.

```rust
use processinator::{
    process, white_balance_from_stars, PipelineConfig, ShadowRule, WhiteBalanceParams,
};

// 1. White balance from the stars, on the un-normalized data.
let wb = white_balance_from_stars(
    &mut image,
    &WhiteBalanceParams {
        fallback_gains: (1.3, 2.2), // this sensor's, for frames with no stars
        ..Default::default()
    },
);
// wb.red_gain, wb.blue_gain, wb.measured (false: the fallback was used)

let shown = process(
    image,
    &PipelineConfig {
        // 2. One normalization range for all channels, or the balance is undone.
        linked_normalization: true,
        // 3. Let the noisiest channel set the shadow point.
        shadow_rule: ShadowRule::Noisiest,
        ..Default::default()
    },
);
```

- **`white_balance_from_stars`** levels the three backgrounds by subtraction
  and scales red and blue so the frame's stars are white on average. Its
  fallback gains are the caller's to give; the default `(1.0, 1.0)` changes
  nothing. `color_calibrate` is a different thing: offset-only, for stacks.
- **`linked_normalization`** (or `normalize(&mut image, bounds, true)`) maps
  all channels with one range. Use it for data that is already colour
  balanced. Leave it off for stacks with a sky cast, where a range per channel
  is doing useful work.
- **`ShadowRule::Noisiest`** changes one thing in the linked MTF stretch: the
  shared distance from median to shadow point is the largest channel's, not
  the smallest. With unequal noise the default clips the noisy channels inside
  their own noise: in the test frame (red 1.8x and blue 3.1x green's noise)
  20 % of blue's background went to zero, against 0.2 % with `Noisiest`.
  `mtf_display_solution_with` returns the solution under either rule and
  `apply_mtf_solution` applies one, so a display path stays exact.

## Algorithms

| Algorithm | Best for | Description |
|-----------|----------|-------------|
| **MTF** (default) | General use | Midtones Transfer Function with offset background neutralization |
| **Arcsinh** | Color preservation | Inverse hyperbolic sine, maintains color ratios |
| **Log** | High dynamic range | Logarithmic stretch |
| **Linear** | Quick preview | Simple percentile-based clip and scale |
| **Statistical** | Consistent output | Gamma correction targeting a specific median |

Algorithm parameters live on the enum variants:

```rust
let algo = StretchAlgorithm::Mtf { bg_percent: 0.25, sigma: 2.0, linked: true };
let result = stretch(&data, &StretchOptions::new(algo));
```

The linked MTF is tuned on real one-shot-color captures (Seestar stacks):
per-channel background offsets are chosen so the sky comes out neutral
without rescaling channels (a multiplicative rescale rebalances signal by
noise ratios and kills H-alpha red), the shadow clip is anchored on the
lower quartile so frame-filling glow like the LMC survives, and the
pipeline finishes with SCNR-style green suppression (`green_removal`) and
a mild saturation boost (`saturation`) — both `PipelineConfig` fields,
also available directly as [`remove_green`] and [`saturate`].

## Denoising

`denoise()` implements starlet (à trous B3-spline) wavelet thresholding —
the standard astronomy approach (Starck & Murtagh). The noise level is
estimated automatically from the finest wavelet scale, so there is no
noise parameter to tune.

```rust
use processinator::{denoise, DenoiseParams, ThresholdMode};

let quiet = denoise(&data, &DenoiseParams::default());          // hard thresholding
let smooth = denoise(&data, &DenoiseParams {
    mode: ThresholdMode::Soft,                                  // smoother, for starless data
    ..Default::default()
});
let gentle = denoise(&data, &DenoiseParams {
    threshold: 2.0,                                             // threshold in noise sigmas
    ..Default::default()
});
```

Why it's astronomically safe:

- Stars and real structure produce wavelet coefficients far above the
  noise threshold and pass through untouched — hard mode preserves
  bright-star photometry exactly.
- The coarse residual (faint nebulosity, sky background) is never
  thresholded, so large-scale signal survives.

In the pipeline, denoising runs on the *stretched* image rather than the
linear data. Normalization and the MTF anchor their black point and
shadow clip on the noise width; denoising first collapses those
statistics, the black point climbs into the faintest real signal, and
dark nebulosity comes out inky. Post-stretch, the tone mapping is
identical with or without denoising.

## Synthetic test images

`processinator::synthetic` generates linear test frames with known ground
truth (star catalog, noise-free reference) — useful for testing any
processing code, not just this library's:

```rust
use processinator::synthetic::{make_test_image, SyntheticParams};
use processinator::write_fits;

let img = make_test_image(&SyntheticParams {
    height: 512,
    width: 512,
    rgb: true,
    gradient_amplitude: 300.0,  // sky gradient
    nebula_amplitude: 150.0,    // large-scale nebulosity
    dark_edges: (10, 0, 14, 0), // stacking artifacts
    hot_pixels: 20,
    seed: 13,
    ..Default::default()
});
img.data;   // observed frame (signal + noise)
img.clean;  // noise-free truth
img.stars;  // star catalog: x, y, peak amplitude
write_fits(&img.data, "test.fits")?;
```

The generator uses its own small deterministic RNG (SplitMix64), so a given
seed produces bit-identical images on every platform and library version.
Seeds do **not** reproduce the numpy images from the Python package.

`cargo run --release --example make_test_images` writes a set of example
FITS files (plus stretched PNG previews) to `examples/images/` for manual
experimentation.

## Showcase — real-capture comparison pages

`cargo run --release --example showcase` builds static comparison pages
from real captures dropped in `showcase/input/` (e.g. a Seestar FITS plus
its on-device JPEG): an interactive slider comparing any two renditions,
a side-by-side pipeline-stage grid, and a FITS-header-style processing
log with real timings from your machine. `tests/showcase_test.rs` also
runs those captures through the full pipeline as a smoke test. See
[showcase/README.md](showcase/README.md).

## Relationship to astra

Astra's `src-tauri/src/stretch/` module is the ancestor of this crate: its
MTF, gradient-removal, and autocrop code was brought over nearly verbatim
(medians/percentiles now use numpy-compatible interpolation to match the
Python reference). Astra's `generate_preview(fits, out, params)` maps to:

```rust
fits_to_image(fits_path, Some(out_path), &PipelineConfig {
    autocrop: true,
    gradient_removal: true,
    stretch: StretchAlgorithm::Mtf { bg_percent, sigma, linked: true },
    ..Default::default()
})
```

## License

AGPL-3.0
