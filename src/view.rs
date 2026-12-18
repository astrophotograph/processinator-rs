//! Renders an image from a "view": the document the browser library
//! stretchinator edits and draws on the GPU. Applying the same view here gives
//! the same picture at full resolution, which is what makes a saved image match
//! its preview.
//!
//! The pipeline, in this order (it is `src/gl/reference.ts` in stretchinator,
//! and `tests/fixtures/pixel-vectors.json` pins the two together):
//!
//! ```text
//! per channel:  v = clamp((x - black) / max(white - black, 1e-6), 0, 1)
//!               v = mtf(mid, v)
//!               v = curve(v)
//!               rgb += color * v
//! then:         green removal (SCNR, average-neutral)
//!               saturation around the plain mean of r, g, b; clamp to 0..1
//!               master curve on each of r, g, b
//! ```

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::curve::Curve;
use crate::image::Image;
use crate::stretch::mtf_stats_channel;

/// Shadows clipping point of the auto stretch, in sigmas below the median.
const SHADOWS_CLIP: f64 = -2.8;
/// Converts a median absolute deviation to a standard deviation.
const MAD_TO_SIGMA: f64 = 1.4826;

/// Black point, white point and midtone for one channel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChannelStretch {
    pub black: f64,
    pub white: f64,
    pub mid: f64,
}

/// One channel of a view. JSON field names are stretchinator's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelView {
    /// Which plane this is: "R", "G", "B" for a colour image, "L" for mono,
    /// or a filter name.
    pub id: String,
    pub enabled: bool,
    /// How much of the channel goes into red, green and blue.
    pub color: [f64; 3],
    /// Take black and mid from the channel's statistics; `black`, `white`
    /// and `mid` are then ignored.
    pub auto: bool,
    pub black: f64,
    pub white: f64,
    pub mid: f64,
    /// Control points (x, y) of the channel's curve.
    pub curve: Vec<(f64, f64)>,
}

/// How an image is shown. Mirrors stretchinator's `schema.json`; unknown
/// fields (an application's own additions) are ignored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct View {
    pub channels: Vec<ChannelView>,
    /// The colour channels share one transfer function. The stretch itself
    /// is solved by the caller (see [`ViewPlane::stretch`]); this flag only
    /// records the choice.
    pub linked: bool,
    /// Control points of the curve applied last, to red, green and blue alike.
    pub master: Vec<(f64, f64)>,
    pub saturation: f64,
    /// SCNR amount, 0..1.
    pub green_removal: f64,
    /// Where an auto stretch puts the sky background, 0..1.
    pub background: f64,
}

/// One input plane for [`apply_view`].
#[derive(Debug, Clone, Copy)]
pub struct ViewPlane<'a> {
    /// Matches a [`ChannelView::id`].
    pub id: &'a str,
    /// Linear samples, row-major.
    pub data: &'a [f64],
    /// Replaces the stretch the view's channel would give. Use it for a
    /// linked stretch (`black = shadows[c]`, `white = shadows[c] + 1/scale`,
    /// `mid = midtone` from an [`MtfSolution`](crate::MtfSolution)), or when
    /// `data` is not the image the statistics should come from (a crop, a
    /// downscaled copy): an auto stretch must use the statistics of the full
    /// image, which is what the display payload carries, to match the preview.
    pub stretch: Option<ChannelStretch>,
}

impl<'a> ViewPlane<'a> {
    pub fn new(id: &'a str, data: &'a [f64]) -> Self {
        Self {
            id,
            data,
            stretch: None,
        }
    }
}

/// The planes of an image under the ids a default view uses: "R", "G", "B"
/// for three channels, "L" for one.
pub fn image_planes(image: &Image) -> Vec<ViewPlane<'_>> {
    let ids: &[&str] = if image.is_color() {
        &["R", "G", "B"]
    } else {
        &["L"]
    };
    ids.iter()
        .zip(image.channels())
        .map(|(id, data)| ViewPlane::new(id, data))
        .collect()
}

/// The midtone transfer function, as stretchinator's `mtf`.
#[inline]
pub(crate) fn mtf(m: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if m == 0.5 {
        return x;
    }
    let denom = (2.0 * m - 1.0) * x - m;
    if denom.abs() < 1e-10 {
        return x;
    }
    (m - 1.0) * x / denom
}

/// Black point and midtone that put a channel's background at `background`:
/// stretchinator's `autoStretch`. `mad` is the raw median absolute deviation.
pub fn auto_stretch(median: f64, mad: f64, background: f64) -> ChannelStretch {
    let black = (median + SHADOWS_CLIP * mad * MAD_TO_SIGMA).clamp(0.0, 1.0);
    let above = median - black;
    let mid = if above <= 0.0 {
        0.5
    } else {
        mtf(background, above).clamp(1e-6, 1.0 - 1e-6)
    };
    ChannelStretch {
        black,
        white: 1.0,
        mid,
    }
}

impl ChannelView {
    /// The stretch this channel gets for `data`: its own numbers, or, when
    /// `auto`, one computed from the data's median and MAD.
    pub fn stretch_for(&self, data: &[f64], background: f64) -> ChannelStretch {
        if !self.auto {
            return ChannelStretch {
                black: self.black,
                white: self.white.max(self.black + 1e-6),
                mid: self.mid,
            };
        }
        let stats = mtf_stats_channel(data);
        auto_stretch(stats.median, stats.mad, background)
    }
}

struct Pass<'a> {
    data: &'a [f64],
    color: [f64; 3],
    stretch: ChannelStretch,
    curve: Curve,
}

/// Renders `view` over `planes` into a three-channel image in 0..1.
///
/// Each enabled channel of the view is drawn from the plane with its id; an
/// enabled channel with no plane is skipped, as the browser does, and so is a
/// plane no channel names. Every plane must hold `width * height` samples.
///
/// # Panics
///
/// If a plane that is used has the wrong length.
pub fn apply_view(planes: &[ViewPlane<'_>], width: usize, height: usize, view: &View) -> Image {
    let n = width * height;
    let passes: Vec<Pass<'_>> = view
        .channels
        .iter()
        .filter(|c| c.enabled)
        .filter_map(|c| {
            let plane = planes.iter().find(|p| p.id == c.id)?;
            assert_eq!(
                plane.data.len(),
                n,
                "plane {} is not {width}x{height}",
                c.id
            );
            Some(Pass {
                data: plane.data,
                color: c.color,
                stretch: plane
                    .stretch
                    .unwrap_or_else(|| c.stretch_for(plane.data, view.background)),
                curve: Curve::new(&c.curve),
            })
        })
        .collect();
    let master = Curve::new(&view.master);
    let (green_removal, saturation) = (view.green_removal, view.saturation);

    let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    {
        let [r, g, b] = &mut out;
        r.par_iter_mut()
            .zip(g.par_iter_mut())
            .zip(b.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((r, g), b))| {
                let rgb = render_pixel(
                    passes.iter().map(|p| (p.data[i], p)),
                    green_removal,
                    saturation,
                    &master,
                );
                *r = rgb[0];
                *g = rgb[1];
                *b = rgb[2];
            });
    }
    Image::new_rgb(width, height, out)
}

/// Renders `view` over an image whose channels are R, G, B (or a single L).
pub fn apply_view_to_image(image: &Image, view: &View) -> Image {
    apply_view(&image_planes(image), image.width(), image.height(), view)
}

#[inline]
fn render_pixel<'a>(
    samples: impl Iterator<Item = (f64, &'a Pass<'a>)>,
    green_removal: f64,
    saturation: f64,
    master: &Curve,
) -> [f64; 3] {
    let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
    for (x, p) in samples {
        let s = p.stretch;
        let mut v = ((x - s.black) / (s.white - s.black).max(1e-6)).clamp(0.0, 1.0);
        v = mtf(s.mid, v);
        v = p.curve.eval(v);
        r += p.color[0] * v;
        g += p.color[1] * v;
        b += p.color[2] * v;
    }

    // Green removal (SCNR, average-neutral), as `remove_green`.
    let neutral = (r + b) / 2.0;
    if g > neutral {
        g -= green_removal * (g - neutral);
    }

    // Saturation around the plain mean, as `saturate`.
    let lum = (r + g + b) / 3.0;
    r = (lum + saturation * (r - lum)).clamp(0.0, 1.0);
    g = (lum + saturation * (g - lum)).clamp(0.0, 1.0);
    b = (lum + saturation * (b - lum)).clamp(0.0, 1.0);

    [master.eval(r), master.eval(g), master.eval(b)]
}
