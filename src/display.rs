//! Binary payload for a browser-side display stretch.
//!
//! One call produces everything a GPU renderer needs to stretch an image
//! per slider or curve change without coming back here:
//!
//! - the **linear** pixel data, block-averaged down to a texture-friendly
//!   size,
//! - statistics for **every** channel, computed at full resolution so the
//!   transfer function a client derives matches what a full-resolution
//!   render will produce,
//! - a histogram of every channel, from which a client can reconstruct
//!   parameter-dependent order statistics (the linked MTF midtone needs a
//!   post-subtraction median) and draw the distribution behind a curve.
//!
//! The input must already be normalized to [0, 1] and must not be
//! stretched: the output of [`crate::pipeline::prepare`] for a stacked
//! image, or a live frame divided by its full-scale value.
//!
//! # Layout (version 2, little-endian)
//!
//! `[u32 header_len][JSON header, space-padded to a 4-byte boundary]`
//! `[u32 × hist_bins × channels histograms][pixel block]`
//!
//! The padding keeps the histogram and pixel blocks aligned for zero-copy
//! typed-array views on the JS side. Pixels are planar (all of channel 0,
//! then channel 1, ...), row 0 first: `f32`, or IEEE half floats (`f16`).
//!
//! The TypeScript parser lives in the stretchinator package
//! (`parseDisplayPayload`); change the layout in both places.
//!
//! # Version 1
//!
//! Version 1 was astra's private format: `stats` held the linked
//! statistics for color and the per-channel ones for mono, and there was
//! one histogram, of the green channel, for color only. A client could
//! therefore only solve a *linked* stretch. Version 2 carries both sets of
//! statistics and a histogram per channel, so each channel can be
//! stretched on its own.

use std::path::Path;

use rayon::prelude::*;
use serde::Serialize;

use crate::error::Error;
use crate::fits_io::read_fits;
use crate::image::Image;
use crate::pipeline::{prepare, PipelineConfig};
use crate::stretch::{mtf_stats_channel, mtf_stats_linked, MtfStats};

/// Payload layout version written by [`build_display_payload`].
pub const DISPLAY_PAYLOAD_VERSION: u32 = 2;

/// Sample format of the pixel block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PixelFormat {
    /// 32-bit floats. Four bytes a sample; exact enough for any preview.
    #[default]
    F32,
    /// IEEE 754 half floats. Two bytes a sample, uploadable as an `R16F`
    /// texture without conversion. Relative precision is about 1 in 2048
    /// at any level, which linear astro data (a sliver just above zero)
    /// keeps where 16-bit integers would not.
    F16,
}

impl PixelFormat {
    fn as_str(self) -> &'static str {
        match self {
            PixelFormat::F32 => "f32",
            PixelFormat::F16 => "f16",
        }
    }

    fn bytes_per_sample(self) -> usize {
        match self {
            PixelFormat::F32 => 4,
            PixelFormat::F16 => 2,
        }
    }
}

/// Options for [`build_display_payload`].
#[derive(Debug, Clone)]
pub struct DisplayPayloadOptions {
    /// Cap on the longer edge of the pixel block. The image is
    /// block-averaged by the smallest integer factor that fits.
    pub max_dim: usize,
    /// Histogram bins per channel over (0, 1]. 0 omits the histograms.
    pub hist_bins: usize,
    /// Sample format of the pixel block.
    pub pixel_format: PixelFormat,
    /// Passed through in the header: the SCNR strength a client should
    /// start from (see [`PipelineConfig::green_removal`]).
    pub green_removal: f64,
    /// Passed through in the header: the saturation a client should start
    /// from (see [`PipelineConfig::saturation`]).
    pub saturation: f64,
}

impl Default for DisplayPayloadOptions {
    fn default() -> Self {
        let pipeline = PipelineConfig::default();
        Self {
            max_dim: 2048,
            hist_bins: 1 << 16,
            pixel_format: PixelFormat::F32,
            green_removal: pipeline.green_removal,
            saturation: pipeline.saturation,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StatsJson {
    median: f64,
    p25: f64,
    mad: f64,
    count: usize,
}

impl From<MtfStats> for StatsJson {
    fn from(s: MtfStats) -> Self {
        Self {
            median: s.median,
            p25: s.p25,
            mad: s.mad,
            count: s.count,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HeaderJson {
    version: u32,
    /// Dimensions of the pixel block (possibly downsampled).
    width: usize,
    height: usize,
    channels: usize,
    /// Full-resolution dimensions the stats and histograms were computed at.
    full_width: usize,
    full_height: usize,
    /// Bins in each channel's histogram; 0 when there are none.
    hist_bins: usize,
    pixel_format: &'static str,
    /// Per-channel statistics for stretching each channel on its own
    /// ([`mtf_stats_channel`]): samples strictly inside (0, 1).
    stats: Vec<StatsJson>,
    /// Per-channel statistics for the linked color stretch
    /// ([`mtf_stats_linked`]): positive samples, MAD floored. Empty for
    /// mono, where the linked and per-channel stretch are the same thing.
    linked_stats: Vec<StatsJson>,
    /// The channel whose histogram the linked solution reads (green).
    ref_channel: usize,
    green_removal: f64,
    saturation: f64,
}

/// Build the display payload for an image that is already normalized to
/// [0, 1] and still linear.
pub fn build_display_payload(image: &Image, options: &DisplayPayloadOptions) -> Vec<u8> {
    let (w, h, n) = (image.width(), image.height(), image.num_channels());
    let is_color = image.is_color();

    // Full-resolution statistics: these define the transfer function, so
    // they must not see downsampled (noise-averaged) data
    let stats: Vec<StatsJson> = image
        .channels()
        .par_iter()
        .map(|ch| mtf_stats_channel(ch).into())
        .collect();
    let linked_stats: Vec<StatsJson> = if is_color {
        image
            .channels()
            .par_iter()
            .map(|ch| mtf_stats_linked(ch).into())
            .collect()
    } else {
        Vec::new()
    };

    let hists: Vec<Vec<u32>> = if options.hist_bins > 0 {
        image
            .channels()
            .par_iter()
            .map(|ch| histogram(ch, options.hist_bins))
            .collect()
    } else {
        Vec::new()
    };

    // Downsample for the texture; k = 1 is a plain cast
    let k = w.max(h).div_ceil(options.max_dim.max(1)).max(1);
    let (out_w, out_h) = (w.div_ceil(k), h.div_ceil(k));
    let pixels: Vec<Vec<f32>> = image
        .channels()
        .par_iter()
        .map(|ch| downsample_channel(ch, w, h, k))
        .collect();

    let header = HeaderJson {
        version: DISPLAY_PAYLOAD_VERSION,
        width: out_w,
        height: out_h,
        channels: n,
        full_width: w,
        full_height: h,
        hist_bins: options.hist_bins,
        pixel_format: options.pixel_format.as_str(),
        stats,
        linked_stats,
        ref_channel: std::cmp::min(1, n - 1),
        green_removal: options.green_removal,
        saturation: options.saturation,
    };

    assemble(&header, &hists, &pixels, options.pixel_format)
}

/// Read a FITS file, run the pre-stretch stages `config` selects
/// ([`prepare`]: normalize, gradient removal, renormalize) and build the
/// payload. The stretch fields of `config` are irrelevant here: the
/// stretch happens in the client.
pub fn build_display_payload_from_fits(
    path: impl AsRef<Path>,
    config: &PipelineConfig,
    options: &DisplayPayloadOptions,
) -> Result<Vec<u8>, Error> {
    let prepared = prepare(read_fits(path.as_ref())?, config);
    Ok(build_display_payload(&prepared, options))
}

/// Counts of the positive samples over (0, 1], `bins` uniform bins.
/// Zeros are left out: they are padding and clipped pixels, not sky.
fn histogram(data: &[f64], bins: usize) -> Vec<u32> {
    let mut hist = vec![0u32; bins];
    for &v in data {
        if v > 0.0 {
            let bin = ((v * bins as f64) as usize).min(bins - 1);
            hist[bin] += 1;
        }
    }
    hist
}

/// Block-average a channel by integer factor `k` (partial edge blocks
/// average over their actual pixel count), casting to f32.
fn downsample_channel(data: &[f64], w: usize, h: usize, k: usize) -> Vec<f32> {
    if k <= 1 {
        return data.iter().map(|&v| v as f32).collect();
    }
    let (ow, oh) = (w.div_ceil(k), h.div_ceil(k));
    let mut out = vec![0f32; ow * oh];
    for oy in 0..oh {
        let y0 = oy * k;
        let y1 = (y0 + k).min(h);
        for ox in 0..ow {
            let x0 = ox * k;
            let x1 = (x0 + k).min(w);
            let mut sum = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += data[y * w + x];
                }
            }
            out[oy * ow + ox] = (sum / ((y1 - y0) * (x1 - x0)) as f64) as f32;
        }
    }
    out
}

fn assemble(
    header: &HeaderJson,
    hists: &[Vec<u32>],
    pixels: &[Vec<f32>],
    format: PixelFormat,
) -> Vec<u8> {
    let mut json = serde_json::to_vec(header).expect("header is plain data");
    while json.len() % 4 != 0 {
        json.push(b' ');
    }

    let hist_bytes: usize = hists.iter().map(|h| h.len() * 4).sum();
    let pixel_bytes: usize = pixels
        .iter()
        .map(|ch| ch.len() * format.bytes_per_sample())
        .sum();
    let mut buf = Vec::with_capacity(4 + json.len() + hist_bytes + pixel_bytes);
    buf.extend_from_slice(&(json.len() as u32).to_le_bytes());
    buf.extend_from_slice(&json);
    for hist in hists {
        for &c in hist {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    for ch in pixels {
        match format {
            PixelFormat::F32 => {
                for &v in ch {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            PixelFormat::F16 => {
                for &v in ch {
                    buf.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                }
            }
        }
    }
    buf
}
