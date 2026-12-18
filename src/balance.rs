//! White balance for raw sensor frames, measured from the stars in the frame.
//!
//! A raw Bayer frame has no white balance: green is the most sensitive
//! channel, so every star comes out green. [`crate::enhance::color_calibrate`]
//! cannot fix that — it is offset-only by design, because after per-channel
//! normalization there is no white reference left. This balance takes its
//! white reference from the stars themselves, so it has to run on the data
//! **before** normalization, and the normalization that follows has to use one
//! range for all channels ([`crate::normalize`] with `linked: true`, or
//! [`crate::PipelineConfig::linked_normalization`]); a per-channel rescale
//! would partly undo it.
//!
//! Ported from the ESC telescope app's `stretch/balance.rs`.

use crate::image::Image;
use crate::stats;

/// Converts a median absolute deviation to a standard deviation.
const MAD_TO_SIGMA: f64 = 1.4826;

/// Settings for [`white_balance_from_stars`].
#[derive(Debug, Clone, PartialEq)]
pub struct WhiteBalanceParams {
    /// How far above the background, in units of noise, a pixel must be to
    /// count as a star.
    pub star_sigma: f64,
    /// Fewer star pixels than this and the measurement is not trusted.
    pub min_star_pixels: usize,
    /// A measured gain outside this range (inclusive) is taken to be a bad
    /// measurement.
    pub gain_range: (f64, f64),
    /// Red and blue gains used when nothing can be measured. The default,
    /// `(1.0, 1.0)`, leaves the colour alone. These depend on the sensor, so
    /// they are the caller's to supply: ESC passes `(1.3, 2.2)` for a Seestar
    /// S30, values read off one frame of M 31 rather than a calibration.
    pub fallback_gains: (f64, f64),
}

impl Default for WhiteBalanceParams {
    fn default() -> Self {
        Self {
            star_sigma: 10.0,
            min_star_pixels: 50,
            gain_range: (0.5, 4.0),
            fallback_gains: (1.0, 1.0),
        }
    }
}

/// What [`white_balance_from_stars`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhiteBalance {
    /// Gain applied to red (green's is 1).
    pub red_gain: f64,
    /// Gain applied to blue.
    pub blue_gain: f64,
    /// The gains were measured from this frame's stars; false means the
    /// fallback gains were used.
    pub measured: bool,
    /// Pixels that counted as star light.
    pub star_pixels: usize,
}

/// Balance a three-channel image in place: put the three backgrounds at the
/// same level (green's), then scale red and blue so the stars in the frame
/// are white on average.
///
/// The backgrounds are aligned by subtraction, not by scaling: scaling would
/// change the colour of everything above the background too. Each sample
/// becomes `max(0, pedestal + (v - level_c) * gain_c)`, with `level_c` the
/// channel's median and `pedestal` green's.
///
/// Run it on un-normalized data, and normalize afterwards with one range for
/// all channels (see the module docs). An image that is not three channels is
/// left untouched and reported as unmeasured with gains of 1.
pub fn white_balance_from_stars(image: &mut Image, params: &WhiteBalanceParams) -> WhiteBalance {
    if !image.is_color() {
        return WhiteBalance {
            red_gain: 1.0,
            blue_gain: 1.0,
            measured: false,
            star_pixels: 0,
        };
    }

    let levels: Vec<(f64, f64)> = image.channels().iter().map(|ch| background(ch)).collect();
    let balance = star_gains(image, &levels, params);
    let gains = [balance.red_gain, 1.0, balance.blue_gain];
    let pedestal = levels[1].0;

    for (i, ch) in image.channels_mut().iter_mut().enumerate() {
        let level = levels[i].0;
        for v in ch.iter_mut() {
            *v = (pedestal + (*v - level) * gains[i]).max(0.0);
        }
    }
    balance
}

/// Red and blue gains that make the summed star light equal in all channels.
fn star_gains(image: &Image, levels: &[(f64, f64)], params: &WhiteBalanceParams) -> WhiteBalance {
    let noise = (levels[0].1.powi(2) + levels[1].1.powi(2) + levels[2].1.powi(2)).sqrt() / 3.0;
    let threshold = params.star_sigma * noise;

    let mut sums = [0.0f64; 3];
    let mut count = 0usize;
    let (red, green, blue) = (image.channel(0), image.channel(1), image.channel(2));
    for ((r, g), b) in red.iter().zip(green).zip(blue) {
        let r = r - levels[0].0;
        let g = g - levels[1].0;
        let b = b - levels[2].0;
        if (r + g + b) / 3.0 > threshold {
            sums[0] += r;
            sums[1] += g;
            sums[2] += b;
            count += 1;
        }
    }

    let fallback = WhiteBalance {
        red_gain: params.fallback_gains.0,
        blue_gain: params.fallback_gains.1,
        measured: false,
        star_pixels: count,
    };
    if count < params.min_star_pixels || sums.iter().any(|s| *s <= 0.0) {
        return fallback;
    }
    let red_gain = sums[1] / sums[0];
    let blue_gain = sums[1] / sums[2];
    let plausible = |g: f64| g >= params.gain_range.0 && g <= params.gain_range.1;
    if plausible(red_gain) && plausible(blue_gain) {
        WhiteBalance {
            red_gain,
            blue_gain,
            measured: true,
            star_pixels: count,
        }
    } else {
        fallback
    }
}

/// Background level and noise of a channel: its median and scaled MAD.
fn background(data: &[f64]) -> (f64, f64) {
    if data.is_empty() {
        return (0.0, 0.0);
    }
    let mut buf = data.to_vec();
    let median = stats::median_in_place(&mut buf);
    for v in buf.iter_mut() {
        *v = (*v - median).abs();
    }
    (median, stats::median_in_place(&mut buf) * MAD_TO_SIGMA)
}
