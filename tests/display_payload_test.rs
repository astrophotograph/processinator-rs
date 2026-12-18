//! The display payload (layout version 2): what a browser-side renderer
//! receives. These tests pin the layout the TypeScript parser in
//! stretchinator reads, and that the statistics are the full-resolution
//! ones the stretch functions themselves would compute.

mod common;

use processinator::{
    build_display_payload, build_display_payload_from_fits, mtf_stats_channel, mtf_stats_linked,
    prepare, write_fits, DisplayPayloadOptions, Image, PipelineConfig, PixelFormat,
    DISPLAY_PAYLOAD_VERSION,
};

struct Parsed {
    header: serde_json::Value,
    /// One histogram per channel (empty when hist_bins is 0).
    hists: Vec<Vec<u32>>,
    /// One plane per channel, decoded to f32 whatever the wire format.
    planes: Vec<Vec<f32>>,
}

fn parse(payload: &[u8]) -> Parsed {
    let header_len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    assert_eq!(header_len % 4, 0, "header must be 4-byte aligned");
    let header: serde_json::Value = serde_json::from_slice(&payload[4..4 + header_len]).unwrap();
    let mut off = 4 + header_len;

    let n = header["channels"].as_u64().unwrap() as usize;
    let bins = header["histBins"].as_u64().unwrap() as usize;
    let (w, h) = (
        header["width"].as_u64().unwrap() as usize,
        header["height"].as_u64().unwrap() as usize,
    );

    let mut hists = Vec::new();
    if bins > 0 {
        for _ in 0..n {
            hists.push(
                payload[off..off + bins * 4]
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            );
            off += bins * 4;
        }
    }
    assert_eq!(off % 4, 0, "pixel block must be 4-byte aligned");

    let bytes = match header["pixelFormat"].as_str().unwrap() {
        "f32" => 4,
        "f16" => 2,
        other => panic!("unknown pixel format {other}"),
    };
    let mut planes = Vec::new();
    for _ in 0..n {
        let block = &payload[off..off + w * h * bytes];
        planes.push(if bytes == 4 {
            block
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        } else {
            block
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect()
        });
        off += w * h * bytes;
    }
    assert_eq!(off, payload.len(), "payload has trailing or missing bytes");

    Parsed {
        header,
        hists,
        planes,
    }
}

/// A prepared (normalized, still linear) synthetic field.
fn prepared(rgb: bool) -> Image {
    let field = if rgb {
        common::rgb_field()
    } else {
        common::mono_field()
    };
    prepare(field.data, &PipelineConfig::default())
}

fn options(max_dim: usize) -> DisplayPayloadOptions {
    DisplayPayloadOptions {
        max_dim,
        hist_bins: 4096,
        ..Default::default()
    }
}

fn stat(v: &serde_json::Value, key: &str) -> f64 {
    v[key].as_f64().unwrap()
}

/// Equal to the last bit or so. The header is written with shortest
/// round-trip formatting, but serde_json's default *parser* (used only by
/// these tests) may be one ulp off, so exact equality would test the parser.
fn assert_same(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= want.abs() * 4.0 * f64::EPSILON,
        "{what}: {got} vs {want}"
    );
}

#[test]
fn rgb_header_and_layout() {
    let image = prepared(true);
    let p = parse(&build_display_payload(&image, &options(1 << 20)));

    assert_eq!(p.header["version"], DISPLAY_PAYLOAD_VERSION);
    assert_eq!(p.header["version"], 2);
    assert_eq!(p.header["channels"], 3);
    assert_eq!(p.header["width"], image.width());
    assert_eq!(p.header["height"], image.height());
    assert_eq!(p.header["fullWidth"], image.width());
    assert_eq!(p.header["fullHeight"], image.height());
    assert_eq!(p.header["histBins"], 4096);
    assert_eq!(p.header["pixelFormat"], "f32");
    assert_eq!(p.header["refChannel"], 1);
    // Pass-through of the pipeline defaults a client starts from
    assert_eq!(
        p.header["greenRemoval"],
        PipelineConfig::default().green_removal
    );
    assert_eq!(p.header["saturation"], PipelineConfig::default().saturation);

    assert_eq!(p.hists.len(), 3);
    assert_eq!(p.planes.len(), 3);
}

#[test]
fn stats_are_the_full_resolution_ones_for_every_channel() {
    let image = prepared(true);
    // Heavily downsampled: the stats must not change with the texture size
    let p = parse(&build_display_payload(&image, &options(32)));

    let stats = p.header["stats"].as_array().unwrap();
    let linked = p.header["linkedStats"].as_array().unwrap();
    assert_eq!(stats.len(), 3);
    assert_eq!(linked.len(), 3);

    for c in 0..3 {
        let own = mtf_stats_channel(image.channel(c));
        assert_same(stat(&stats[c], "median"), own.median, "median");
        assert_same(stat(&stats[c], "p25"), own.p25, "p25");
        assert_same(stat(&stats[c], "mad"), own.mad, "mad");
        assert_eq!(stats[c]["count"].as_u64().unwrap() as usize, own.count);

        let l = mtf_stats_linked(image.channel(c));
        assert_same(stat(&linked[c], "median"), l.median, "linked median");
        assert_same(stat(&linked[c], "p25"), l.p25, "linked p25");
        assert_same(stat(&linked[c], "mad"), l.mad, "linked mad");
        assert_eq!(linked[c]["count"].as_u64().unwrap() as usize, l.count);
    }

    // The channels of the cast field differ, so per-channel stats must too:
    // a payload that repeated one channel's numbers would pass the loop above
    // only if the image were grey
    assert_ne!(stat(&stats[0], "median"), stat(&stats[2], "median"));
}

#[test]
fn every_channel_has_a_histogram_of_its_positive_samples() {
    let image = prepared(true);
    let p = parse(&build_display_payload(&image, &options(1 << 20)));

    for (c, hist) in p.hists.iter().enumerate() {
        let positive = image.channel(c).iter().filter(|&&v| v > 0.0).count() as u64;
        let total: u64 = hist.iter().map(|&n| n as u64).sum();
        assert_eq!(total, positive, "channel {c}");
        assert!(total > 0);

        // The histogram's median bin brackets the channel's own median
        let median = mtf_stats_linked(image.channel(c)).median;
        let mut acc = 0u64;
        let bin = hist
            .iter()
            .position(|&n| {
                acc += n as u64;
                acc * 2 >= total
            })
            .unwrap();
        let (lo, hi) = (bin as f64 / 4096.0, (bin + 1) as f64 / 4096.0);
        assert!(
            median >= lo - 1.0 / 4096.0 && median <= hi + 1.0 / 4096.0,
            "channel {c}: median {median} outside bin [{lo}, {hi}]"
        );
    }
    assert_ne!(p.hists[0], p.hists[2]);
}

#[test]
fn mono_has_one_channel_one_histogram_and_no_linked_stats() {
    let image = prepared(false);
    let p = parse(&build_display_payload(&image, &options(1 << 20)));

    assert_eq!(p.header["channels"], 1);
    assert_eq!(p.header["refChannel"], 0);
    assert_eq!(p.header["stats"].as_array().unwrap().len(), 1);
    assert_eq!(p.header["linkedStats"].as_array().unwrap().len(), 0);
    assert_eq!(p.hists.len(), 1);
    assert_eq!(p.planes.len(), 1);

    let own = mtf_stats_channel(image.channel(0));
    assert_same(stat(&p.header["stats"][0], "median"), own.median, "median");
}

#[test]
fn pixels_are_linear_and_planar_row_zero_first() {
    // 4x2, three distinguishable planes
    let r: Vec<f64> = (0..8).map(|i| i as f64 / 16.0).collect();
    let g: Vec<f64> = (0..8).map(|i| 0.5 + i as f64 / 32.0).collect();
    let b = vec![0.25; 8];
    let image = Image::new_rgb(4, 2, [r.clone(), g.clone(), b.clone()]);
    let p = parse(&build_display_payload(&image, &options(1 << 20)));

    for (plane, want) in p.planes.iter().zip([&r, &g, &b]) {
        let want: Vec<f32> = want.iter().map(|&v| v as f32).collect();
        assert_eq!(plane, &want);
    }
    // Row 0 first: sample 1 of red is (x=1, y=0)
    assert_eq!(p.planes[0][1], image.get(1, 0, 0) as f32);
    assert_eq!(p.planes[0][4], image.get(0, 1, 0) as f32);
}

#[test]
fn downsample_respects_max_dim_and_averages_blocks() {
    let image = prepared(true);
    let p = parse(&build_display_payload(&image, &options(64)));
    let w = p.header["width"].as_u64().unwrap() as usize;
    let h = p.header["height"].as_u64().unwrap() as usize;
    assert!(w <= 64 && h <= 64);
    assert!(w.max(h) > 32, "should use the smallest factor that fits");
    assert_eq!(p.header["fullWidth"], image.width());

    // Block-averaging preserves the mean (edge blocks aside): linear in, linear out
    let k = image.width().max(image.height()).div_ceil(64);
    assert_eq!(image.width() % k, 0, "test assumes whole blocks");
    assert_eq!(image.height() % k, 0, "test assumes whole blocks");
    for (c, plane) in p.planes.iter().enumerate() {
        let full: f64 = image.channel(c).iter().sum::<f64>() / image.pixels_per_channel() as f64;
        let small: f64 = plane.iter().map(|&v| v as f64).sum::<f64>() / (w * h) as f64;
        assert!(
            (full - small).abs() < 1e-6,
            "channel {c}: {full} vs {small}"
        );
    }

    // An exact block: top-left k x k of channel 0
    let mut sum = 0.0;
    for y in 0..k {
        for x in 0..k {
            sum += image.get(x, y, 0);
        }
    }
    assert_eq!(p.planes[0][0], (sum / (k * k) as f64) as f32);
}

#[test]
fn partial_edge_blocks_average_over_their_own_pixels() {
    // 5 wide, factor 2 -> blocks of 2, 2, 1
    let image = Image::new_mono(5, 1, vec![0.1, 0.3, 0.5, 0.7, 0.9]);
    let p = parse(&build_display_payload(&image, &options(3)));
    assert_eq!(p.header["width"], 3);
    assert_eq!(p.header["height"], 1);
    let want = [0.2f32, 0.6, 0.9];
    for (got, want) in p.planes[0].iter().zip(want) {
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    }
}

#[test]
fn f16_halves_the_pixel_block_and_round_trips() {
    let image = prepared(true);
    let f32_payload = build_display_payload(&image, &options(128));
    let f16_payload = build_display_payload(
        &image,
        &DisplayPayloadOptions {
            pixel_format: PixelFormat::F16,
            ..options(128)
        },
    );
    let a = parse(&f32_payload);
    let b = parse(&f16_payload);
    assert_eq!(b.header["pixelFormat"], "f16");
    assert_eq!(a.header["stats"], b.header["stats"]);

    let samples: usize = a.planes.iter().map(Vec::len).sum();
    // Headers differ by one byte ("f32"/"f16" are the same length): same size
    assert_eq!(f32_payload.len() - f16_payload.len(), samples * 2);

    // Half floats keep 11 significant bits at any magnitude: relative error
    // under 2^-11, which is what keeps faint linear data usable
    for (pa, pb) in a.planes.iter().zip(&b.planes) {
        for (&x, &y) in pa.iter().zip(pb) {
            let tolerance = (x.abs() * (1.0 / 2048.0)).max(1e-7);
            assert!((x - y).abs() <= tolerance, "{x} vs {y}");
        }
    }
}

#[test]
fn hist_bins_zero_omits_the_histograms() {
    let image = prepared(true);
    let p = parse(&build_display_payload(
        &image,
        &DisplayPayloadOptions {
            hist_bins: 0,
            ..options(64)
        },
    ));
    assert_eq!(p.header["histBins"], 0);
    assert!(p.hists.is_empty());
    assert_eq!(p.planes.len(), 3);
}

#[test]
fn from_fits_prepares_then_builds() {
    let field = common::rgb_field();
    let path = std::env::temp_dir().join(format!(
        "processinator-display-payload-{}.fits",
        std::process::id()
    ));
    write_fits(&field.data, &path).unwrap();

    let config = PipelineConfig::default();
    let from_file = build_display_payload_from_fits(&path, &config, &options(64));
    let expected = processinator::read_fits(&path)
        .map(|raw| build_display_payload(&prepare(raw, &config), &options(64)));
    std::fs::remove_file(&path).ok();

    assert_eq!(from_file.unwrap(), expected.unwrap());
}

#[test]
fn from_fits_reports_a_missing_file() {
    let missing = std::env::temp_dir().join("processinator-no-such-file.fits");
    assert!(build_display_payload_from_fits(
        &missing,
        &PipelineConfig::default(),
        &DisplayPayloadOptions::default()
    )
    .is_err());
}
