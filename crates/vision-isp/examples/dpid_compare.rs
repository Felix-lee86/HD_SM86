//! BicubicAa vs DPID downscale comparison (CPU only, shared with HD_SM86).
//!
//! ```text
//! dpid_compare <image> <out_dir> <label> <profile> <budget_tokens> <x1,y1,x2,y2> [scale]
//! ```
//! - Without `scale`, the target size is the pipeline's global view for `profile` at
//!   `budget_tokens` (hybrid router, remosaic global fraction included).
//! - With `scale` (e.g. `0.5`), the source is resized by that factor (illustrates
//!   small sources that the pipeline would not downscale, such as ChartQA).
//!
//! Writes `<label>_bicubic.png`, `<label>_dpid.png`, and `<label>_crop4x.png`
//! (panels: original region | BicubicAa ×4 | DPID ×4, nearest-neighbour display) and
//! prints one JSON line with the route and per-filter ink/edge metrics for the crop.

use std::path::Path;
use std::time::Instant;
use vision_isp::{
    decode_f32, dpid_downsample_f32, preprocess_image, resample_f32, save_png, PreprocessOptions,
    Rect, ResampleFilter, RgbF32, VisionProfile,
};

fn luma(p: [f32; 3]) -> f32 {
    0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
}

fn crop(img: &RgbF32, r: Rect) -> RgbF32 {
    let mut data = Vec::with_capacity(r.width * r.height * 3);
    for y in r.y..r.y + r.height {
        let b = (y * img.width + r.x) * 3;
        data.extend_from_slice(&img.data[b..b + r.width * 3]);
    }
    RgbF32::new(r.width, r.height, data).expect("crop")
}

fn nearest(img: &RgbF32, w: usize, h: usize) -> RgbF32 {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let sy = (y * img.height / h).min(img.height - 1);
        for x in 0..w {
            let sx = (x * img.width / w).min(img.width - 1);
            data.extend_from_slice(&img.pixel(sx, sy));
        }
    }
    RgbF32::new(w, h, data).expect("nearest")
}

fn hconcat(panels: &[RgbF32], gap: usize) -> RgbF32 {
    let h = panels.iter().map(|p| p.height).max().unwrap_or(1);
    let w = panels.iter().map(|p| p.width).sum::<usize>() + gap * panels.len().saturating_sub(1);
    let mut out = RgbF32::new(w, h, vec![128.0; w * h * 3]).expect("panel");
    let mut x0 = 0;
    for p in panels {
        for y in 0..p.height {
            let s = y * p.width * 3;
            let d = (y * w + x0) * 3;
            out.data[d..d + p.width * 3].copy_from_slice(&p.data[s..s + p.width * 3]);
        }
        x0 += p.width + gap;
    }
    out
}

/// (p2 luma = ink darkness, p98 - p2 spread, mean Sobel magnitude per pixel).
fn metrics(img: &RgbF32) -> (f32, f32, f32) {
    let mut l: Vec<f32> = (0..img.height)
        .flat_map(|y| (0..img.width).map(move |x| (x, y)))
        .map(|(x, y)| luma(img.pixel(x, y)))
        .collect();
    let (w, h) = (img.width, img.height);
    let at = |x: usize, y: usize, l: &[f32]| l[y.min(h - 1) * w + x.min(w - 1)];
    let mut sob = 0.0f64;
    for y in 0..h {
        for x in 0..w {
            let (xm, ym) = (x.saturating_sub(1), y.saturating_sub(1));
            let gx = at(x + 1, ym, &l) + 2.0 * at(x + 1, y, &l) + at(x + 1, y + 1, &l)
                - at(xm, ym, &l)
                - 2.0 * at(xm, y, &l)
                - at(xm, y + 1, &l);
            let gy = at(xm, y + 1, &l) + 2.0 * at(x, y + 1, &l) + at(x + 1, y + 1, &l)
                - at(xm, ym, &l)
                - 2.0 * at(x, ym, &l)
                - at(x + 1, ym, &l);
            sob += ((gx * gx + gy * gy).sqrt() / 1020.0) as f64;
        }
    }
    l.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |f: f32| l[((l.len() as f32 - 1.0) * f).round() as usize];
    let (p2, p98) = (pct(0.02), pct(0.98));
    (p2, p98 - p2, (sob / (w * h) as f64) as f32)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!("usage: dpid_compare <image> <out_dir> <label> <profile> <budget_tokens> <x1,y1,x2,y2> [scale]");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&a[1]).expect("read image");
    let src = decode_f32(&bytes).expect("decode");
    let out_dir = Path::new(&a[2]);
    let label = &a[3];
    let profile = VisionProfile::by_id(&a[4]).expect("profile id");
    let budget: usize = a[5].parse().expect("budget");
    let bb: Vec<f32> = a[6].split(',').map(|v| v.trim().parse().expect("bbox")).collect();
    assert_eq!(bb.len(), 4, "bbox needs 4 numbers");

    let prep = preprocess_image(&src, &profile, budget, PreprocessOptions::default()).expect("preprocess");
    let (tw, th) = match a.get(7) {
        Some(s) => {
            let k: f32 = s.parse().expect("scale");
            (((src.width as f32) * k).round() as usize, ((src.height as f32) * k).round() as usize)
        }
        None => (prep.tiles[0].image.width, prep.tiles[0].image.height),
    };
    assert!(tw <= src.width && th <= src.height, "target {tw}x{th} is not a downscale");

    let t0 = Instant::now();
    let bic = resample_f32(&src, tw, th, ResampleFilter::BicubicAa);
    let t_bic = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let dpid = dpid_downsample_f32(&src, tw, th);
    let t_dpid = t1.elapsed().as_secs_f64() * 1e3;
    std::fs::create_dir_all(out_dir).expect("out dir");
    save_png(&bic, &out_dir.join(format!("{label}_bicubic.png"))).expect("save");
    save_png(&dpid, &out_dir.join(format!("{label}_dpid.png"))).expect("save");

    // Crop region in target coordinates and the matching original region.
    let rect_in = |w: usize, h: usize| {
        let x1 = ((bb[0] * w as f32) as usize).min(w - 1);
        let y1 = ((bb[1] * h as f32) as usize).min(h - 1);
        let x2 = ((bb[2] * w as f32).ceil() as usize).clamp(x1 + 1, w);
        let y2 = ((bb[3] * h as f32).ceil() as usize).clamp(y1 + 1, h);
        Rect { x: x1, y: y1, width: x2 - x1, height: y2 - y1 }
    };
    let rt = rect_in(tw, th);
    let ro = rect_in(src.width, src.height);
    let (cb, cd, co) = (crop(&bic, rt), crop(&dpid, rt), crop(&src, ro));
    let (dw, dh) = (rt.width * 4, rt.height * 4);
    let panel = hconcat(&[nearest(&co, dw, dh), nearest(&cb, dw, dh), nearest(&cd, dw, dh)], 8);
    save_png(&panel, &out_dir.join(format!("{label}_crop4x.png"))).expect("save");

    let (mo, mb, md) = (metrics(&co), metrics(&cb), metrics(&cd));
    println!(
        "{{\"label\":\"{label}\",\"profile\":\"{}\",\"budget\":{budget},\"src\":[{},{}],\"target\":[{tw},{th}],\
\"route\":\"{:?}\",\"pipeline_views\":{},\"crop_target\":[{},{},{},{}],\
\"orig\":{{\"ink_p2\":{:.1},\"spread\":{:.1},\"sobel\":{:.4}}},\
\"bicubic\":{{\"ink_p2\":{:.1},\"spread\":{:.1},\"sobel\":{:.4},\"ms\":{t_bic:.0}}},\
\"dpid\":{{\"ink_p2\":{:.1},\"spread\":{:.1},\"sobel\":{:.4},\"ms\":{t_dpid:.0}}}}}",
        profile.id,
        src.width,
        src.height,
        prep.route,
        prep.tiles.len(),
        rt.x,
        rt.y,
        rt.width,
        rt.height,
        mo.0,
        mo.1,
        mo.2,
        mb.0,
        mb.1,
        mb.2,
        md.0,
        md.1,
        md.2
    );
}
