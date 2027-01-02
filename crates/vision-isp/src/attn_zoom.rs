//! Cross-attention autonomous zoom (`DS_VISION_ATTN_ZOOM`): model-neutral CPU half.
//!
//! The engine captures, right after prefill, the query rows of the last prompt tokens
//! (`Q`, upper full/global attention layers) and the image-patch keys already in the KV
//! cache (`K_img`). This module turns them into a 2-D patch heat map
//! ([`heatmap_from_qk`]) and picks 1–2 zoom boxes ([`select_zoom_boxes`]) that the
//! server crops 1:1 from the original f32 image — no tool schema, no zoom instruction,
//! no extra turn.
//!
//! Heat = mean over (layer, head, query row) of `softmax_j(q·k_j · scale)` restricted to
//! the image keys. Isolated attention-sink patches are removed with a 3×3 median before
//! peak picking; a diffuse map (low peak/mean) returns no box (zoom skipped).

use crate::Rect;

/// Patch-token heat map of one image (raster order, `grid_h × grid_w`).
#[derive(Debug, Clone, PartialEq)]
pub struct AttnHeatmap {
    pub grid_h: usize,
    pub grid_w: usize,
    pub scores: Vec<f32>,
}

/// One selected zoom region (normalized `[x1, y1, x2, y2]` in heat-map/tile coordinates).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoomPick {
    pub bbox_norm: [f32; 4],
    /// Smoothed peak / mean heat (confidence).
    pub peak_ratio: f32,
    /// Fraction of total heat inside the box.
    pub mass: f32,
}

/// Box-selection parameters (env-tunable by the server).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnZoomParams {
    /// Skip zoom when smoothed peak/mean is below this (diffuse attention).
    pub min_peak_ratio: f32,
    /// Cells ≥ `rel_threshold × peak` connected to the peak form the region.
    pub rel_threshold: f32,
    /// Minimum box side as a fraction of the image side.
    pub min_side_frac: f32,
    /// Skip a box covering more than this fraction of the image (no magnification gain).
    pub max_area_frac: f32,
    /// 1 or 2 boxes.
    pub max_boxes: usize,
    /// Extra context around the region in cells.
    pub pad_cells: usize,
    /// Second box only if its peak ≥ this × first peak.
    pub second_peak_frac: f32,
}

impl Default for AttnZoomParams {
    fn default() -> Self {
        Self {
            min_peak_ratio: 4.0,
            rel_threshold: 0.35,
            min_side_frac: 0.2,
            max_area_frac: 0.6,
            max_boxes: 1,
            pad_cells: 2,
            second_peak_frac: 0.7,
        }
    }
}

/// Mean softmax attention over image keys for one layer.
///
/// `q`: `[n_q][q_heads][hd]`, `k`: `[n_k][kv_heads][hd]` (GQA: head `h` uses kv head
/// `h / (q_heads / kv_heads)`). Returns `[n_k]` (sums to ~1). Multi-threaded over heads.
pub fn heatmap_from_qk(
    q: &[f32],
    n_q: usize,
    q_heads: usize,
    k: &[f32],
    n_k: usize,
    kv_heads: usize,
    hd: usize,
    scale: f32,
) -> Result<Vec<f32>, String> {
    if q_heads == 0 || kv_heads == 0 || q_heads % kv_heads != 0 || hd == 0 {
        return Err(format!("bad head shape q={q_heads} kv={kv_heads} hd={hd}"));
    }
    if q.len() != n_q * q_heads * hd || k.len() != n_k * kv_heads * hd {
        return Err(format!(
            "bad q/k length q={} k={} (n_q={n_q} n_k={n_k})",
            q.len(),
            k.len()
        ));
    }
    if n_q == 0 || n_k == 0 {
        return Ok(vec![0.0; n_k]);
    }
    let group = q_heads / kv_heads;
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, q_heads);
    let heads_per = q_heads.div_ceil(threads);
    let partials: Vec<Vec<f32>> = std::thread::scope(|sc| {
        let mut hs = Vec::new();
        for t in 0..threads {
            let (h0, h1) = (t * heads_per, ((t + 1) * heads_per).min(q_heads));
            if h0 >= h1 {
                continue;
            }
            hs.push(sc.spawn(move || {
                let mut acc = vec![0f32; n_k];
                let mut s = vec![0f32; n_k];
                for h in h0..h1 {
                    let kh = h / group;
                    for r in 0..n_q {
                        let qv = &q[(r * q_heads + h) * hd..(r * q_heads + h + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        for (j, sj) in s.iter_mut().enumerate() {
                            let kv = &k[(j * kv_heads + kh) * hd..(j * kv_heads + kh + 1) * hd];
                            let d = dot(qv, kv) * scale;
                            *sj = d;
                            mx = mx.max(d);
                        }
                        let mut z = 0f32;
                        for sj in s.iter_mut() {
                            *sj = (*sj - mx).exp();
                            z += *sj;
                        }
                        let inv = 1.0 / z.max(1e-30);
                        for (a, sj) in acc.iter_mut().zip(&s) {
                            *a += sj * inv;
                        }
                    }
                }
                acc
            }));
        }
        hs.into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });
    let mut out = vec![0f32; n_k];
    for p in partials {
        for (o, v) in out.iter_mut().zip(p) {
            *o += v;
        }
    }
    let norm = 1.0 / (n_q * q_heads) as f32;
    out.iter_mut().for_each(|v| *v *= norm);
    Ok(out)
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 8 independent accumulators → auto-vectorized.
    let mut acc = [0f32; 8];
    let chunks = a.len() / 8;
    for c in 0..chunks {
        for l in 0..8 {
            acc[l] += a[c * 8 + l] * b[c * 8 + l];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in chunks * 8..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn median3x3(h: &AttnHeatmap) -> Vec<f32> {
    let (gh, gw) = (h.grid_h, h.grid_w);
    let mut out = vec![0f32; gh * gw];
    let mut win = Vec::with_capacity(9);
    for y in 0..gh {
        for x in 0..gw {
            win.clear();
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                    if yy >= 0 && xx >= 0 && (yy as usize) < gh && (xx as usize) < gw {
                        win.push(h.scores[yy as usize * gw + xx as usize]);
                    }
                }
            }
            win.sort_by(|a, b| a.total_cmp(b));
            out[y * gw + x] = win[win.len() / 2];
        }
    }
    out
}

/// Pick up to `p.max_boxes` zoom boxes from a heat map (empty = skip zoom).
pub fn select_zoom_boxes(heat: &AttnHeatmap, p: &AttnZoomParams) -> Vec<ZoomPick> {
    let (gh, gw) = (heat.grid_h, heat.grid_w);
    if gh < 2 || gw < 2 || heat.scores.len() != gh * gw {
        return Vec::new();
    }
    let mut sm = median3x3(heat);
    let total: f32 = sm.iter().sum::<f32>().max(1e-30);
    let mean = total / (gh * gw) as f32;
    let mut picks: Vec<ZoomPick> = Vec::new();
    let mut first_peak = 0f32;
    for _ in 0..p.max_boxes.clamp(1, 2) {
        let (pi, &peak) = match sm.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) {
            Some(v) => v,
            None => break,
        };
        let ratio = peak / mean.max(1e-30);
        if ratio < p.min_peak_ratio || peak <= 0.0 {
            break;
        }
        if !picks.is_empty() && peak < p.second_peak_frac * first_peak {
            break;
        }
        // Flood fill (8-neighbourhood) of cells ≥ rel × peak around the peak.
        let thr = p.rel_threshold * peak;
        let (mut x0, mut y0, mut x1, mut y1) = (pi % gw, pi / gw, pi % gw, pi / gw);
        let mut seen = vec![false; gh * gw];
        let mut stack = vec![pi];
        let mut mass = 0f32;
        seen[pi] = true;
        while let Some(c) = stack.pop() {
            let (cx, cy) = (c % gw, c / gw);
            mass += sm[c];
            x0 = x0.min(cx);
            x1 = x1.max(cx);
            y0 = y0.min(cy);
            y1 = y1.max(cy);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (cx as i64 + dx, cy as i64 + dy);
                    if nx < 0 || ny < 0 || nx as usize >= gw || ny as usize >= gh {
                        continue;
                    }
                    let n = ny as usize * gw + nx as usize;
                    if !seen[n] && sm[n] >= thr {
                        seen[n] = true;
                        stack.push(n);
                    }
                }
            }
        }
        // Pad, enforce minimum side, clip.
        let pad = p.pad_cells as i64;
        let min_w = ((p.min_side_frac * gw as f32).ceil() as i64).max(1);
        let min_h = ((p.min_side_frac * gh as f32).ceil() as i64).max(1);
        let grow = |a: i64, b: i64, min_len: i64, n: i64| -> (i64, i64) {
            let (mut a, mut b) = (a - pad, b + 1 + pad);
            if b - a < min_len {
                let extra = min_len - (b - a);
                a -= extra / 2;
                b += extra - extra / 2;
            }
            if a < 0 {
                b -= a;
                a = 0;
            }
            if b > n {
                a -= b - n;
                b = n;
            }
            (a.max(0), b.min(n))
        };
        let (bx0, bx1) = grow(x0 as i64, x1 as i64, min_w, gw as i64);
        let (by0, by1) = grow(y0 as i64, y1 as i64, min_h, gh as i64);
        let area = ((bx1 - bx0) * (by1 - by0)) as f32 / (gw * gh) as f32;
        // Mask the region so a second peak comes from elsewhere.
        for y in by0..by1 {
            for x in bx0..bx1 {
                sm[y as usize * gw + x as usize] = 0.0;
            }
        }
        if area > p.max_area_frac {
            break;
        }
        if picks.is_empty() {
            first_peak = peak;
        }
        picks.push(ZoomPick {
            bbox_norm: [
                bx0 as f32 / gw as f32,
                by0 as f32 / gh as f32,
                bx1 as f32 / gw as f32,
                by1 as f32 / gh as f32,
            ],
            peak_ratio: ratio,
            mass: mass / total,
        });
    }
    picks
}

/// Geometry of the tile the heat map was computed on, for mapping back to the source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileGeom {
    /// Tile pixels handed to the encoder (including right/bottom padding).
    pub tile_w: usize,
    pub tile_h: usize,
    /// 1:1 zero-resample padding (content = `src` size) vs resized (content = whole tile).
    pub zero_pad: bool,
    pub src: Rect,
    pub source_w: usize,
    pub source_h: usize,
}

/// Map a normalized tile bbox to a normalized bbox on the original image.
pub fn tile_bbox_to_source_norm(b: [f32; 4], g: &TileGeom) -> [f32; 4] {
    let (cw, ch) = if g.zero_pad {
        (g.src.width as f32, g.src.height as f32)
    } else {
        (g.tile_w as f32, g.tile_h as f32)
    };
    let map_x = |v: f32| {
        let px = (v * g.tile_w as f32).clamp(0.0, cw);
        (g.src.x as f32 + px * g.src.width as f32 / cw) / g.source_w.max(1) as f32
    };
    let map_y = |v: f32| {
        let py = (v * g.tile_h as f32).clamp(0.0, ch);
        (g.src.y as f32 + py * g.src.height as f32 / ch) / g.source_h.max(1) as f32
    };
    [
        map_x(b[0]).clamp(0.0, 1.0),
        map_y(b[1]).clamp(0.0, 1.0),
        map_x(b[2]).clamp(0.0, 1.0),
        map_y(b[3]).clamp(0.0, 1.0),
    ]
}

/// Grayscale heat-map PNG (nearest ×`cell_px`, max-normalized) for evidence dumps.
pub fn save_heatmap_png(
    heat: &AttnHeatmap,
    cell_px: usize,
    path: &std::path::Path,
) -> Result<(), String> {
    let cell = cell_px.clamp(1, 64);
    let (w, h) = (heat.grid_w * cell, heat.grid_h * cell);
    let mx = heat.scores.iter().cloned().fold(0f32, f32::max).max(1e-30);
    let mut buf = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let v = heat.scores[(y / cell) * heat.grid_w + x / cell] / mx;
            let g = (v.sqrt() * 255.0).round().clamp(0.0, 255.0) as u8;
            let i = (y * w + x) * 3;
            buf[i] = g;
            buf[i + 1] = g;
            buf[i + 2] = g;
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    image::save_buffer(path, &buf, w as u32, h as u32, image::ColorType::Rgb8)
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heatmap_softmax_matches_reference_and_gqa() {
        // 2 q heads sharing 1 kv head, hd 4, 3 keys; key 1 aligned with the queries.
        let q = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let k = vec![0.0, 0.0, 1.0, 0.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let h = heatmap_from_qk(&q, 1, 2, &k, 3, 1, 4, 1.0).unwrap();
        let p = |s: [f32; 3]| {
            let m = s.iter().cloned().fold(f32::MIN, f32::max);
            let e: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
            let z: f32 = e.iter().sum();
            e.into_iter().map(|v| v / z).collect::<Vec<_>>()
        };
        let a = p([0.0, 4.0, 0.0]);
        for j in 0..3 {
            assert!((h[j] - a[j]).abs() < 1e-6, "{h:?} vs {a:?}");
        }
        assert!((h.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(heatmap_from_qk(&q, 1, 3, &k, 3, 2, 4, 1.0).is_err());
    }

    fn blob(gw: usize, gh: usize, cx: usize, cy: usize, r: usize) -> AttnHeatmap {
        let mut s = vec![0.01f32; gw * gh];
        for y in 0..gh {
            for x in 0..gw {
                if x.abs_diff(cx) <= r && y.abs_diff(cy) <= r {
                    s[y * gw + x] = 1.0;
                }
            }
        }
        AttnHeatmap {
            grid_h: gh,
            grid_w: gw,
            scores: s,
        }
    }

    #[test]
    fn select_box_around_peak_ignores_sink_and_diffuse_maps() {
        let mut h = blob(40, 30, 30, 20, 2);
        // Isolated single-cell sink (e.g. first image token) must not win after the median.
        h.scores[0] = 50.0;
        let p = AttnZoomParams::default();
        let picks = select_zoom_boxes(&h, &p);
        assert_eq!(picks.len(), 1);
        let b = picks[0].bbox_norm;
        assert!(b[0] <= 28.0 / 40.0 && b[2] >= 33.0 / 40.0, "{b:?}");
        assert!(b[1] <= 18.0 / 30.0 && b[3] >= 23.0 / 30.0, "{b:?}");
        assert!(b[2] - b[0] >= 0.2 - 1e-6 && b[3] - b[1] >= 0.2 - 1e-6);
        // Uniform heat → no zoom.
        let flat = AttnHeatmap {
            grid_h: 30,
            grid_w: 40,
            scores: vec![1.0; 1200],
        };
        assert!(select_zoom_boxes(&flat, &p).is_empty());
        // Two separated blobs → second box only when allowed.
        let mut two = blob(40, 30, 8, 8, 2);
        for y in 18..23 {
            for x in 28..33 {
                two.scores[y * 40 + x] = 0.9;
            }
        }
        assert_eq!(select_zoom_boxes(&two, &p).len(), 1);
        let p2 = AttnZoomParams { max_boxes: 2, ..p };
        assert_eq!(select_zoom_boxes(&two, &p2).len(), 2);
    }

    #[test]
    fn tile_mapping_zero_pad_and_resized() {
        // 1:1 padded tile: 1000x700 content in a 1024x704 tile at source (0,0) of 1000x700.
        let g = TileGeom {
            tile_w: 1024,
            tile_h: 704,
            zero_pad: true,
            src: Rect {
                x: 0,
                y: 0,
                width: 1000,
                height: 700,
            },
            source_w: 1000,
            source_h: 700,
        };
        let b = tile_bbox_to_source_norm([0.5, 0.5, 1.0, 1.0], &g);
        assert!(
            (b[0] - 0.512).abs() < 1e-3 && (b[2] - 1.0).abs() < 1e-6 && (b[3] - 1.0).abs() < 1e-6
        );
        // Resized global of a 4000x2000 source into 1344x672.
        let r = TileGeom {
            tile_w: 1344,
            tile_h: 672,
            zero_pad: false,
            src: Rect {
                x: 0,
                y: 0,
                width: 4000,
                height: 2000,
            },
            source_w: 4000,
            source_h: 2000,
        };
        assert_eq!(
            tile_bbox_to_source_norm([0.25, 0.5, 0.75, 1.0], &r),
            [0.25, 0.5, 0.75, 1.0]
        );
    }
}
