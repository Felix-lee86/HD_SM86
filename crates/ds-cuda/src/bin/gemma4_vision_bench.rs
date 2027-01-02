//! Gemma-4 ViT 골든 검증·속도 벤치마크.
//!
//! 사용:
//!   gemma4_vision_bench <model_dir> <golden_case_dir> [--iters N] [--mode both|fp16|scalar]
//!
//! `<golden_case_dir>`는 `pixel_values.npy`, `pixel_position_ids.npy`, `vision_tower.npy`,
//! `embed_vision.npy`(선택 `resized_rgb.npy`)를 포함한다. 각 모드에서 cosine / max_abs /
//! rel_l2와 인코딩 시간(ms), GPU 메모리 증감(Zero-VRAM 확인)을 출력한다.

use std::path::Path;
use std::time::Instant;

use ds_cuda::cublas_bf16::CublasBf16;
use ds_cuda::driver::CudaDriver;
use ds_cuda::gemma4_vision::{gemma4_vision_attn_mode, Gemma4VisionEncoder};

fn read_npy_header(data: &[u8]) -> Result<(String, Vec<usize>, usize), String> {
    if data.len() < 10 || &data[0..6] != b"\x93NUMPY" {
        return Err("npy 매직 불일치".into());
    }
    let major = data[6];
    let (hlen, start) = if major == 1 {
        (
            u16::from_le_bytes([data[8], data[9]]) as usize,
            10usize,
        )
    } else if major == 2 || major == 3 {
        if data.len() < 12 {
            return Err("npy v2 헤더 절단".into());
        }
        (
            u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize,
            12usize,
        )
    } else {
        return Err(format!("지원하지 않는 npy 버전 {major}"));
    };
    let hdr = std::str::from_utf8(&data[start..start + hlen])
        .map_err(|e| format!("npy 헤더 UTF-8: {e}"))?;
    let descr = hdr
        .split("'descr':")
        .nth(1)
        .and_then(|s| s.trim().split(',').next())
        .map(|s| s.trim().trim_matches('\'').trim_matches('"').to_string())
        .ok_or("npy descr 없음")?;
    let shape_str = hdr
        .split("'shape':")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .ok_or("npy shape 없음")?;
    let shape_str = shape_str.trim().trim_start_matches('(');
    let mut shape = Vec::new();
    for part in shape_str.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        shape.push(p.parse::<usize>().map_err(|e| format!("npy shape: {e}"))?);
    }
    if hdr.contains("'fortran_order': True") {
        return Err("fortran_order=True npy는 지원하지 않습니다".into());
    }
    Ok((descr, shape, start + hlen))
}

fn load_npy_f32(path: &Path) -> Result<(Vec<f32>, Vec<usize>), String> {
    let data = std::fs::read(path).map_err(|e| format!("{} 읽기: {e}", path.display()))?;
    let (descr, shape, off) = read_npy_header(&data)?;
    if descr != "<f4" {
        return Err(format!("{}: float32(<f4) 아님: {descr}", path.display()));
    }
    let n: usize = shape.iter().product();
    let bytes = &data[off..];
    if bytes.len() != n * 4 {
        return Err(format!("{}: 바이트 수 불일치", path.display()));
    }
    let mut out = vec![0.0f32; n];
    for (i, v) in out.iter_mut().enumerate() {
        *v = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    }
    Ok((out, shape))
}

fn load_npy_i32(path: &Path) -> Result<(Vec<i32>, Vec<usize>), String> {
    let data = std::fs::read(path).map_err(|e| format!("{} 읽기: {e}", path.display()))?;
    let (descr, shape, off) = read_npy_header(&data)?;
    if descr != "<i4" {
        return Err(format!("{}: int32(<i4) 아님: {descr}", path.display()));
    }
    let n: usize = shape.iter().product();
    let bytes = &data[off..];
    if bytes.len() != n * 4 {
        return Err(format!("{}: 바이트 수 불일치", path.display()));
    }
    let mut out = vec![0i32; n];
    for (i, v) in out.iter_mut().enumerate() {
        *v = i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    }
    Ok((out, shape))
}

fn load_npy_u8(path: &Path) -> Result<(Vec<u8>, Vec<usize>), String> {
    let data = std::fs::read(path).map_err(|e| format!("{} 읽기: {e}", path.display()))?;
    let (descr, shape, off) = read_npy_header(&data)?;
    if descr != "|u1" && descr != "<u1" {
        return Err(format!("{}: uint8 아님: {descr}", path.display()));
    }
    let n: usize = shape.iter().product();
    let bytes = &data[off..];
    if bytes.len() != n {
        return Err(format!("{}: 바이트 수 불일치", path.display()));
    }
    Ok((bytes.to_vec(), shape))
}

fn compare(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    if got.len() != want.len() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let (mut dot, mut ng, mut nw) = (0.0f64, 0.0f64, 0.0f64);
    let mut max_abs = 0.0f64;
    let mut diff2 = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let (g, w) = (g as f64, w as f64);
        dot += g * w;
        ng += g * g;
        nw += w * w;
        let d = (g - w).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff2 += d * d;
    }
    let cos = if ng > 0.0 && nw > 0.0 {
        dot / (ng.sqrt() * nw.sqrt())
    } else if ng == nw {
        1.0
    } else {
        0.0
    };
    let rel_l2 = if nw > 0.0 { (diff2 / nw).sqrt() } else { 0.0 };
    (cos, max_abs, rel_l2)
}

fn run_mode(
    enc: &Gemma4VisionEncoder,
    driver: &CudaDriver,
    cublas: &CublasBf16,
    patches: &[f32],
    pos_xy: &[(i32, i32)],
    vt_ref: &[f32],
    ev_ref: &[f32],
    rgb: Option<(usize, usize, &[f32])>,
    iters: usize,
) -> Result<(), String> {
    let mode = gemma4_vision_attn_mode();
    let mem_before = driver.mem_get_info().map_err(|e| format!("mem_get_info: {e}"))?;
    // 워밍업 1회
    let warm = enc.encode_patches_f32(driver, cublas, patches, pos_xy)?;
    let (vt_cos, vt_max, vt_rel) = compare(&warm.vision_tower_out, vt_ref);
    let (ev_cos, ev_max, ev_rel) = compare(&warm.embed_vision_out, ev_ref);
    let mut best = f64::INFINITY;
    let mut sum = 0.0f64;
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let out = enc.encode_patches_f32(driver, cublas, patches, pos_xy)?;
        times.push(out.vit_ms);
        best = best.min(out.vit_ms);
        sum += out.vit_ms;
    }
    let mem_after = driver.mem_get_info().map_err(|e| format!("mem_get_info: {e}"))?;
    let avg = sum / iters.max(1) as f64;
    println!(
        "[{}] n_soft={} vt_cos={:.6} vt_max_abs={:.6} vt_rel_l2={:.6} ev_cos={:.6} ev_max_abs={:.6} ev_rel_l2={:.6} vit_ms(avg/min)=({:.1}/{:.1}) last_vit_ms={:.1} vram_used_delta_bytes={}",
        mode.as_str(),
        warm.n_soft,
        vt_cos,
        vt_max,
        vt_rel,
        ev_cos,
        ev_max,
        ev_rel,
        avg,
        best,
        warm.vit_ms,
        mem_after.0 as i64 - mem_before.0 as i64
    );
    if let Some((w, h, rgb_f32)) = rgb {
        let out = enc.encode_rgb_f32(driver, cublas, w, h, rgb_f32)?;
        let (c, m, r) = compare(&out.vision_tower_out, vt_ref);
        let (ce, me, _) = compare(&out.embed_vision_out, ev_ref);
        println!(
            "[{}] rgb({}x{}) vt_cos={:.6} vt_max_abs={:.6} vt_rel_l2={:.6} ev_cos={:.6} ev_max_abs={:.6} vit_ms={:.1}",
            mode.as_str(),
            w,
            h,
            c,
            m,
            r,
            ce,
            me,
            out.vit_ms
        );
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("사용: gemma4_vision_bench <model_dir> <golden_case_dir> [--iters N] [--mode both|fp16|scalar]");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let golden = Path::new(&args[2]);
    let mut iters = 3usize;
    let mut mode_arg = String::from("both");
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" => {
                i += 1;
                iters = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(3);
            }
            "--mode" => {
                i += 1;
                mode_arg = args.get(i).cloned().unwrap_or_else(|| "both".into());
            }
            other => {
                eprintln!("알 수 없는 인자: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let run = || -> Result<(), String> {
        let enc = Gemma4VisionEncoder::load(model_dir)?
            .ok_or_else(|| format!("{}에 vision.safetensors 없음", model_dir.display()))?;
        println!(
            "loaded {} (text_hidden={}, layers={}, host_bytes={})",
            model_dir.display(),
            enc.text_hidden(),
            enc.depth(),
            std::fs::metadata(model_dir.join("vision.safetensors"))
                .map(|m| m.len())
                .unwrap_or(0)
        );
        let (patches, pshape) = load_npy_f32(&golden.join("pixel_values.npy"))?;
        let (pos, _) = load_npy_i32(&golden.join("pixel_position_ids.npy"))?;
        let (vt_ref, _) = load_npy_f32(&golden.join("vision_tower.npy"))?;
        let (ev_ref, _) = load_npy_f32(&golden.join("embed_vision.npy"))?;
        if pshape.len() != 2 || pshape[1] != 768 || pos.len() != pshape[0] * 2 {
            return Err(format!("골든 입력 형상 오류: pixel_values={pshape:?} pos={}", pos.len()));
        }
        let pos_xy: Vec<(i32, i32)> = pos.chunks_exact(2).map(|c| (c[0], c[1])).collect();
        let rgb_data = load_npy_u8(&golden.join("resized_rgb.npy")).ok();
        let rgb_f32: Option<(usize, usize, Vec<f32>)> = rgb_data.map(|(u, sh)| {
            let (h, w) = (sh[0], sh[1]);
            (w, h, u.into_iter().map(|v| v as f32).collect())
        });

        let driver = CudaDriver::load().map_err(|e| format!("CUDA 드라이버 로드: {e}"))?;
        driver.init().map_err(|e| format!("cuInit: {e}"))?;
        let dev = driver.device(0).map_err(|e| format!("device(0): {e}"))?;
        let ctx_handle = driver
            .primary_ctx_retain(dev)
            .map_err(|e| format!("primary ctx retain: {e}"))?;
        driver
            .ctx_set_current(ctx_handle)
            .map_err(|e| format!("ctx set current: {e}"))?;
        let cublas = CublasBf16::load().map_err(|e| format!("cuBLAS 로드: {e}"))?;

        let modes: Vec<&str> = match mode_arg.as_str() {
            "both" => vec!["fp16", "scalar"],
            "fp16" => vec!["fp16"],
            "scalar" => vec!["scalar"],
            other => return Err(format!("알 수 없는 --mode: {other}")),
        };
        for m in modes {
            std::env::set_var("DS_VISION_ATTN_MODE", m);
            let rgb_opt = rgb_f32
                .as_ref()
                .map(|(w, h, v)| (*w, *h, v.as_slice()));
            run_mode(
                &enc,
                &driver,
                &cublas,
                &patches,
                &pos_xy,
                &vt_ref,
                &ev_ref,
                rgb_opt,
                iters,
            )?;
        }
        let t_mark = Instant::now();
        let _ = t_mark;
        let _ = driver.ctx_set_current(std::ptr::null_mut());
        let _ = driver.primary_ctx_release(dev);
        Ok(())
    };
    if let Err(e) = run() {
        eprintln!("오류: {e}");
        std::process::exit(1);
    }
}
