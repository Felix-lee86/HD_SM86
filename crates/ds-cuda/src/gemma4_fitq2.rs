//! FITQ2를 공용 인덱스에서 Gemma 4의 층별 실행 서술자로 연결한다.
use super::*;
use crate::fitq2_weights::{plan_gpu_slabs, Fitq2ArenaIndex, Fitq2GpuArena, Fitq2ProjBinding};
use ds_core::fitq2_pack::{Fitq2Storage, Fitq2TensorMeta, FqCode, FQ2_CODE_PLAIN8};

fn resident(name: &str, t: &Fitq2TensorMeta) -> bool {
    name == LM_HEAD_NAME
        || name.starts_with(LAYER_PREFIX)
        || name == "model.language_model.norm.weight"
        || matches!(t.storage, Fitq2Storage::Signs { .. })
}

impl FitqMatDesc {
    pub(crate) fn binding(&self) -> Option<Fitq2ProjBinding> {
        let Gemma4LinearKind::Fitq2(code_id) = self.kind else {
            return None;
        };
        Some(Fitq2ProjBinding {
            streams: self.data,
            s_row: self.s_row,
            out_signs: self.out_signs,
            sign_in: self.sign_in,
            n: self.n as u32,
            k: self.k as u32,
            code_id,
            unit: self.unit,
            centre_s8: FqCode::from_code_id(code_id).map_or(0., |c| c.centre_s8()),
            rot_in: self.rot_in as u32,
            rot_out: self.rot_out as u32,
            a8_block_size: 128.min(1 << self.k.trailing_zeros()),
        })
    }
}

fn packed(name: &str, p: Fitq2ProjBinding) -> Result<FitqMatDesc, String> {
    if p.k == 0 || p.n == 0 || p.k % 64 != 0 || p.n % 64 != 0
        || !matches!(p.rot_in, 1 | 64 | 128)
        || !matches!(p.rot_out, 1 | 64 | 128)
        || p.k % p.rot_in != 0 || p.n % p.rot_out != 0
        || p.code_id > FQ2_CODE_PLAIN8
        || !p.unit.is_finite()
    {
        return Err(format!("{name}: 지원하지 않는 FITQ2 형상 또는 회전"));
    }
    let d = FitqMatDesc {
        name: name.into(),
        kind: Gemma4LinearKind::Fitq2(p.code_id),
        n: p.n as usize,
        k: p.k as usize,
        data: p.streams,
        s_row: p.s_row,
        out_signs: p.out_signs,
        sign_in: p.sign_in,
        unit: p.unit,
        rot_in: p.rot_in as usize,
        rot_out: p.rot_out as usize,
    };
    d.verify_pointers()?;
    Ok(d)
}

fn exact_linear(t: Gemma4ExactDesc) -> Result<FitqMatDesc, String> {
    let [n, k] = t.shape[..] else {
        return Err(format!("{}: BF16 행렬 형상 오류", t.name));
    };
    if t.dtype != Gemma4ExactDtype::Bf16 || k % 8 != 0 {
        return Err(format!("{}: BF16 선형 계약 오류", t.name));
    }
    Ok(FitqMatDesc {
        name: t.name,
        kind: Gemma4LinearKind::ExactBf16,
        n,
        k,
        data: t.ptr,
        s_row: 0,
        out_signs: 0,
        sign_in: 0,
        unit: 1.,
        rot_in: 1,
        rot_out: 1,
    })
}

pub(super) fn plan(pack: &Fitq2Pack, cfg: &Gemma4GpuConfig) -> Result<Gemma4WeightPlan, String> {
    let plans = plan_gpu_slabs(pack, resident)?;
    // 공용 아레나의 그룹 순서대로 논리 주소를 부여하고 업로드 후 실제 슬랩 주소로 치환한다.
    let mut cursor = GEMMA4_VIRTUAL_BASE;
    let mut slabs = Vec::new();
    let mut bases = Vec::new();
    for p in &plans {
        bases.push(cursor);
        slabs.push(Gemma4SlabPlan {
            file_start: cursor - GEMMA4_VIRTUAL_BASE,
            file_end: cursor - GEMMA4_VIRTUAL_BASE + p.total_bytes,
            device_offset: cursor,
            alloc_bytes: p.total_bytes,
        });
        cursor += p.total_bytes;
    }
    let index = Fitq2ArenaIndex::build(pack, &plans, &bases)?;
    let meta = |name: &str| {
        pack.tensor(name)
            .ok_or_else(|| format!("FITQ2 텐서 누락: {name}"))
    };
    let size = |name: &str, part: &str, bytes: usize| {
        let b = pack.part_bytes(name, part).map_err(|e| e.to_string())?;
        expect_len(name, part, b.len() as u64, bytes)
    };
    let exact = |name: &str, shape: &[usize]| {
        let t = meta(name)?;
        if !matches!(&t.storage,Fitq2Storage::Exact{dtype} if dtype=="BF16")
            || !t.shape.iter().copied().eq(shape.iter().map(|&x| x as u64))
        {
            return Err(format!("{name}: BF16 {shape:?} 필요"));
        }
        size(name, "data", 2 * shape.iter().product::<usize>())?;
        Ok(Gemma4ExactDesc {
            name: name.into(),
            dtype: Gemma4ExactDtype::Bf16,
            shape: shape.to_vec(),
            ptr: index.exact_ptr(name)?,
        })
    };
    let mut signs = BTreeMap::new();
    for (name, t) in &pack.manifest().tensors {
        if let Fitq2Storage::Signs { n, .. } = t.storage {
            size(name, "bits", n.div_ceil(32) as usize * 4)?;
            signs.insert(
                name.clone(),
                Gemma4SignsDesc {
                    name: name.clone(),
                    n: n as usize,
                    bits: index
                        .tensor_part_ptr(name, "bits")
                        .ok_or_else(|| format!("{name}: 입력 부호 누락"))?,
                },
            );
        }
    }
    let linear = |name: &str, n: usize, k: usize| {
        let t = meta(name)?;
        if matches!(t.storage, Fitq2Storage::Exact { .. }) {
            return exact_linear(exact(name, &[n, k])?);
        }
        let p = index.proj_binding(name)?;
        check_shape(name, &[p.n as usize, p.k as usize], &[n, k])?;
        size(name, "s_row", 4 * n)?;
        if let Some(c) = FqCode::from_code_id(p.code_id) {
            size(name, "streams", n / 16 * (k / 16) * c.words_per_tile() * 4)?;
        } else {
            size(name, "u8", n * k)?;
        }
        if p.rot_out > 1 {
            size(name, "out_signs", n.div_ceil(32) * 4)?;
        }
        if p.rot_in > 1 && !signs.values().any(|s| s.bits == p.sign_in && s.n == k) {
            return Err(format!("{name}: 입력 부호 길이 오류"));
        }
        packed(name, p)
    };
    let (h, i, v) = (cfg.hidden_size, cfg.dense_inter, cfg.vocab_size);
    let emb = meta(EMBED_NAME)?;
    if emb.storage != Fitq2Storage::Int8Row || emb.shape != [v as u64, h as u64] {
        return Err("FITQ2 임베딩 int8row 형상 오류".into());
    }
    size(EMBED_NAME, "scale", 2 * v)?;
    size(EMBED_NAME, "u8", v * h)?;
    let off = |part| {
        pack.part_span(EMBED_NAME, part)
            .map(|(_, s, _)| s as u64)
            .map_err(|e| e.to_string())
    };
    let embed_tokens = Gemma4EmbedTable {
        name: EMBED_NAME.into(),
        rows: v,
        cols: h,
        scale_abs: off("scale")?,
        u8_abs: off("u8")?,
    };
    let lm_head = linear(LM_HEAD_NAME, v, h)?;
    if lm_head.kind != Gemma4LinearKind::Fitq2(FQ2_CODE_PLAIN8) {
        return Err("FITQ2 plain8 헤드 필요".into());
    }
    let mut layers = Vec::new();
    for (index, &global) in cfg.layer_is_global.iter().enumerate() {
        let (d, heads) = if global {
            (cfg.head_dim_global, cfg.n_kv_global)
        } else {
            (cfg.head_dim_swa, cfg.n_kv_swa)
        };
        let (q, kv) = (d * cfg.n_heads, d * heads);
        let name = |s: &str| format!("{LAYER_PREFIX}{index}.{s}");
        let norm = |s: &str, w| exact(&name(s), &[w]);
        let proj = |s: &str, n, k| linear(&name(s), n, k);
        layers.push(Gemma4LayerGpu {
            index,
            input_layernorm: norm("input_layernorm.weight", h)?,
            post_attention_layernorm: norm("post_attention_layernorm.weight", h)?,
            pre_feedforward_layernorm: norm("pre_feedforward_layernorm.weight", h)?,
            post_feedforward_layernorm: norm("post_feedforward_layernorm.weight", h)?,
            layer_scalar: norm("layer_scalar", 1)?,
            attention: Gemma4AttentionGpu {
                q_proj: proj("self_attn.q_proj.weight", q, h)?,
                k_proj: proj("self_attn.k_proj.weight", kv, h)?,
                v_proj: if global && cfg.attention_k_eq_v {
                    None
                } else {
                    Some(proj("self_attn.v_proj.weight", kv, h)?)
                },
                o_proj: proj("self_attn.o_proj.weight", h, q)?,
                q_norm: norm("self_attn.q_norm.weight", d)?,
                k_norm: norm("self_attn.k_norm.weight", d)?,
            },
            mlp: Gemma4MlpGpu {
                gate_proj: proj("mlp.gate_proj.weight", i, h)?,
                up_proj: proj("mlp.up_proj.weight", i, h)?,
                down_proj: proj("mlp.down_proj.weight", h, i)?,
            },
            moe: if cfg.is_moe {
                let (e, j) = (cfg.num_experts, cfg.moe_inter);
                let mut experts_gate_up = Vec::with_capacity(e);
                let mut experts_down = Vec::with_capacity(e);
                for id in 0..e {
                    experts_gate_up.push(proj(&format!("experts.{id}.gate_up"), 2 * j, h)?);
                    experts_down.push(proj(&format!("experts.{id}.down"), h, j)?);
                }
                Some(Gemma4MoeGpu {
                    pre_feedforward_layernorm_2: norm("pre_feedforward_layernorm_2.weight", h)?,
                    post_feedforward_layernorm_1: norm("post_feedforward_layernorm_1.weight", h)?,
                    post_feedforward_layernorm_2: norm("post_feedforward_layernorm_2.weight", h)?,
                    router: Gemma4RouterGpu {
                        proj: exact_linear(exact(&name("router.proj.weight"), &[e, h])?)?,
                        scale: norm("router.scale", h)?,
                        per_expert_scale: norm("router.per_expert_scale", e)?,
                    },
                    experts_gate_up,
                    experts_down,
                })
            } else {
                None
            },
        });
    }
    let result = Gemma4WeightPlan {
        slabs,
        total_slab_bytes: index.total_vram_bytes(),
        resident_part_bytes: plans.iter().flat_map(|s| &s.parts).map(|p| p.nbytes).sum(),
        embed_tokens,
        lm_head,
        layers,
        final_norm: exact("model.language_model.norm.weight", &[h])?,
        signs,
    };
    result.verify()?;
    Ok(result)
}

pub(super) fn load<'d>(
    driver: &'d CudaDriver,
    path: &Path,
    cfg: &Gemma4GpuConfig,
) -> Result<Gemma4GpuWeights<'d>, String> {
    let t = Instant::now();
    let pack = Arc::new(Fitq2Pack::open(path).map_err(|e| e.to_string())?);
    let mut plan = plan(&pack, cfg)?;
    // 콜드 H2D에서 MADV_RANDOM 4 KiB 폴트를 피한다. 선읽기 뒤 임베딩은 다시 Random이다.
    pack.populate_read();
    let arena = Fitq2GpuArena::load_on_current_ctx(driver, &pack, resident)?;
    let bases: Vec<_> = arena.slab_summaries().iter().map(|s| s.base_ptr).collect();
    plan.remap_to_slab_bases(&bases)?;
    plan.verify()?;
    let shard = pack
        .part_span(EMBED_NAME, "u8")
        .map_err(|e| e.to_string())?
        .0;
    Gemma4GpuWeights::finish(
        path.to_owned(),
        plan,
        vec![],
        Some(arena),
        Some((pack, shard)),
        t,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemma4_gpu_exec::{plan_linear_dispatch, LinearDispatchKernel};

    #[test]
    fn signs_and_all_codes_round_trip() {
        for code_id in 0..=FQ2_CODE_PLAIN8 {
            let code = FqCode::from_code_id(code_id);
            let p = Fitq2ProjBinding {
                streams: 256,
                s_row: 512,
                sign_in: 768,
                out_signs: if code.is_some() { 1024 } else { 0 },
                n: 128,
                k: 256,
                code_id,
                unit: 1.,
                centre_s8: code.map_or(0., |c| c.centre_s8()),
                rot_in: 128,
                rot_out: if code.is_some() { 128 } else { 1 },
                a8_block_size: 128,
            };
            let d = packed("test", p).unwrap();
            assert_eq!(d.binding(), Some(p));
            assert_eq!(
                plan_linear_dispatch(&d).unwrap().kernel,
                LinearDispatchKernel::Fitq2Mma
            );
            assert!(packed("test", Fitq2ProjBinding { sign_in: 0, ..p }).is_err());
            if code.is_some() {
                assert!(packed("test", Fitq2ProjBinding { out_signs: 0, ..p }).is_err());
            }
        }
    }

    #[test]
    fn fitq2_26b_blocks_and_signs() {
        for (n, k, rot_in, rot_out) in [(2112, 2816, 128, 64), (2816, 2112, 64, 128),
            (1408, 2816, 128, 64), (2816, 704, 64, 128)] {
            for code_id in 0..=FQ2_CODE_PLAIN8 {
                let p = Fitq2ProjBinding {
                    streams: 256, s_row: 512, sign_in: 768, out_signs: 1024,
                    n, k, code_id, unit: 1., rot_in, rot_out, a8_block_size: rot_in,
                    centre_s8: FqCode::from_code_id(code_id).map_or(0., |c| c.centre_s8()),
                };
                let d = packed("26B", p).unwrap();
                assert_eq!(d.binding(), Some(p));
                assert!(plan_linear_dispatch(&d).unwrap().rotate_out);
                assert!(packed("26B", Fitq2ProjBinding { out_signs: 0, ..p }).is_err());
            }
        }
    }

    #[test]
    fn recon_guard_keeps_bf16_without_rotation() {
        let t = Gemma4ExactDesc {
            name: "self_attn.o_proj.weight".into(),
            dtype: Gemma4ExactDtype::Bf16,
            shape: vec![5376, 8192],
            ptr: 256,
        };
        let d = exact_linear(t.clone()).unwrap();
        assert_eq!(
            (d.n, d.k, d.data, d.s_row, d.sign_in, d.out_signs),
            (5376, 8192, 256, 0, 0, 0)
        );
        let p = plan_linear_dispatch(&d).unwrap();
        assert!(p.direct_out && !p.rotate_in && !p.rotate_out && d.binding().is_none());
        assert_eq!(p.kernel, LinearDispatchKernel::Bf16Gemv);
        assert!(exact_linear(Gemma4ExactDesc {
            dtype: Gemma4ExactDtype::F16,
            ..t.clone()
        })
        .is_err());
        assert!(exact_linear(Gemma4ExactDesc {
            shape: vec![5376],
            ..t
        })
        .is_err());
    }
}
