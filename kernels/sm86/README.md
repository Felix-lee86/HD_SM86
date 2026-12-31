# kernels/sm86 — `sm_86` PTX/CUDA 커널 팩

이 디렉터리는 RTX 3090(`sm_86`) 전용 오프라인 커널 소스(`*.cu`, `*.cuh`)를 둔다.

- 빌드: `crates/ds-cuda/build.rs`가 `*.cu`를 찾아 `nvcc -O3 -arch=sm_86 -cubin`으로 컴파일한다.
- `nvcc` 미설치 환경에서는 컴파일을 건너뛰고 경고만 출력한다.
- Phase 0 첫 검증 커널: `e4m3_lut.cu` (256-entry Shared E4M3 LUT 변환 + 호스트 검증 하네스).

## 커널 팩 (DESIGN_SPEC.md 기준)

- `e4m3_lut.cu`: OCP E4M3 256-entry Shared LUT 빌드/행 변환 커널(구현 완료)

- `smoke.cu`: `vecadd`, `bf16_mma_tile`, `argmax` (Phase 0 합성 검증)
- `quant_gemm.cu`: NVFP4 / MXFP4 / MXFP8 / W8A8 + 256-entry E4M3/E2M1 Shared LUT GEMM
- `attention.cu`: SWA 무분기 링 / Global Stage(`cp.async`) / Flash Prefill / Lego RoPE+INT8 복원
- `sparse_sdsa.cu`: SDSA Indexer + Block-Max Top-K + Sparse Attend
- `state_moe.cu`: RMSNorm / RoPE / GDP Scan / Fused ReLU²+Q8_1 / MoE Ring·Merge

## Gemma 4 커널 모듈 (`gemma4_*_sm86.cu`)

`gemma4_sm86.cu`(183 커널 모놀리스)는 nvcc 단일 파일이 38 s라 반복이 느려 기능별 모듈로 나눴다.
공용 매크로·헬퍼는 `gemma4_common.cuh`, 한 모듈만 쓰는 헬퍼는 그 모듈 `.cu` 안에 있다.
커널 이름 → 모듈 라우팅은 호스트가 자동으로 한다(`Gemma4Kernels::load()`가 `GEMMA4_CUBIN_STEMS` 전부 로드).
전체 병렬 빌드(`JOBS=24`)는 약 13 s다. `gemma4_eagle3.cu`(6커널 EAGLE-3 드래프터)는 분할 대상이 아닌 독립 모듈이다.

| 모듈 | 커널 | 내용 | nvcc |
|---|---|---|---|
| `gemma4_decode_sm86` | 36 | AR 디코드: norm·융합 norm·QK/V·KV append·SWA/Global 디코드 어텐션·Split-KV·GeGLU·router·MoE 보조·검증 타일 어텐션 | 3.7 s |
| `gemma4_pk_sm86` | 28 | M=1 FITQ1 packed 스트리밍 GEMV·MoE 슬롯 GEMV | 5.9 s |
| `gemma4_p8_sm86` | 34 | M=1 A8 dp4a GEMV·MoE·plain8·A8 양자화/RHT | 6.8 s |
| `gemma4_verify_sm86` | 28 | 검증 M=2..8 GEMV·MoE 토큰 그룹 | 9.9 s |
| `gemma4_fq2_sm86` | 4 | FITQ2 전치 MMA 디코드·검증 | 1.6 s |
| `gemma4_prefill_sm86` | 20 | 청크 프리필(어텐션 제외): 임베딩·KV 1-pass·FFN a8·prepare·희소 Top-K 선택 | 4.7 s |
| `gemma4_imma_sm86` | 11 | 청크 프리필 IMMA 어텐션(1/2-pass·희소·streaming) | 8.6 s |
| `gemma4_dflash_sm86` | 11 | DFlash2 드래프터 `g4df_*`·SVD 헤드 | 1.9 s |
| `gemma4_sparse_dec_sm86` | 11 | 장문 희소 디코드·검증 Global 어텐션(z∪max 타일 선택·GQA 공유 재구성 텐서코어) | 3.8 s |

- 반복 빌드: `bash scripts/build_sm86_cubins.sh gemma4_decode_sm86` (바뀐 모듈만 증분·병렬 nvcc).
- Rust 재컴파일 없이 실행: `HD_CUBIN_DIR=build/sm86-cubins ./target/release/ds-server …`
  (`<HD_CUBIN_DIR>/<stem>.cubin`이 있으면 내장 cubin 대신 사용, 미설정이면 기존 `include_bytes!`).
- 새 커널은 기능이 같은 모듈에 추가한다. 새 모듈 `.cu`를 만들면 `GEMMA4_CUBIN_STEMS`(gemma4_kernels.rs)에
  stem을 추가한다(단위 테스트가 목록과 파일의 일치를 검사한다).
