# kernels/sm86 — `sm_86` CUDA 커널 팩

이 디렉터리는 RTX 3090(`sm_86`) 전용 오프라인 커널 소스(`*.cu`, `*.cuh`)를 둔다.

- 빌드: `crates/ds-cuda/build.rs`가 `*.cu`를 찾아 `nvcc -O3 -arch=sm_86 -cubin`으로 컴파일한다.
- `nvcc` 미설치 환경에서는 컴파일을 건너뛰고 경고만 출력한다(CPU 전용 `cargo test` 허용).
- 감사: `bash scripts/build_sm86_cubins.sh`가 전 모듈의 `stack 0 B / spill 0 B / SASS LDL·STL 0 / ptxas 경고 0`을 검사한다.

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

## 공용 모듈 (Gemma-4가 함께 로드)

| 모듈 | 용도 |
|---|---|
| `qwen4_fitq_sm86`, `qwen4_prefill_sm86` | Gemma-4 공용 FITQ 1.0 선형 GEMV·프리필 커널 |
| `fitq2_sm86`, `fitq2_prefill_sm86` | FITQ 2.0 디코드·프리필 |
| `embed_lmhead` | 임베딩 룩업·LM-Head GEMV·argmax·top-k/p 샘플링 |
| `dflash2` | DFlash2 드래프터 |

- 반복 빌드: `bash scripts/build_sm86_cubins.sh gemma4_decode_sm86` (바뀐 모듈만 증분·병렬 nvcc).
- Rust 재컴파일 없이 실행: `HD_CUBIN_DIR=build/sm86-cubins ./target/release/ds-server …`
  (`<HD_CUBIN_DIR>/<stem>.cubin`이 있으면 내장 cubin 대신 사용, 미설정이면 기존 `include_bytes!`).
- 새 커널은 기능이 같은 모듈에 추가한다. 새 모듈 `.cu`를 만들면 `GEMMA4_CUBIN_STEMS`(gemma4_kernels.rs)에
  stem을 추가한다(단위 테스트가 목록과 파일의 일치를 검사한다).
