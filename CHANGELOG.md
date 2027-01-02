# 변경 이력 (Changelog)

이 프로젝트는 [Semantic Versioning](https://semver.org/lang/ko/)을 따르며, 이 문서는 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식을 참고합니다.

## [1.2.1] - 2027-01-02 (CUDA 아키텍처 선택 `HD_CUDA_ARCH` / `DS_CUDA_ARCH` 및 Windows MSVC UTF-8 빌드 지원)

### 추가 및 수정 (Added / Fixed)
- **CUDA 아키텍처 선택 및 Windows MSVC UTF-8 빌드 지원 (`crates/ds-cuda/build.rs`, `scripts/build_sm86_cubins.sh`, PR #14 by `@crazrain` 백포트):**
  - `HD_CUDA_ARCH` / `DS_CUDA_ARCH` 환경변수로 nvcc 타깃 아키텍처를 지정할 수 있도록 확장했다(미지정 시 기본값 `sm_86` 그대로 유지, 예: `DS_CUDA_ARCH=sm_89` Ada RTX 40 시리즈 빌드 지원).
  - Windows MSVC 타깃 빌드 시 `nvcc`에 `-Xcompiler /utf-8`을 자동 전달해 한글/UTF-8 소스 리터럴 컴파일 오류를 해소했다.
  - 서버 `nvcc 12.6`에서 `kernels/sm86/*.cu` 18개 모듈 전원 `DS_CUDA_ARCH=sm_89` 컴파일 오류·경고 0 및 로컬 `cargo test` 398/398 통과를 확인했다(`sm_86` 기본 런타임·성능 0% 영향).

## [1.2.0] - 2027-01-02 (전 3종 Zero-VRAM 공용 비전 인프라 + `sm_86` 커널 최적화 + 멀티턴 SWA 링 512 확장)

### 추가 (Added)
- **공용 비전 전처리 크레이트 (`crates/vision-isp`)**: 순수 Rust CPU ISP. Gemma-4 실제 학습 지원 티어(`70/140/280/560/1,120` soft tokens, `1,120` 초과 외삽 금지), 공식 `BicubicAa`, `DS_VISION_UPSCALE_SMALL=0`, `1,120` Global 출하 기본값(`DS_VISION_REMOSAIC=1` 옵트인)을 구현했다.
- **Gemma-4 전 3종 Zero-VRAM 비전 인코더 (`gemma4_vision.rs`, `gemma4_vision_sm86.cu`)**:
  - `26B-A4B` · `31B`: 27층 `gemma4_vision` ViT (`scaling=1.0`, `q/k/v_norm`, 2D RoPE `theta=100`, GeGLU, 3×3 풀링×`√1152`, `std_scale`, `embed_vision`) + `sm_86` FP16 Tensor Core FlashAttention(`hd=72`, `grid=(qtile, head)` L2 공유, **`4.22×`**, 공식 골든 `cos=0.999990~0.999997`).
  - `12B`: `gemma4_unified_vision` (10텐서 `99.8 MB` 직결 경로) 자동 분기 로드.
  - 기존 FITQ 2.0 본체 재양자화 없이 모델 폴더 사이드카 `vision.safetensors` 자동 감지로 `256K` VRAM 예산 유지.
- **이미지 임베딩 주입 · 양방향 어텐션 마스크 · 통합 캐시 (`vision_cache.rs`, `gemma4_imma_sm86.cu`)**:
  - 이미지 그룹 전용 양방향 어텐션 커널(`_mm`) 분리 추가(텍스트 전용 경로 오버헤드 0).
  - 순수 Rust SHA-256 `(VISION_MODEL_GEMMA4, w, h, rgb)` 키 + Host RAM LRU (`DS_VISION_CACHE_MB`, `0`=비활성) + 멀티턴 `kv_image_spans` 바인딩 및 이미지 요청 마지막 토큰 `forward_token` 통일(Full/Short `3/3 exact`, `A→B→A` 오염 0, `[A]→[A,B]` 부분 프리픽스).
- **서빙 멀티모달 활성화 (`ds-server`)**: `vision.safetensors` 로드 시 `/health` `vision=true` 및 OpenAI/Anthropic/Responses `image_url`(data URI base64) 지원.
- **공식 성적표 & 문답**: `docs/BENCHMARK_HYANGDAN_v1.2.0_{1_speed,2_longctx,3_vision_gate}.png` (3장 분할 1:1 고선명 수묵 화첩), `docs/RELEASE_QA_v1.2.0.md`.

### 성능 개선 및 수정 (Changed / Fixed)
- **`sm_86` 커널 최적화 7종 (`a16fa41..401c63a`)**: MoE `gu_post` down A8 융합+벡터 FWHT, FITQ2 K블록 타일 선행 발행, 밀집 `plain8` 워프별 이중 버퍼, 압축 타일·전문가 입력 3단 비동기 복사+전치 MMA, 전문가 입력 패딩 축소, `grouped` 프리필 이중 버퍼, 라우터 BF16 텐서코어 교체(`-69.6%`).
- **멀티턴 SWA 물리 링 여유 512행 확장 (`0c8c8b6`)**: `SWA_RING_EXTRA_CAP=512` 및 `exec.swa_ring_slack()` 단일화로 Gemma-4 사고 채널(`<thought>`) 제거 시에도 512토큰 이내 Prefix KV를 무오염 재사용(`31B` 100턴 체인 `600초+ → 129.7초`, `26B` `47.2 → 27.4초`, `12B` `35.7초`).
- **전역 희소 프리필 기본값 기준 교정 (`5815d3b`)**: `PfAttnCfg::sparse_default` 기준을 `!is_moe`에서 멀티-KV 전역(`n_kv_global >= 4`, 31B)으로 한정해, 단일-KV MQA(`12B`, `nk=1`)도 `26B-A4B`(`nk=2`)와 동일하게 정독 기본값으로 장문 회수 정확도를 보장(`12B` `NIAH 128K` `2/3 → 3/3 Exact Match`, `21.2s`).

### 성능 및 검증 (1차 실측, `5815d3b`, RTX 3090 24GB 단독)
- **SpeedBench 8분야 (Thinking ON, 공식 MTP)**: `12B` `201.9 ~ 322.8` · `26B-A4B` **`250.1 ~ 350.2`** (한국어 QA **`303.6`**, Hard `131K` **`310.4`**) · `31B` `121.4 ~ 194.4 tok/s` (한국어 QA `160.6`, Hard `131K 158.8`).
- **누적 `0~4,096` 디코드**: `26B` 평균 **`356.4 tok/s`**(`-4.07%`) · `12B 313.9` (`-33.2%`) · `31B 195.2` (`-43.2%`), `26B` 경계 `4K→256K` `12.58 → 11.95 ms` (`-5.07%`), 4K 프리필 `10,891 tok/s` (V2 희소 256K `9,761`).
- **비전 전 3종 전후 완결 (`280 → 1,120`토큰)**: 합성 6종 OCR 오차 `12B 0.279→0.077(-72.4%)` · `26B 0.180→0.049(-72.6%)` · `31B 0.126→0.038(-70.2%)`, 공인 18종 `12B 75.0→80.5%(0.71s)` · `26B 79.5→80.7%(0.85s)` · **`31B 83.8→85.0%(1.32s)`**, 실사 8종 `12B 41.0→48.1%` · `26B 54.0→64.0%` · `31B 66.6→65.2%` (94MP 8/8 HTTP 200), 통합 캐시 TTFT `2.5~5.1×` (`0.29~0.35s`, Full/Short `3/3 exact`, `A→B→A` 오염 0), `256K` 피크 VRAM `9.64 / 16.60 / 23.07 GiB` (OOM 0).
- **장문 바늘찾기 (`NIAH`) & 통합 JSON/도구/100턴 체인 (`strict_eval.py`)**: 전 3종 `NIAH` **`3/3` Exact Match**(`12B 128K 21.2s` · `26B 128K/256K` · `31B 256K`) 및 `100/100` 완주 (`26B 27.4s`, `12B 35.7s`, `31B 129.7s`, 결함/누출/`watchdog`/VRAM 누수 0, `31B` JSON `5/5`).
- **무결성**: `18 cubin / 640함수 0 spill / 0 stack / 0 LDL·STL / 0 warning`, `cargo build --release` 경고 0, `cargo test` `398/398` PASS, 전 3종 `AR == MTP` 3/3 100% 비트 동일.

### 장기 과제 (Roadmap)
- **전역 희소 프리필 조건(`HD_SPARSE=1`) 장문 바늘 회수(`NIAH 3/3`) 정밀화**: 현재 `31B`(`n_kv_global=4`)는 희소 기본값에서도 `256K 3/3`을 달성하나, `12B`(`nk=1` MQA) 및 `26B-A4B`(`nk=2` MoE 라우터 민감도)는 정확도 우선으로 정독(`2,707` / `4,395 tok/s`)을 기본값으로 둔다. 차기 버전에서 희소 어텐션 선별·보정 기법을 개선해 희소 속도(`5,272` / `9,722 tok/s`)와 `NIAH 3/3`을 동시에 달성하는 것을 장기 과제로 추진한다.

## [1.1.0] - 2027-01-01 (Gemma-4 전 3종 통합 릴리스 — 12B Dense · 26B-A4B MoE · 31B Dense)

### 추가 (Added)
- **Gemma-4 12B Dense (`4.00 bpw`, VRAM `9.46 GiB`) 및 26B-A4B MoE (`3.80 bpw`, VRAM `15.90 GiB`) 정식 지원**: 기존 31B Dense와 함께 전 3종 모두 단일 RTX 3090 24GB에서 `256K` 풀 상주 + Google 공식 MTP 드래프터 구동을 지원한다.
- **26B-A4B MoE FITQ 2.0 & 64열 A8 실행 경로**: 전문가 묶음 처리, 역회전 융합, 워프 내부 전문가 합산, 비동기 입력 복사, 2816 공식 MTP 드래프터를 구현했다.
- **SM86 커스텀 `s8` IMMA GEMM & 청크 FFN 2패스 융합**: `gate+up` GEMM·GeGLU·H128 → 행 A8 융합 및 선형층 형상별 혼합 디스패치로 12B·31B 프리필 성능을 끌어올렸다.
- **실험용 행 블록별 희소 프리필 V2 (`HD_SPARSE_QBLK` 옵트인)**: 선별 병렬화 및 요약 영속 캐시 경로를 추가했다.
- **전 3종 통합 성적표 & 문답**: `docs/BENCHMARK_HYANGDAN_v1.1.0_2027-01-01.png`, `docs/RELEASE_QA_v1.1.0.md` 발행 및 HF 3개 저장소 `drafter/` 동봉.

### 수정 (Fixed)
- **단독 `<channel|>` 제어 토큰 노출 제거 (`140bb02`)**: 공용 출력 파서에서 단독 `<channel|>` 제어 토큰을 걸러내어 100턴 에이전트 체인 재검증(`5/5`)에서 누출 0건을 확인했다.
- **26B 희소 프리필 작업 공간 보강 (`b42ddfd`)**: `sparse_global` 요구량까지 작업 공간을 확보했다.

### 성능 및 검증 (1차 실측, `140bb02`)
- **SpeedBench 8분야 (Thinking ON, 공식 MTP)**: `12B` `209.7 ~ 305.8 tok/s` · `26B-A4B` **`218.0 ~ 309.8 tok/s`** · `31B` `128.4 ~ 191.8 tok/s` (Hard `131K`: `12B 248.1` · `26B-A4B 286.8` · `31B 141.5 tok/s`).
- **장문 바늘찾기 (`NIAH`) 전 3종 돌파**: `12B 128K 3/3` · `26B-A4B 128K/256K 3/3` · `31B 256K 3/3` (기존 v1.0.0 `1/3` 숙제 해결).
- **26B-A4B 장문 평탄성**: 프리필 `4K 9,665 -> 256K 8,768 tok/s` (`32K→256K +0.94%`), 경계 `round_ms` `4K 13.85 -> 256K 13.24 ms` (`-4.40%` 무감쇄), 누적 `0~4,096`토큰 평균 `306.6 tok/s` (`-5.61%` 무감쇄).
- **100턴 연속·병렬 에이전트 체인 (총 141회 도구 호출 · 20회 3중 병렬)**: 전 3종 `100/100` 완주 (`12B 29.9s`, `26B-A4B 21.4s`, `31B 135.2s`), 오류/탈선/`watchdog`/메모리 누수 `0`.
- **무결성**: 전 3종 `AR == MTP` 100% 비트 동일, `17 cubin` / `624함수` `0 spill / 0 stack / 0 LDL·STL / 0 warning`, `cargo build --release` 경고 `0`, `cargo test` 실패 `0`.

## [1.0.0] - 2027-01-01 (최초 공개 릴리스 — 향단엔진 `HD_SM86`, Gemma-4 31B Dense FITQ 2 + 공식 MTP)

### 추가 (Added)
- **Direct Rust + `sm_86` 오프라인 cubin 엔진**: Python 런타임 없이 단일 RTX 3090 24GB에서 Gemma-4 31B Dense(`3.40 bpw` FITQ 2)와 Google 공식 MTP 드래프터(`236 MB`)를 `256K` 풀 상주로 구동한다. 콜드 기동 `6.17초`, VRAM `22.21 GiB`.
- **Google 공식 MTP 드래프터 직결 (`K=6`)**: `l3 Global` 영속 요약 희소 연결과 라운드 내 드래프트 `tab` 재사용으로 `τ=2.720`을 유지한다.
- **장문 희소 디코드 최적화**: `dtopk` 16B 정렬 안전 가드(`(ldt & 3) == 0`)와 `float4` 벡터 적재, `u16_qk` M<=8 4워프 경로(유효행 적재 + 유휴 z 조기 종료)를 반영해 `4K ~ 256K` 경계 512 `round_ms` 감쇄를 `+4.42%`(5.0% 이하 PASS)로 낮췄다.
- **공식 성적표 PNG**: `docs/BENCHMARK_HYANGDAN_v1.0.0_2027-01-01.png` (2x Retina, 신라문화체, 수묵 화첩 서식).
- **출시 검수 문서**: `docs/RELEASE_QA_v1.0.0.md` (Q1~Q7 공식 문답).
- **`ds-server`**: OpenAI 호환 `/v1/chat/completions`·`/v1/completions`·`/v1/responses`, Anthropic 호환 `/v1/messages`, 내장 웹 UI, `/health`·`/metrics`.
- **`HD_CUBIN_DIR`**: `<HD_CUBIN_DIR>/<stem>.cubin`을 런타임에 우선 로드해 `.cu` 수정 후 Rust 재컴파일 없이 실행.
- **`scripts/build_sm86_cubins.sh`**: 모듈별 증분·병렬 nvcc 빌드와 `0 spill / 0 stack / 0 LDL·STL / 0 warning` SASS 감사.

### 성능 (1차 실측)
- SpeedBench 8분야 개별 디코드 `128.4 ~ 191.8 tok/s` (한국어 산문 `99.6`, 한국어 QA `115.6`, Hard 131K `141.5 tok/s`).
- 콜드 프리필 `4K 2,407.1 -> 256K 2,370.3 tok/s`, 64배 확장 감쇄 `1.53%`.
- 연속 누적 출력 `0 ~ 4,096토큰` 512구간 디코드 첫/끝 감쇄 `-6.80%`, 평균 `102.2 tok/s` (SWA 1024 래핑 무감쇄).
- 경계 512 `round_ms` `4K 30.11 -> 256K 31.44 ms` (`+4.42%` PASS), `256K 86.16 tok/s`, `draft_ms 4.16 ms` (`-6.3%` 단축).
- 무손실 정합 `AR == MTP` 100% 비트 동일, `fixed-12` `12/12`, `NIAH 32K/128K` `3/3`, 도구호출 `4/4` 결함 0.
- 정적 무결성: 16 cubin 608함수 `0 spill / 0 stack / 0 LDL·STL / 0 warning`, `cargo build --release` 경고 0, `cargo test` `341/341`.

### 변경 (Changed)
- Gemma-4 외 모델 계열의 모델 모듈·커널·점검 바이너리·평가 스크립트를 공개 저장소에서 제거해 Gemma-4 전용 구성으로 정돈했다.
- README를 v1.0.0 최종 실측 성적표와 수묵 화첩 성적표 PNG 중심으로 정비하고, 한자 표기를 순한글로 바로잡았다.

### 한계 (Known limitations)
- `256K NIAH`는 기존 프리필 이슈 개선 후 추후 업데이트에서 공식 편입 예정이다.
- `12B Dense` · `26B-A4B MoE` FITQ 2.0은 다음 마일스톤에서 순차 공개한다.
