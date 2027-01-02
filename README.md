# 향단엔진 (`HD_SM86`) — 단일 RTX 3090 24GB에서 Gemma-4 전 3종(12B · 26B-A4B · 31B)의 텍스트·비전을 256K까지 품는 Direct Rust + CUDA 추론 엔진

**향단엔진 (`HD_SM86`, Hyangdan SM86)** 은 Python 런타임 없이 Direct Rust + `sm_86` 오프라인 `.cubin`으로 구동되는 Gemma-4 전용 추론 엔진입니다. **단일 RTX 3090 24GB** 한 장에서 **Gemma-4 전 3종(`12B Dense` · `26B-A4B MoE` · `31B Dense`) FITQ 2.0 본체 + Google 공식 MTP 드래프터 + Zero-VRAM 공용 비전 + `256K`(`262,144`) 풀 상주**를 실현합니다.

![향단엔진 v1.2.0 공식 성적표 1/3 — 요약 · SpeedBench 8갈래](docs/BENCHMARK_HYANGDAN_v1.2.0_1_speed.png)
![향단엔진 v1.2.0 공식 성적표 2/3 — 장문 감쇄 · 256K VRAM](docs/BENCHMARK_HYANGDAN_v1.2.0_2_longctx.png)
![향단엔진 v1.2.0 공식 성적표 3/3 — 비전 전후 · 9축 검수표](docs/BENCHMARK_HYANGDAN_v1.2.0_3_vision_gate.png)

> 전 3종 통합 검수 문답은 [docs/RELEASE_QA_v1.2.0.md](docs/RELEASE_QA_v1.2.0.md), 변경 이력은 [CHANGELOG.md](CHANGELOG.md)를 보십시오. (이전 문답: [v1.1.0](docs/RELEASE_QA_v1.1.0.md) · [v1.0.0](docs/RELEASE_QA_v1.0.0.md))

---

## v1.2.0 전 3종 최종 실측 성적표 (RTX 3090 24GB 단독, Linux, 커밋 `5815d3b`)

### 1. 모델별 텍스트 + 비전 핵심 지표 요약 (`256K` 풀 상주 · Google 공식 MTP · Zero-VRAM 비전)

| 항목 | Gemma-4 12B Dense | **Gemma-4 26B-A4B MoE** | Gemma-4 31B Dense |
|---|---:|---:|---:|
| 양자화 (FITQ 2.0) + 공식 MTP | `4.00 bpw` + MTP `K=4` | **`3.80 bpw` + MTP `K=4`** | `3.40 bpw` + MTP `K=6` |
| 비전 사이드카 (`vision.safetensors`) | Unified `99.8 MB` (10텐서) | **27L ViT `1,145.6 MB`** | 27L ViT `1,151.5 MB` |
| 상주 / 비전 피크 VRAM (`256K` 풀 상주) | **`9.54 / 9.64 GiB`** | **`15.94 / 16.60 GiB`** | **`22.40 / 23.07 GiB`** |
| SpeedBench 8분야 (`tok/s`, Thinking ON) | `201.9 ~ 322.8` | **`250.1 ~ 350.2`** | `121.4 ~ 194.4` |
| 한국어 산문 / QA (`tok/s`) | `230.0 / 226.7` | **`262.9 / 303.6`** | `128.7 / 160.6` |
| 장문 Hard `131K` (`tok/s`) | `216.9` | **`310.4`** | `158.8` |
| 연속 누적 `0~4,096` 평균 (`tok/s`) | `313.9` (`-33.2%`) | **`356.4`** (`-4.07%`) | `195.2` (`-43.2%`) |
| 지능 (`fixed-12`) / 바늘찾기 (`NIAH`) | `10/12` · **`128K 3/3`** | `11/12` · **`128K/256K 3/3`** | **`12/12`** · **`256K 3/3`** |
| 100턴 연속·병렬 에이전트 체인 | **`100/100`** (`35.7초`) | **`100/100`** (`27.4초`) | **`100/100`** (`129.7초`) |
| **비전 V1 합성 6종 OCR (형식무관 CER ↓)** | `0.077` (`01` `0.046`) | **`0.049`** (`01` `0.030`) | **`0.038`** (`4K표 0.017`) |
| **비전 V2 실사 8종 (94MP 노선도 포함)** | `0.481` (`8/8` HTTP 200) | **`0.640`** (`8/8` HTTP 200) | **`0.652`** (`8/8` HTTP 200) |
| **비전 V3 공인 18종 (DocVQA·OCRBench 등)** | `80.5%` | `80.7%` | **`85.0%`** (PASS) |
| **비전 V5 통합 캐시 TTFT (미스 → 히트)** | `0.88 → 0.35s` (`2.5×`) | `0.92 → 0.29s` (`3.2×`) | **`1.48 → 0.29s` (`5.1×`)** |
| 무손실 정합 (`AR == MTP` · 캐시 `OFF == ON`) | **100% 비트 동일** | **100% 비트 동일** | **100% 비트 동일** |

*전 3종 `NIAH` **3/3 Exact Match** (`12B 128K` 기본 정독 `21.2s` · `26B 128K/256K` · `31B 256K`), OOM `0`, `A→B→A` 비전 KV 오염 `0`, 100턴 체인 결함/특수토큰 누출/`watchdog`/VRAM 누수 `0`.*

- **커널·빌드 무결성:** `18 cubin` / `640함수` 전원 `0 spill / 0 stack / 0 LDL·STL / 0 warning` · `cargo build --release` 경고 `0` · `cargo test` **`398/398`** PASS

### 2. SpeedBench 8분야 개별 디코드 (`tok/s`, Thinking ON, Google 공식 MTP)

| 분야 | 12B (`K=4`) | **26B-A4B (`K=4`)** | 31B (`K=6`) |
|---|---:|---:|---:|
| **json** | `253.2` | **`350.2`** | `178.7` |
| **math** | `322.8` | **`346.3`** | `177.3` |
| **code** | `282.0` | **`342.8`** | `194.4` |
| **reasoning** | `315.9` | **`339.7`** | `169.7` |
| **pattern** | `246.7` | **`304.3`** | `167.5` |
| **prose** | `224.8` | **`287.2`** | `142.2` |
| **random** | `222.4` | **`252.9`** | `140.6` |
| **literature** | `201.9` | **`250.1`** | `121.4` |
| **한국어 산문 / QA** | `230.0 / 226.7` | **`262.9 / 303.6`** | `128.7 / 160.6` |
| **장문 Hard `131K`** | `216.9` | **`310.4`** | `158.8` |

### 3. 전 3종 비전 벤치 전후 비교 (`280토큰` 기본 → `1,120토큰` 학습상한 · 통합 캐시 · 응답 속도)

| 비전 항목 (전 → 후) | 12B Unified | 26B-A4B ViT | **31B ViT** |
|---|---:|---:|---:|
| **합성 6종 OCR 오차 (`CER` ↓)** *(280 → 1,120)* | `0.279 → 0.077` (**`-72.4%`**) | `0.180 → 0.049` (**`-72.6%`**) | **`0.126 → 0.038`** (**`-70.2%`**) |
| **공인 18종 정확도 (`%` ↑)** *(280 → 1,120)* | `75.0% → 80.5%` (**`+5.5%p`**) | `79.5% → 80.7%` (**`+1.2%p`**) | **`83.8% → 85.0%`** (**`+1.2%p`**) |
| **실사 8종 정확도 (`%` ↑ · 94MP 포함)** *(280 → 1,120)* | `41.0% → 48.1%` (**`+7.1%p`**) | `54.0% → 64.0%` (**`+10.0%p`**) | **`66.6% → 65.2%`** (`8/8` HTTP 200) |
| **평균 응답 속도 (공인 18종 / 합성 6종, 장당)** | `0.71s / 4.70s` | **`0.85s / 3.90s`** | `1.32s / 7.29s` |
| **통합 캐시 첫 응답 속도 (`TTFT` ↓, 미스 → 히트)** | `0.88 → 0.35s` (**`2.5×`**) | `0.92 → 0.29s` (**`3.2×`**) | **`1.48 → 0.29s`** (**`5.1×`**) |

- 전 3종 `Full/Short 3/3 exact`, `A→B→A` 교차 오염 **`0`건**, `[01]→[01,06]` 부분 프리픽스 `1/2` 히트, `256K` 피크 VRAM `9.64 / 16.60 / 23.07 GiB` (OOM `0`).
- 내부 ViT 커널(`26B`/`31B` 27L FP16 TC FlashAttention `hd=72`)은 공식 PyTorch `transformers 5.5.3` 골든 대비 `cos = 0.999990 ~ 0.999997` · `4.22×` 가속(`0 spill/stack/LDL·STL`).

### 4. 전 3종 프리필·장문 디코드 & 연속 `4,096`토큰 무감쇄 실측

- **단문(`2K`) · 장문(`131K`) 프리필 (`tok/s`):** `26B-A4B` **`10,396 / 4,395`** (`4K 10,891`, 정독 기본 · 옵트인 V2 희소 `256K 9,761`) · `12B` `6,825 / 2,707` (정독 기본 · 옵트인 희소 `5,272`) · `31B` `2,644 / 2,124` (희소 기본 · `256K 2,387`).
- **경계 512 디코드 `round_ms` (`4K → 256K`):** `26B-A4B` `12.58 → 11.95 ms` (**`-5.07%`** PASS) · `31B` `30.11 → 31.44 ms` (`+4.42%` PASS).
- **연속 누적 출력 `0 ~ 4,096`토큰 512구간별 디코드 (`tok/s`, 전 3종 무감쇄 PASS):**

| 모델 (`tok/s`) | 0-512 | 512-1024 | 1024-1536 | 1536-2048 | 2048-2560 | 2560-3072 | 3072-3584 | 3584-4096 | 평균 (감쇄) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **26B-A4B (`K=4`)** | `368.4` | `279.1` | `289.5` | `396.9` | **`403.5`** | `393.9` | `391.7` | `383.4` | **`356.4`** (`-4.07%`) |
| **12B (`K=4`)** | `259.4` | `259.7` | `298.0` | `341.0` | **`358.2`** | `346.5` | `344.3` | `345.4` | **`313.9`** (`-33.2%`) |
| **31B (`K=6`)** | `150.8` | `149.2` | `216.0` | `225.2` | **`226.2`** | `211.0` | `209.1` | `216.0` | **`195.2`** (`-43.2%`) |

---

## 모델 다운로드 (HuggingFace · Google 공식 MTP 동봉)

세 저장소 모두 `drafter/` 폴더 안에 해당 모델용 **Google 공식 MTP 드래프터**를 포함하고 있으며, 모델 폴더에 `vision.safetensors`를 두면 비전 기능이 Zero-VRAM으로 자동 활성화됩니다.

| 모델 | 양자화 | `256K` 상주 / 비전 피크 VRAM | HuggingFace 저장소 |
|---|---|---:|---|
| **Gemma-4 12B Dense** | `4.00 bpw` | `9.54 / 9.64 GiB` | [felix86lee/Gemma-4-12B-it-FITQ2-4.00bpw](https://huggingface.co/felix86lee/Gemma-4-12B-it-FITQ2-4.00bpw) |
| **Gemma-4 26B-A4B MoE** | `3.80 bpw` | `15.94 / 16.60 GiB` | [felix86lee/Gemma-4-26B-A4B-it-FITQ2-3.80bpw](https://huggingface.co/felix86lee/Gemma-4-26B-A4B-it-FITQ2-3.80bpw) |
| **Gemma-4 31B Dense** | `3.40 bpw` | `22.40 / 23.07 GiB` | [felix86lee/Gemma-4-31B-it-FITQ2-3.40bpw](https://huggingface.co/felix86lee/Gemma-4-31B-it-FITQ2-3.40bpw) |

---

## 아키텍처 요약

- **Direct Engine (Zero Python):** Rust 호스트 + `sm_86` 전용 오프라인 `.cubin` 직접 실행 (`HD_CUBIN_DIR` 런타임 우선 로드).
- **Gemma-4 전 3종 텍스트 + 비전 통합:**
  - **Dense (`12B` · `31B`) + MoE (`26B-A4B`) 최적화:** MoE `gu_post` down A8 융합, FITQ2 K블록 선행 적재, 밀집 `plain8` 비동기 이중 버퍼, 3단 비동기 복사+전치 MMA, `grouped` 프리필 이중 버퍼, 라우터 BF16 텐서코어 교체
  - **Zero-VRAM 공용 비전 인프라:** `crates/vision-isp`(`VisionProfile::gemma4()` 공식 티어 `70/140/280/560/1120`, `official BicubicAa`), `26B/31B` 27L ViT `sm_86` FP16 TC FlashAttention(`gemma4_vision_sm86.cu`) + `12B` Unified Vision 10텐서 직결, 이미지 그룹 양방향 어텐션 마스크(`_mm`), 순수 Rust SHA-256 `vision_cache.rs` + 멀티턴 `ImageSpanKey` 바인딩
  - **멀티턴 SWA 물리 링 512행 확장 (`SWA_RING_EXTRA_CAP=512`):** Gemma-4 사고 채널(`<thought>`) 제거 시에도 512토큰 이내 멀티턴·비전 재질의 Prefix KV를 무오염 재사용
  - **서빙 (`ds-server`):** OpenAI 호환 `/v1/chat/completions`·`/v1/completions`·`/v1/responses`, Anthropic 호환 `/v1/messages`, 멀티모달 `image_url`(data URI base64), 병렬 도구 호출, 내장 웹 UI, `/health`·`/metrics`
- **정적 무결성:** `18 cubin` `640함수` 전원 `0 spill / 0 stack / 0 LDL·STL / 0 warning`, `cargo build --release` 경고 `0`, `cargo test` `398/398`.

---

## `ds-server` 실행 방법

```bash
export HD_CUBIN_DIR=build/sm86-cubins
export DS_MAX_CTX=262144
# 선택: DS_VISION_MAX_TOKENS=1120 (70|140|280|560|1120), DS_VISION_CACHE_MB=1024 (0=비활성)

# 예시: Gemma-4 26B-A4B MoE (12B / 31B는 모델·drafter 경로만 변경)
./target/release/ds-server \
  --bind 127.0.0.1:18577 \
  --model-kind gemma4 \
  --model-path /path/to/Gemma-4-26B-A4B-it-FITQ2-3.80bpw \
  --drafter-path /path/to/Gemma-4-26B-A4B-it-FITQ2-3.80bpw/drafter \
  --tokenizer-path /path/to/Gemma-4-26B-A4B-it-FITQ2-3.80bpw/tokenizer.json \
  --require-gpu
```

`/health`에서 `ready=true`, `vision=true`, `drafter_type=mtp`, `draft_steps=4` (`31B`는 `6`), `cublas=true`, `max_ctx=262144`, `watchdog.total=0`을 확인합니다.

---

### Gemma 4 생성 설정

모델 디렉터리의 `generation_config.json`에서 `suppress_tokens`를 읽어 생성 후보를 제한합니다.
파일이나 필드가 없거나 필드가 `null` 또는 빈 배열이면 기존 선택 방식을 사용합니다.
파일이 있으면 UTF-8 JSON 객체여야 하며, 읽기 실패와 잘못된 JSON 또는 토큰 ID는 모델 적재 오류로 보고합니다.
이전에는 EOS만 읽을 때 비정상 파일도 기본값으로 진행할 수 있었습니다. 유효한 설정 파일의 EOS 처리 규칙은 그대로입니다.

생성 제한을 활성화할 때는 해당 정책 ABI를 포함한 `gemma4_decode_sm86.cubin`이 필요합니다.
`HD_CUBIN_DIR` 또는 `DS_CUBIN_DIR`로 cubin을 교체한다면 모델을 적재할 때 CUDA 드라이버가 선택된 모듈의 인자 규격을 검사합니다.
호환성 오류가 발생하면 같은 소스와 대상 GPU로 cubin을 다시 빌드하거나 기본 내장 cubin을 사용하세요.

## 빌드·검증

```bash
# 1) 오프라인 cubin 빌드 + SASS 감사 (18 cubin / 640함수, 0 spill/stack/LDL·STL/warning)
#    기본값 sm_86 — Ada(RTX 40) 등 타 아키텍처는 HD_CUDA_ARCH=sm_89 또는 DS_CUDA_ARCH=sm_89 지정
CUDA_VISIBLE_DEVICES="" bash scripts/build_sm86_cubins.sh

# 2) Rust 릴리스 빌드 및 테스트 (경고 0, 398/398 · Windows MSVC는 /utf-8 자동 전달)
CUDA_VISIBLE_DEVICES="" cargo build --release
CUDA_VISIBLE_DEVICES="" cargo test
```

---

## 참고 사항

- 본 엔진은 **NVIDIA Ampere (`sm_86`, RTX 3090 24GB)** 단독 Linux 환경 기준으로 1차 실측·최적화되었습니다.
- 버그 제보·기능 제안·PR은 언제든 환영합니다.

---

## 라이선스

본 프로젝트는 [`LICENSE`](LICENSE)를 따릅니다.
