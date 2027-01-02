# 향단엔진 (`HD_SM86`) — 단일 RTX 3090 24GB에서 Gemma-4 전 3종(12B · 26B-A4B · 31B)을 256K까지 품는 Direct Rust + CUDA 추론 엔진

**향단엔진 (`HD_SM86`, Hyangdan SM86)** 은 Python 런타임 없이 Direct Rust + `sm_86` 오프라인 `.cubin`으로 구동되는 Gemma-4 전용 추론 엔진입니다. **단일 RTX 3090 24GB** 한 장에서 **Gemma-4 전 3종(`12B Dense` · `26B-A4B MoE` · `31B Dense`) FITQ 2.0 본체 + Google 공식 MTP 드래프터 + `256K`(`262,144`) 풀 상주**를 실현합니다.

![향단엔진 v1.1.0 공식 성적표](docs/BENCHMARK_HYANGDAN_v1.1.0_2027-01-01.png)

> 전 3종 통합 검수 문답은 [docs/RELEASE_QA_v1.1.0.md](docs/RELEASE_QA_v1.1.0.md), 변경 이력은 [CHANGELOG.md](CHANGELOG.md)를 보십시오. (이전 v1.0.0 문답: [docs/RELEASE_QA_v1.0.0.md](docs/RELEASE_QA_v1.0.0.md))

---

## v1.1.0 전 3종 최종 실측 성적표 (RTX 3090 24GB 단독, Linux, 커밋 `140bb02`)

### 1. 모델별 핵심 지표 요약 (`256K` 풀 상주 · Google 공식 MTP)

| 항목 | Gemma-4 12B Dense | **Gemma-4 26B-A4B MoE** | Gemma-4 31B Dense |
|---|---:|---:|---:|
| 양자화 (FITQ 2.0) | `4.00 bpw` (`7.00 GiB`) | **`3.80 bpw` (`12.34 GiB`)** | `3.40 bpw` (`14.53 GiB`) |
| Google 공식 MTP 드래프터 | `213 MB` (`K=4`) | **`202 MB` (`K=4`)** | `236 MB` (`K=6`) |
| 상주 VRAM (`256K` 풀 상주) | **`9.46 GiB`** | **`15.90 GiB`** | **`22.21 GiB`** |
| SpeedBench 8분야 (`tok/s`) | `209.7 ~ 305.8` | **`218.0 ~ 309.8`** | `128.4 ~ 191.8` |
| 한국어 산문 / QA (`tok/s`) | `174.9 / 195.6` | **`212.9 / 226.0`** | `99.6 / 115.6` |
| 장문 Hard `131K` (`tok/s`) | `248.1` | **`286.8`** (읽기 `8,432`) | `141.5` |
| 지능 (`fixed-12`) | `10/12` | `11/12` | **`12/12`** |
| 장문 바늘찾기 (`NIAH`) | `128K` **`3/3`** | `128K` **`3/3`** · `256K` **`3/3`** | `128K` **`3/3`** · `256K` **`3/3`** |
| 100턴 연속·병렬 에이전트 체인 | **`100/100`** (`29.9초`) | **`100/100`** (`21.4초`) | **`100/100`** (`135.2초`) |
| 무손실 정합 (`AR == MTP`) | **100% 비트 동일** | **100% 비트 동일** | **100% 비트 동일** |

- **커널·빌드 무결성:** `17 cubin` / `624함수` 전원 `0 spill / 0 stack / 0 LDL·STL / 0 warning` · `cargo build --release` 경고 `0` · `cargo test` 실패 `0`
- **에이전트 안정성:** 100턴 감사 체인(총 141회 도구 호출 · 20회 3중 병렬 · 10/20/30/50/100턴 구간 점검) 전 3종 인자 깨짐 `0` · 탈선 `0` · `watchdog` `0` · 메모리 누수 `0 B` · 단독 `<channel|>` 제어 토큰 누출 `0` (`26B` 재검증 `5/5` PASS)

### 2. SpeedBench 8분야 개별 디코드 (`tok/s`, Thinking ON, Google 공식 MTP)

| 분야 | 12B (`K=4`) | **26B-A4B (`K=4`)** | 31B (`K=6`) |
|---|---:|---:|---:|
| **math** | `305.8` | **`309.8`** | `189.8` |
| **code** | `253.7` | **`287.6`** | `168.5` |
| **reasoning** | `270.9` | **`286.8`** | `191.8` |
| **pattern** | `253.9` | **`280.3`** | `143.8` |
| **json** | `261.9` | **`277.4`** | `183.5` |
| **literature** | `209.7` | **`269.1`** | `132.8` |
| **random** | `242.0` | **`259.8`** | `128.4` |
| **prose** | `226.2` | **`218.0`** | `141.1` |
| **한국어 산문 / QA** | `174.9 / 195.6` | **`212.9 / 226.0`** | `99.6 / 115.6` |
| **장문 Hard `131K`** | `248.1` | **`286.8`** | `141.5` |

### 3. `4K ~ 256K` 장문 평탄성 & 연속 `4,096`토큰 무감쇄 (`26B-A4B` 대표 실측)

- **콜드 프리필 `4K ~ 256K` (`tok/s`):** `4K` **`9,665`** → `32K` `8,686` → `128K` `8,586` → `256K` **`8,768`** (`32K→256K` **`+0.94%`** 평탄; `12B 128K` `5,462` · `31B 256K` `2,261 tok/s`)
- **경계 512 디코드 `round_ms` (`4K ~ 256K`):** `4K` `13.85` → `32K` `12.91` → `128K` `13.02` → `256K` **`13.24 ms`** (`4K→256K` **`-4.40%`** 무감쇄 PASS; `12B +3.83%`, `31B +4.42%`)
- **연속 누적 출력 `0 ~ 4,096`토큰 512구간별 디코드 (`tok/s`, SWA 1024 래핑 무감쇄):**

| 구간 | 0-512 | 512-1024 | 1024-1536 | 1536-2048 | 2048-2560 | 2560-3072 | 3072-3584 | 3584-4096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **26B-A4B (`tok/s`)** | `323.5` | `245.2` | `238.7` | `309.0` | **`356.1`** | `347.5` | `346.9` | `341.6` |

- `26B-A4B` 평균 **`306.6 tok/s`** · 첫/끝 감쇄 **`-5.61%`** PASS (`12B -3.97%` · `31B -6.80%` 전 3종 PASS)

---

## 모델 다운로드 (HuggingFace · Google 공식 MTP 동봉)

세 저장소 모두 `drafter/` 폴더 안에 해당 모델용 **Google 공식 MTP 드래프터**를 함께 포함하고 있습니다.

| 모델 | 양자화 | `256K` VRAM | HuggingFace 저장소 |
|---|---|---:|---|
| **Gemma-4 12B Dense** | `4.00 bpw` | `9.46 GiB` | [felix86lee/Gemma-4-12B-it-FITQ2-4.00bpw](https://huggingface.co/felix86lee/Gemma-4-12B-it-FITQ2-4.00bpw) |
| **Gemma-4 26B-A4B MoE** | `3.80 bpw` | `15.90 GiB` | [felix86lee/Gemma-4-26B-A4B-it-FITQ2-3.80bpw](https://huggingface.co/felix86lee/Gemma-4-26B-A4B-it-FITQ2-3.80bpw) |
| **Gemma-4 31B Dense** | `3.40 bpw` | `22.21 GiB` | [felix86lee/Gemma-4-31B-it-FITQ2-3.40bpw](https://huggingface.co/felix86lee/Gemma-4-31B-it-FITQ2-3.40bpw) |

---

## 아키텍처 요약

- **Direct Engine (Zero Python):** Rust 호스트 + `sm_86` 전용 오프라인 `.cubin` 직접 실행 (`HD_CUBIN_DIR`로 런타임 우선 로드).
- **Gemma-4 전 3종 네이티브 최적화:**
  - **Dense (`12B` · `31B`) + MoE (`26B-A4B`) 단일 엔진 통합:** `SWA (sliding_window=1024, D=256)` + `Global (D=512)` 하이브리드 어텐션, FITQ 2.0 밀집·혼합 전문가(MoE) 64열 A8 묶음 실행 및 역회전 융합
  - **SM86 커스텀 IMMA GEMM & 청크 FFN 융합:** `gate+up` GEMM·GeGLU·H128 → 행 A8 2패스 융합 및 선형층 형상별 혼합 디스패치
  - **Google 공식 MTP 드래프터 직결 (`12B/26B K=4`, `31B K=6`):** `l3 Global` 영속 요약을 타깃 희소 디코드에 연결하고 라운드 내 드래프트 `tab`을 재사용 (`AR == MTP` 100% 비트 동일)
  - **모델별 기본 프리필 전략:** `26B-A4B`는 정독 프리필(`NIAH 128K/256K 3/3`), `12B`·`31B`는 희소 프리필 A안(`512/4096/4096`)을 기본값으로 채택
  - **에이전트·서빙 (`ds-server`):** OpenAI 호환 `/v1/chat/completions`·`/v1/completions`·`/v1/responses`, Anthropic 호환 `/v1/messages`, 병렬 도구 호출, 단독 `<channel|>` 제어 토큰 필터링, 내장 웹 UI, `/health`·`/metrics`
- **정적 무결성:** `17 cubin` `624함수` 전원 `0 spill / 0 stack / 0 LDL·STL / 0 warning`, `cargo build --release` 경고 `0`, `cargo test` 실패 `0`.

---

## `ds-server` 실행 방법

```bash
export HD_CUBIN_DIR=build/sm86-cubins
export DS_MAX_CTX=262144

# 예시: Gemma-4 26B-A4B MoE (12B / 31B는 모델·drafter 경로만 변경)
./target/release/ds-server \
  --bind 127.0.0.1:18577 \
  --model-kind gemma4 \
  --model-path /path/to/Gemma-4-26B-A4B-it-FITQ2-3.80bpw \
  --drafter-path /path/to/Gemma-4-26B-A4B-it-FITQ2-3.80bpw/drafter \
  --tokenizer-path /path/to/Gemma-4-26B-A4B-it-FITQ2-3.80bpw/tokenizer.json \
  --require-gpu
```

`/health`에서 `ready=true`, `drafter_type=mtp`, `draft_steps=4` (`31B`는 `6`), `cublas=true`, `max_ctx=262144`, `watchdog.total=0`을 확인합니다.

---

## 빌드·검증

```bash
# 1) 오프라인 cubin 빌드 + SASS 감사 (17 cubin / 624함수, 0 spill/stack/LDL·STL/warning)
CUDA_VISIBLE_DEVICES="" bash scripts/build_sm86_cubins.sh

# 2) Rust 릴리스 빌드 및 테스트 (경고 0, 실패 0)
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
