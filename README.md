# 향단엔진 (`HD_SM86`) — 단일 RTX 3090 24GB에서 Gemma-4 31B를 256K까지 품는 Direct Rust + CUDA 추론 엔진

**향단엔진 (`HD_SM86`, Hyangdan SM86)** 은 Python 런타임 없이 Direct Rust + `sm_86` 오프라인 `.cubin`으로 구동되는 Gemma-4 전용 추론 엔진입니다. **단일 RTX 3090 24GB** 한 장에서 **Gemma-4 31B Dense `3.40 bpw`(FITQ 2) + Google 공식 MTP 드래프터 `236 MB` + `256K` 풀 상주**를 실현합니다.

![향단엔진 v1.0.0 공식 성적표](docs/BENCHMARK_HYANGDAN_v1.0.0_2027-01-01.png)

> 전체 검수 문답은 [docs/RELEASE_QA_v1.0.0.md](docs/RELEASE_QA_v1.0.0.md), 변경 이력은 [CHANGELOG.md](CHANGELOG.md)를 보십시오.

---

## v1.0.0 최종 실측 성적표 (RTX 3090 24GB 단독, Linux, 커밋 `f38b392`)

### 출시 핵심 지표

| 항목 | 실측값 |
|---|---|
| 콜드 기동 (`/health` ready까지) | **`6.17초`** |
| 상주 VRAM (단일 RTX 3090 24GB) | **`22.21 GiB`** (`23.5 GiB` 이하) |
| Google 공식 MTP 드래프터 | **`236 MB`** (`K=6`, KV 추가 `+0 B`) |
| 무손실 정합 | **`AR == MTP` 100% 비트 동일** (단문 3/3 + 32K 희소) |
| 지능 (`fixed-12`) | **`12/12` PASS** |
| 장문 회수 (`NIAH 32K / 128K`) | **`3/3` / `3/3`** |
| 도구호출 | **`4/4`** 결함 `0` |
| 커널·빌드 | 16 cubin 608함수 `0 spill / 0 stack / 0 LDL·STL / 0 warning` · `cargo test` `341/341` |

### 1. SpeedBench 8분야 개별 디코드 (`tok/s`, Thinking ON)

| 분야 | reasoning | math | json | code | pattern | prose | literature | random |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **tok/s** | **`191.8`** | `189.8` | `183.5` | `168.5` | `143.8` | `141.1` | `132.8` | `128.4` |

- 한국어 산문 **`99.6`** · 한국어 QA **`115.6`** · 장문 Hard 131K **`141.5 tok/s`**

### 2. 콜드 프리필 `4K ~ 256K` 평탄성 (`tok/s`)

| 컨텍스트 | 4K | 32K | 128K | 256K |
|---|---:|---:|---:|---:|
| **콜드 프리필** | **`2,407.1`** | `2,390.1` | `2,375.2` | `2,370.3` |

- 64배 확장 감쇄 **`1.53%`** · 전 구간 **`2,370 tok/s` 이상**

### 3. 경계 512 디코드 감쇄 (`f38b392` · MTP K=6)

| 컨텍스트 | round_ms | draft_ms | decode (tok/s) |
|---|---:|---:|---:|
| 4K | `30.11` | `4.44` | `95.0` |
| 32K | `30.10` | `4.04` | `95.0` |
| 128K | `30.85` | `4.11` | `87.8` |
| 256K | **`31.44`** | `4.16` | **`86.16`** |

- `4K ~ 256K` `round_ms` 감쇄 **`+4.42%`** (`5.0%` 이하 **PASS**)
- `draft_ms`는 `4K 4.44 > 32K 4.04 > 128K 4.11 > 256K 4.16 ms` (`256K` `-6.3%` 단축)

### 4. 연속 누적 출력 `0 ~ 4,096토큰` 512구간별 디코드 (`tok/s`, SWA 1024 래핑 무감쇄)

| 구간 | 0-512 | 512-1024 | 1024-1536 | 1536-2048 | 2048-2560 | 2560-3072 | 3072-3584 | 3584-4092 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **tok/s** | **`105.5`** | `97.7` | `101.2` | `98.8` | `96.5` | `102.4` | `103.6` | **`112.7`** |

- 첫/끝 감쇄 **`-6.80%`** · 평균 **`102.2 tok/s`**

---

## 아키텍처 요약

- **Direct Engine (Zero Python):** Rust 호스트 + `sm_86` 전용 오프라인 `.cubin` 직접 실행 (`HD_CUBIN_DIR`로 런타임 우선 로드).
- **Gemma-4 네이티브 최적화:**
  - `SWA (sliding_window=1024, D=256)` + `Global (1/6층, D=512)` 하이브리드 어텐션 전용 커널
  - **Google 공식 MTP 드래프터 (`236 MB`, `K=6`)**: `l3 Global` 영속 요약을 타깃 희소 디코드에 연결하고, 라운드 안에서 드래프트 `tab`을 재사용
  - **장문 희소 디코드**: `4K ~ 256K` 경계 512 `round_ms` 감쇄 `+4.42%` (MTP `K=6` 유지, `τ=2.720`)
  - **`dtopk` 정렬 안전 가드**: `ldt` 16B 정렬 조건을 더해 비표준 `max_ctx`에서도 `float4` 벡터 적재 보장
  - **`u16_qk` M<=8 4워프 경로**: 유효행만 적재하고 유휴 z를 조기에 종료해 128K·256K verify 지연을 절감
  - **FITQ 2.0 (`3.40 bpw`)**: 31B Dense를 24GB 단일 카드에 `256K` 풀 상주
- **서빙 (`ds-server`):** OpenAI 호환 `/v1/chat/completions`·`/v1/completions`·`/v1/responses`, Anthropic 호환 `/v1/messages`, 내장 웹 UI, `/health`·`/metrics`.
- **정적 무결성:** 16 cubin 608함수 전원 `0 spill / 0 stack / 0 LDL·STL / 0 warning`, `cargo test` `341/341`.

---

## `ds-server` 실행 방법

```bash
export HD_CUBIN_DIR=build/sm86-cubins
export DS_MAX_CTX=262144

./target/release/ds-server \
  --bind 127.0.0.1:18577 \
  --model-kind gemma4 \
  --model-path /projects/models/fitq2/Gemma-4-31B-it-FITQ2-3.40bpw \
  --drafter-path /projects/models/fitq2/drafters/gemma-4-31B-MTP-FITQ2-fq4 \
  --tokenizer-path /projects/models/fitq2/Gemma-4-31B-it-FITQ2-3.40bpw/tokenizer.json \
  --require-gpu
```

`/health`에서 `ready=true`, `drafter_type=mtp`, `draft_steps=6`, `cublas=true`, `max_ctx=262144`, `watchdog.total=0`을 확인합니다.

---

## 빌드·검증

```bash
# 1) 오프라인 cubin 빌드 + SASS 감사 (16 cubin, 0 spill/stack/LDL·STL/warning)
CUDA_VISIBLE_DEVICES="" bash scripts/build_sm86_cubins.sh

# 2) Rust 릴리스 빌드 및 테스트 (경고 0, 341/341)
CUDA_VISIBLE_DEVICES="" cargo build --release
CUDA_VISIBLE_DEVICES="" cargo test
```

---

## 한계와 다음 걸음

- `256K NIAH`는 기존 프리필 이슈를 개선한 뒤 추후 업데이트에서 공식 편입 예정입니다.
- `12B Dense` · `26B-A4B MoE` FITQ 2.0은 다음 마일스톤에서 순차 공개합니다.
- 본 성적표는 Linux · RTX 3090 24GB 1차 실측 기준입니다.

---

## 라이선스

본 프로젝트는 [`LICENSE`](LICENSE)를 따릅니다.
