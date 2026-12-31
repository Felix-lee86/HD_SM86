# 향단엔진 (`HD_SM86`) — 조선 명기(藝妓)의 섬세함과 날렵함을 닮은 Direct Rust + CUDA 추론 엔진

> *"무거운 짐을 짊어지는 우직한 장사가 **돌쇠(`DS_SM86`)**라면, 비단결 같은 선율 위에 번개처럼 가벼운 춤사위로 다재다능한 재주를 펼치는 조선의 **명기(名妓·藝妓)**가 **향단이(`HD_SM86`)**다."*

**향단엔진 (`HD_SM86`, Hyangdan SM86)** 은 자매 엔진 [돌쇠엔진 (`DS_SM86`)](https://github.com/Felix-lee86/DS_SM86)의 Direct Rust + `sm_86` 오프라인 `.cubin` 아키텍처를 계승하여, **단일 소비자용 NVIDIA GPU (`sm_86`, RTX 3090 24GB 등)** 위에서 **Gemma-4 전 라인업(`26B-A4B MoE` · `12B Dense` · `31B Dense`)** 을 Python 런타임 없이 물리 한계까지 끌어올리는 전용 추론 엔진입니다.

---

## 정체성 & 설계 철학

- **기생(名妓·藝妓) 컨셉:** 단순한 힘겨루기가 아니라, **화려한 기예(SM86 `INT8 IMMA 284 TOPS` · `__dp4a` · Split-KV Flash-Decoding · SpecMem · DFlash2)** 와 **군더더기 없는 우아한 몸놀림(KISS · `0 spill` · `LDL/STL 0` · 바이트 동일 무손실 검증)** 으로 체급을 뛰어넘는 속도와 정밀도를 동시에 빚어냅니다.
- **Direct Engine (Zero Python Overhead):** Rust 호스트 + `sm_86` 전용 오프라인 `.cubin` (`116`개 Gemma-4 커널 전원 `stack 0 B / spill 0 B / SASS LDL·STL 0`, 공용 19 cubin 무결성 유지) 직접 실행.
- **SM86 `INT8` 내부 동작 레벨 통일:** RTX 3090의 `INT8 IMMA (284 TOPS)`와 SIMT `__dp4a`에 맞춰 가중치 언팩·회전(`RHT`)·GEMV·청크 프리필·어텐션(`D=256/512`)을 모두 INT8 중심 파이프라인으로 직결.
- **Gemma-4 네이티브 아키텍처 최적화:**
  - `SWA (sliding_window=1024, D=256)` + `Global (1/6층, D=512, attention_k_eq_v=True)` 하이브리드 어텐션 전용 커널
  - `Global` 층 K-only INT8 KV 캐시로 **`26B-A4B` / `12B` `256K` 풀 컨텍스트** 초경량 수용
  - `31B` 정식 **FITQ 2.0 (`3.40 bpw`, 비전 제외)** 전환으로 24GB 단일 카드 `256K + DFlash2` 동시 상주 목표

---

## 현재 실측 성적표 (RTX 3090 24GB 단독, `290 W`, `HD-P3-C2` 기준)

> 모든 프리필 수치는 교차 3회 중앙값(`tok/s`), V1 대비 **9/9 바이트 동일**, 청크 vs `M=1` `qa 9/9` + `2,408토큰 사실 회수 3/3` 완전 일치, `M=8 Verify` 3종 AR 8행 비트 일치.

### 1. 콜드 프리필 (`cuBLAS INT8` 4096행 청크 + 어텐션 V2 Q-SMEM + `Q norm·RoPE·qa8` 1-Pass)
| 모델 | 1K (`tok/s`) | 4K (`tok/s`) | 8K (`tok/s`) | 16K (`tok/s`) | 비고 |
|---|---:|---:|---:|---:|---|
| **Gemma-4-26B-A4B (MoE)** | `7,003` | **`8,727`** | `8,304` | **`7,693`** | `M=1` 대비 ~55×, RTX 3090 NVFP4 대비 전 구간 +33% 상회 |
| **Gemma-4-12B (Dense)** | `4,308` | **`5,613`** | `5,364` | **`4,897`** | `M=1` 대비 ~80× |
| **Gemma-4-31B (Dense)** | `1,787` | **`2,245`** | `2,157` | **`1,976`** | FITQ 1.0 기준 · 정식 FITQ 2.0 (`3.40bpw`) 연동 예정 |

### 2. 디코드 (AR / Zero-VRAM `SpecMem` / `Verify M=8`)
| 모델 | AR 단문 / 256tok / pos≈2K (`tok/s`) | Zero-VRAM `SpecMem` 합산 (무손실) | `Verify M=8` (1라운드 = 8토큰) |
|---|---:|---:|---:|
| **Gemma-4-26B-A4B (MoE)** | `146.6` / `135.1` / `127.4` | **`179.0`** (`1.35×`, 반복 최대 `2.14×`) | **`18.6~19.0 ms`** (AR 8행 비트 일치) |
| **Gemma-4-12B (Dense)** | `66.2` / `62.1` / `59.5` | **`83.5`** (`1.35×`) | **`35.5~35.8 ms`** (AR 8행 비트 일치) |
| **Gemma-4-31B (Dense)** | `43.2` / `36.3` / `34.8` | **`47.8`** (`1.31×`) | **`71.4~76.9 ms`** (AR 8행 비트 일치) |

- **품질·안전 게이트:** `gemma4_sm86.cubin` **116커널 전원 `stack 0 B / spill 0 B / SASS LDL·STL 0 / ptxas 경고 0`**, 공용 cubin 19개 SHA-256 불변, CPU 워크스페이스 테스트 **692 PASS / 0 FAIL / 경고 0**.

---

## 개발 로드맵 (진행 현황)

- [x] **P0 ~ P2:** Gemma-4 3종(`26B-A4B`, `12B`, `31B`) FITQ 로더·CUDA Graph·합성/실물 3종 정밀 검증
- [x] **P3-A:** SWA + Global **Split-KV Flash-Decoding** (2K 장문 5× 평탄화, Graph D2H `0`)
- [x] **P3-B / B2:** **INT8 `A8 + __dp4a`** 내부 동작 통일 + 5단 워프 셔플 `RHT` (`31B +32%`, `-18 W`)
- [x] **P3-C / C2:** **`cuBLAS INT8` 4096행 청크 프리필** + 어텐션 V2(`Q SMEM` + `LDG.128`) + `Q norm·RoPE·qa8` 1-Pass + `M=8 Verify` + 5층 탭 + Zero-VRAM `SpecMem`
- [ ] **P3-FITQ2 (진행 중):** Gemma-4 `31B` (`3.40 bpw`) · `12B` · `26B-A4B` 정식 **FITQ 2.0** 양자화 & 로더 통합 (`256K` 풀 상주 + `rot_out` 0 ms)
- [ ] **P3-D:** 통합 Gemma-4 **DFlash2 `plain8` (`Spec 7`)** 직결 (`AR == Spec` 100% 비트 동일)
- [ ] **P4:** `ds-server` OpenAI/Anthropic API 서빙 통합 및 8축 실전 검증

---

## 자매 프로젝트

- **돌쇠엔진 (`DS_SM86`)** — Muse-Glimmer / Qwen4 / Hy4.1: [`Felix-lee86/DS_SM86`](https://github.com/Felix-lee86/DS_SM86)

## 라이선스

본 프로젝트는 `Apache-2.0` 라이선스 기반의 자매 엔진 `DS_SM86`을 계승합니다.
