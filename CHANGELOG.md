# 변경 이력 (Changelog)

이 프로젝트는 [Semantic Versioning](https://semver.org/lang/ko/)을 따르며, 이 문서는 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식을 참고합니다.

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
