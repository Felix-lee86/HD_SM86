# 변경 이력 (Changelog)

이 프로젝트는 [Semantic Versioning](https://semver.org/lang/ko/)을 따르며, 이 문서는 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식을 참고합니다.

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
