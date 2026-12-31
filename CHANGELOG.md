# 변경 이력 (Changelog)

이 프로젝트는 [Semantic Versioning](https://semver.org/lang/ko/)을 따르며, 이 문서는 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식을 참고합니다.

## [1.0.0] - 2026-12-31 (최초 공개 릴리스 — 향단엔진 `HD_SM86`, Gemma-4 31B / 26B-A4B / 12B 전용)

### 추가 (Added)
- **Direct Rust + `sm_86` 오프라인 cubin 엔진**: Python 런타임 없이 RTX 3090(`sm_86`) 단일 카드에서 Gemma-4 3종(`31B` Dense · `26B-A4B` MoE · `12B` Dense)을 서빙한다.
- **FITQ 1.0 / FITQ 2.0** 가중치 로더, **DFlash2 / DFlash / EAGLE-3** 드래프터 직결, Zero-VRAM `SpecMem` 투기 디코드.
- **`ds-server`**: OpenAI 호환 `/v1/chat/completions`·`/v1/completions`·`/v1/responses` + Anthropic `/v1/messages` + 내장 웹 UI, `/health`·`/metrics`.
- **`HD_CUBIN_DIR`**: `<HD_CUBIN_DIR>/<stem>.cubin`을 런타임에 우선 로드해 `.cu` 수정 후 Rust 재컴파일 없이 실행.
- **`scripts/build_sm86_cubins.sh`**: 모듈별 증분·병렬 nvcc 빌드와 `stack 0 B / spill 0 B / SASS LDL·STL 0 / ptxas 경고 0` 감사.

### 변경 (Changed)
- Gemma-4 외 모델 계열의 모델 모듈·커널·점검 바이너리·평가 스크립트를 공개 저장소에서 제거해 Gemma-4 전용 구성으로 정돈했다.

### 성능
- 프리필·디코드 실측 수치는 [`README.md`](README.md)의 성적표를 따른다.
