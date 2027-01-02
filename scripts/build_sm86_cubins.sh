#!/usr/bin/env bash
# sm_86 오프라인 cubin 증분·병렬 빌드 + SASS 감사 스크립트.
#
# kernels/sm86/*.cu 전부를 `nvcc -O3 -arch=sm_86 -cubin --ptxas-options=-v`로
# 컴파일하고, `cuobjdump --dump-sass`로 함수별 레지스터 수(최대 R 인덱스),
# STACK spill(STL/LDL), BSSY 개수를 집계해 TSV 리포트로 남긴다.
#
# - 증분: `.cu`가 include하는 kernels/sm86 파일(.cuh 포함)과 nvcc 버전·옵션의 sha256이 지난 빌드와
#   같고 cubin이 있으면 nvcc를 건너뛴다(`nvcc -M`으로 의존 파일을 뽑아 정확히 추적).
#   예: gemma4_common.cuh 한 줄 수정 → 그것을 include한 모듈만 재빌드.
# - 병렬: 변경된 모듈을 `JOBS`개(기본 = 코어 수)씩 동시에 nvcc로 컴파일한다.
# - 런타임 반영: 산출물 OUT_DIR을 `HD_CUBIN_DIR=<OUT_DIR>`로 지정해 실행하면 Rust 재컴파일 없이
#   바로 새 cubin이 로드된다(`cubin_registry::embedded_cubin`).
#
# Linux 서버의 `strata-opt:sm86` 컨테이너 안에서 실행하는 것을 기준으로 하며,
# 호스트에 nvcc가 없고 docker + strata-opt:sm86 이미지가 있으면 컨테이너로
# 자동 재진입한다.
#
# 사용법:
#   bash scripts/build_sm86_cubins.sh                    # 전체(증분)
#   bash scripts/build_sm86_cubins.sh gemma4_decode_sm86 # 지정 모듈만(stem 목록)
#   FORCE=1 JOBS=8 bash scripts/build_sm86_cubins.sh     # 증분 무시 · 병렬 8
#   AUDIT=0 bash scripts/build_sm86_cubins.sh gemma4_decode_sm86   # 감사 생략(반복 개발용)
#   NVCC=/usr/local/cuda/bin/nvcc OUT_DIR=/tmp/sm86 bash scripts/build_sm86_cubins.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
KERNEL_DIR="${KERNEL_DIR:-${ROOT_DIR}/kernels/sm86}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/build/sm86-cubins}"
DOCKER_IMAGE="${DOCKER_IMAGE:-strata-opt:sm86}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
FORCE="${FORCE:-0}"
AUDIT="${AUDIT:-1}" # 0이면 SASS 덤프·감사를 건너뛰고 nvcc만(개발 반복용, 가장 빠름)
CUDA_ARCH="${HD_CUDA_ARCH:-${DS_CUDA_ARCH:-sm_86}}"
NVCC_FLAGS=(-O3 "-arch=${CUDA_ARCH}" -cubin --ptxas-options=-v)

# 명시 환경변수가 없으면 PATH → /usr/local/cuda/bin 순으로 도구를 자동 탐색한다.
find_tool() {
  local explicit="$1" default_name="$2" cuda_path="$3"
  if [[ -n "${explicit}" ]]; then
    printf '%s\n' "${explicit}"
    return 0
  fi
  if command -v "${default_name}" >/dev/null 2>&1; then
    command -v "${default_name}"
    return 0
  fi
  if [[ -x "${cuda_path}" ]]; then
    printf '%s\n' "${cuda_path}"
    return 0
  fi
  printf '%s\n' "${default_name}"
}

NVCC="$(find_tool "${NVCC:-}" nvcc /usr/local/cuda/bin/nvcc)"
CUOBJDUMP="$(find_tool "${CUOBJDUMP:-}" cuobjdump /usr/local/cuda/bin/cuobjdump)"

# 호스트에 nvcc가 없으면 strata-opt:sm86 컨테이너에서 동일 스크립트를 재실행한다.
if ! command -v "${NVCC}" >/dev/null 2>&1; then
  if command -v docker >/dev/null 2>&1 \
    && docker image inspect "${DOCKER_IMAGE}" >/dev/null 2>&1; then
    echo "[build_sm86_cubins] 호스트 nvcc 없음 -> ${DOCKER_IMAGE} 컨테이너로 실행"
    KERNEL_REL="${KERNEL_DIR#"${ROOT_DIR}"/}"
    if [[ "${KERNEL_REL}" == "${KERNEL_DIR}" ]]; then
      KERNEL_REL="kernels/sm86"
    fi
    OUT_REL="${OUT_DIR#"${ROOT_DIR}"/}"
    if [[ "${OUT_REL}" == "${OUT_DIR}" ]]; then
      OUT_REL="build/sm86-cubins"
    fi
    exec docker run --rm \
      --entrypoint "" \
      -v "${ROOT_DIR}:/work" \
      -w /work \
      -e "KERNEL_DIR=/work/${KERNEL_REL}" \
      -e "OUT_DIR=/work/${OUT_REL}" \
      -e "NVCC=${NVCC}" \
      -e "CUOBJDUMP=${CUOBJDUMP}" \
      -e "JOBS=${JOBS}" -e "FORCE=${FORCE}" -e "AUDIT=${AUDIT}" \
      -e "HD_CUDA_ARCH=${HD_CUDA_ARCH:-}" -e "DS_CUDA_ARCH=${DS_CUDA_ARCH:-}" \
      "${DOCKER_IMAGE}" \
      bash scripts/build_sm86_cubins.sh "$@"
  fi
  echo "[build_sm86_cubins] 오류: nvcc(${NVCC})를 찾을 수 없고 ${DOCKER_IMAGE} 컨테이너도 없습니다." >&2
  exit 127
fi

if ! command -v "${CUOBJDUMP}" >/dev/null 2>&1; then
  echo "[build_sm86_cubins] 오류: cuobjdump(${CUOBJDUMP})를 찾을 수 없습니다." >&2
  exit 127
fi

if [[ ! -d "${KERNEL_DIR}" ]]; then
  echo "[build_sm86_cubins] 오류: 커널 디렉터리 없음: ${KERNEL_DIR}" >&2
  exit 1
fi

shopt -s nullglob
CU_FILES=()
if [[ $# -gt 0 ]]; then
  for stem in "$@"; do CU_FILES+=("${KERNEL_DIR}/${stem%.cu}.cu"); done
else
  CU_FILES=("${KERNEL_DIR}"/*.cu)
fi
shopt -u nullglob
if [[ ${#CU_FILES[@]} -eq 0 ]]; then
  echo "[build_sm86_cubins] 오류: ${KERNEL_DIR}에 *.cu 파일이 없습니다." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
REPORT="${OUT_DIR}/sass_audit.tsv"
printf 'cubin\tsymbol\tregisters_max\tptxas_registers\tstack_frame_bytes\tspill_stores\tspill_loads\tbssy\tstl\tldl\n' > "${REPORT}"

TOTAL_BSSY=0
TOTAL_SPILL=0
FAILED=0

# ptxas -v 로그를 함수별 맵으로 변환한다.
# `Compiling entry function '<mangled>'` 블록마다 그 뒤의
# `Used N registers` / `bytes stack frame` / `bytes spill *`를
# 해당 함수에만 귀속시켜 `name<TAB>regs<TAB>stack<TAB>spill_stores<TAB>spill_loads`로 쓴다.
# (첫 발생값 전역 추출 금지: 함수가 여러 개인 cubin에서 전부 첫 함수 값으로 오염됨.)
parse_ptxas_map() {
  local log="$1" map_file="$2"
  awk '
    function flush() {
      if (cur != "") printf "%s\t%d\t%d\t%d\t%d\n", cur, regs, stack, ss, sl
    }
    /Compiling entry function/ {
      flush()
      cur = ""; regs = 0; stack = 0; ss = 0; sl = 0
      nq = split($0, qparts, sprintf("%c", 39))
      if (nq >= 3 && qparts[2] != "") {
        cur = qparts[2]
      } else if (NF >= 4) {
        cur = $4
      }
      next
    }
    cur != "" {
      if (match($0, /Used [0-9]+ registers/)) regs = substr($0, RSTART + 5, RLENGTH - 5) + 0
      if (match($0, /[0-9]+ bytes stack frame/)) stack = substr($0, RSTART, RLENGTH) + 0
      if (match($0, /[0-9]+ bytes spill stores/)) ss = substr($0, RSTART, RLENGTH) + 0
      if (match($0, /[0-9]+ bytes spill loads/)) sl = substr($0, RSTART, RLENGTH) + 0
    }
    END { flush() }
  ' "${log}" > "${map_file}"
}

# SASS에서 함수별 지표를 추출해 TSV에 append한다.
# 인자: cubin 파일명, SASS 파일, ptxas 함수별 맵 파일, 출력 TSV(해당 모듈 행만 append)
audit_sass() {
  local cubin_name="$1" sass_file="$2" ptxas_map="$3" out_tsv="$4"

  awk -v cubin="${cubin_name}" '
    FNR == NR {
      regs[$1] = $2 + 0; stack[$1] = $3 + 0
      ss[$1] = $4 + 0; sl[$1] = $5 + 0
      next
    }
    function flush() {
      if (name == "") return
      printf "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",
        cubin, name, max_reg + 1,
        (name in regs ? regs[name] : 0), (name in stack ? stack[name] : 0),
        (name in ss ? ss[name] : 0), (name in sl ? sl[name] : 0), bssy, stl, ldl
    }
    /^[[:space:]]*Function : / {
      flush()
      name = $0
      sub(/^[[:space:]]*Function : /, "", name)
      sub(/[[:space:]]+$/, "", name)
      max_reg = -1; bssy = 0; stl = 0; ldl = 0
      next
    }
    name != "" {
      line = $0
      if (match(line, /(^|[^A-Za-z0-9_])BSSY([^A-Za-z0-9_]|$)/)) bssy++
      if (match(line, /(^|[^A-Za-z0-9_])STL([^A-Za-z0-9_]|$)/)) stl++
      if (match(line, /(^|[^A-Za-z0-9_])LDL([^A-Za-z0-9_]|$)/)) ldl++
      rest = line
      while (match(rest, /(^|[^A-Za-z0-9_])R[0-9]+/)) {
        token = substr(rest, RSTART, RLENGTH)
        sub(/[^R0-9]/, "", token)
        reg = substr(token, 2) + 0
        if (reg > max_reg) max_reg = reg
        rest = substr(rest, RSTART + RLENGTH)
      }
    }
    END { flush() }
  ' "${ptxas_map}" "${sass_file}" >> "${out_tsv}"
}

# 모듈 1개: 증분 판정 → nvcc → SASS 덤프 → 모듈별 감사 행(<stem>.audit.tsv). 병렬 호출용(서브셸).
build_one() {
  local cu="$1" stem cubin ptxas_log ptxas_map sass_file audit stamp want deps
  stem="$(basename "${cu}" .cu)"
  cubin="${OUT_DIR}/${stem}.cubin"
  ptxas_log="${OUT_DIR}/${stem}.ptxas.log"
  ptxas_map="${OUT_DIR}/${stem}.ptxas.map"
  sass_file="${OUT_DIR}/${stem}.sass"
  audit="${OUT_DIR}/${stem}.audit.tsv"
  stamp="${OUT_DIR}/${stem}.stamp"

  # 의존 파일(kernels/sm86 안의 .cu/.cuh)만 해시 + nvcc 버전·옵션 → 증분 키.
  deps="$("${NVCC}" -M -arch=sm_86 "-I${KERNEL_DIR}" "${cu}" 2>/dev/null \
    | tr -d '\\' | tr ' ' '\n' | grep -F "${KERNEL_DIR}" | sort -u || true)"
  want="$({ "${NVCC}" --version | tail -n 1; echo "${NVCC_FLAGS[*]}"; echo "${cu}"; echo "${deps}" | xargs -r sha256sum; } | sha256sum | cut -d' ' -f1)"
  if [[ "${FORCE}" != "1" && -s "${cubin}" && ( "${AUDIT}" == "0" || -f "${audit}" ) && -f "${stamp}" \
        && "$(cat "${stamp}")" == "${want}" ]]; then
    echo "[build_sm86_cubins] 최신 ${stem}.cubin (건너뜀)"
    return 0
  fi

  echo "[build_sm86_cubins] nvcc ${stem}.cu -> ${stem}.cubin"
  rm -f "${stamp}" "${audit}"
  if ! "${NVCC}" "${NVCC_FLAGS[@]}" "-I${KERNEL_DIR}" "${cu}" -o "${cubin}" >"${ptxas_log}" 2>&1; then
    echo "[build_sm86_cubins] 오류: ${stem}.cu 컴파일 실패" >&2
    cat "${ptxas_log}" >&2
    return 1
  fi
  if [[ "${AUDIT}" == "0" ]]; then
    printf '%s' "${want}" > "${stamp}"
    return 0
  fi
  if ! "${CUOBJDUMP}" --dump-sass "${cubin}" >"${sass_file}" 2>&1; then
    echo "[build_sm86_cubins] 오류: ${stem}.cubin SASS 덤프 실패" >&2
    cat "${sass_file}" >&2
    return 1
  fi
  parse_ptxas_map "${ptxas_log}" "${ptxas_map}"
  : > "${audit}"
  audit_sass "${stem}.cubin" "${sass_file}" "${ptxas_map}" "${audit}"
  printf '%s' "${want}" > "${stamp}"
}
export -f build_one parse_ptxas_map audit_sass
export NVCC CUOBJDUMP KERNEL_DIR OUT_DIR FORCE AUDIT
export NVCC_FLAGS_STR="${NVCC_FLAGS[*]}"

# xargs 서브셸은 배열을 상속하지 못하므로 문자열에서 복원한다.
run_one() { IFS=' ' read -r -a NVCC_FLAGS <<< "${NVCC_FLAGS_STR}"; build_one "$1"; }
export -f run_one

START_NS="$(date +%s%N)"
if ! printf '%s\0' "${CU_FILES[@]}" | xargs -0 -n 1 -P "${JOBS}" bash -c 'run_one "$1"' _; then
  FAILED=1
fi
ELAPSED_MS=$(( ($(date +%s%N) - START_NS) / 1000000 ))

# 모듈별 감사 행을 파일명 순으로 합친다(요청한 .cu 기준, 실패 모듈은 행이 없다).
for cu in "${CU_FILES[@]}"; do
  audit="${OUT_DIR}/$(basename "${cu}" .cu).audit.tsv"
  [[ -f "${audit}" ]] && cat "${audit}" >> "${REPORT}"
done

if [[ "${FAILED}" -ne 0 ]]; then
  echo "[build_sm86_cubins] 실패한 커널이 있습니다. 리포트: ${REPORT}" >&2
  exit 1
fi

# 요약 출력 및 누적 지표 계산.
echo
echo "[build_sm86_cubins] SASS 감사 요약 (${REPORT})"
column -t -s $'\t' "${REPORT}" 2>/dev/null || cat "${REPORT}"

TOTAL_BSSY="$(awk -F'\t' 'NR > 1 { s += $8 } END { print s + 0 }' "${REPORT}")"
TOTAL_SPILL="$(awk -F'\t' 'NR > 1 { s += $6 + $7 } END { print s + 0 }' "${REPORT}")"
FUNC_COUNT="$(awk -F'\t' 'NR > 1 { c++ } END { print c + 0 }' "${REPORT}")"
echo "[build_sm86_cubins] 완료: cubin ${#CU_FILES[@]}개, 함수 ${FUNC_COUNT}개, BSSY ${TOTAL_BSSY}, spill bytes ${TOTAL_SPILL}, ${ELAPSED_MS} ms (JOBS=${JOBS})"
echo "[build_sm86_cubins] 런타임 반영(Rust 재컴파일 없음): HD_CUBIN_DIR=${OUT_DIR} <실행 파일>"
