#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-Version-2.0
set -eo pipefail

usage() {
    cat <<'EOF'
run.sh prepare [swa dual epi cmp reuse engram]    生成 CPU 输入与参考结果，编译所选 PyPTO 子图
run.sh submit  [swa dual epi cmp reuse engram]    自动分配一张卡，完成同卡 A1/B1/B2/A2
run.sh board   [swa dual epi cmp reuse engram]    队列作业内执行
run.sh diagnose-mla                        自动分配一张卡，复核已准备的 reuse 输入的精度差异
run.sh diagnose                            从已完成任务的 RUN 复核 Compressor 的缓存差异
RUN 为数据目录，DSL 为 cannbot-dsl 样例仓。工具链配置见 README.md。
EOF
}

if [[ $# == 0 || $1 == --help || $1 == -h ]]; then
    usage
    exit 0
fi

action=$1
shift
case "$action" in prepare|submit|board|diagnose|diagnose-mla|diagnose-mla-board) ;; *) usage >&2; exit 2 ;; esac
bench=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
lib=$(cd "$bench/../.." && pwd -P)
: "${RUN:?请设置准备数据的目录 RUN}" "${DSL:?请设置样例仓目录 DSL}"
RUN=$(realpath -m -- "$RUN")
DSL=$(cd "$DSL" && pwd -P)
export RUN DSL
cases=()
while (( $# )); do
    item=$1
    shift
    if [[ "$action" == *board && "$item" == --device && ${1:-} == "${TASK_DEVICE:-}" ]]; then
        shift
        continue
    fi
    case "$item" in
        swa|dual|epi|cmp|reuse|engram) cases+=("$item") ;;
        *)
            # 部分队列版本在命令末尾附加实际分配的设备号。
            if [[ "$action" == *board && "$item" == "${TASK_DEVICE:-}" && "$item" =~ ^[0-9]+$ ]]; then
                continue
            fi
            echo "未知用例 $item" >&2
            exit 2 ;;
    esac
done
if (( ${#cases[@]} == 0 )); then cases=(swa dual epi cmp reuse engram); fi

# 两个解释器各自加载 CANN 及其运行库；环境脚本可以切换工作目录。
with_python() (
    set -e
    local side=$1 script=$2 setup interpreter work_dir=$RUN sample_dir=$DSL
    shift 2
    if [[ -n "${CANN_ENV:-}" ]]; then source "$CANN_ENV" || exit $?; fi
    if [[ "$side" == A ]]; then
        setup=${PYPTO_ENV:-}
        interpreter=${PYPTO_PYTHON:-python3}
    else
        setup=${DSL_ENV:-}
        interpreter=${DSL_PYTHON:-python3}
    fi
    if [[ -n "$setup" ]]; then source "$setup" || exit $?; fi
    export RUN=$work_dir DSL=$sample_dir
    export CANNBOTDSL_NPU_ARCH=dav-3510 PYTHONNOUSERSITE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
    export TMPDIR="$RUN/tmp" TMP="$RUN/tmp" TEMP="$RUN/tmp"
    if [[ "$side" == A ]]; then
        export PYTHONPATH="$lib/models/deepseek_v4_1_flash:$lib${PYTHONPATH:+:$PYTHONPATH}"
        export PYPTO_LIB_A5_RUNTIME=host_build_graph_experimental SIMPLER_DEVICE_STRACE_ENABLE=1
        export PYPTO_PROG_BUILD_DIR="$RUN/compile"
        export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=2
    else
        export CANNBOTDSL_CACHE_DIR="$prepared/cache"
        export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    fi
    cd "$RUN" || exit $?
    exec "$interpreter" "$bench/$script" "$@"
)

prepared=$RUN
case "$action" in
    prepare)
        mkdir -p "$RUN"/{inputs,tmp,compile,compatibility,cache}
        case " ${cases[*]} " in
            *" epi "*) with_python A data.py ;;
            *" reuse "*|*" cmp "*|*" swa "*|*" dual "*) with_python A data.py --attention-only ;;
        esac
        if [[ " ${cases[*]} " == *" cmp "* ]]; then with_python A make_comp.py; fi
        if [[ " ${cases[*]} " == *" engram "* ]]; then with_python A engram_input.py; fi
        case " ${cases[*]} " in *" swa "*|*" dual "*) with_python B prepare_dsl.py ;; esac
        for item in "${cases[@]}"; do with_python A pypto_cases.py "$item"; done
        ;;
    diagnose)
        with_python A diagnose_cmp.py
        ;;
    submit|diagnose-mla)
        : "${TASKQUEUE_DEVICE_CONF:?请选择工作区的 performance-task-submit.conf}"
        TASKQUEUE_DEVICE_CONF=$(realpath -e -- "$TASKQUEUE_DEVICE_CONF")
        export TASKQUEUE_DEVICE_CONF
        forward=(--env RUN --env DSL --env TASKQUEUE_DEVICE_CONF)
        for name in PYPTO_ENV DSL_ENV CANN_ENV PYPTO_PYTHON DSL_PYTHON DSV41_REUSE_ENTRY; do
            if [[ -n "${!name:-}" ]]; then forward+=(--env "$name"); fi
        done
        if [[ "$action" == diagnose-mla ]]; then
            printf -v command '%q ' bash "$bench/run.sh" diagnose-mla-board
        else
            printf -v command '%q ' bash "$bench/run.sh" board "${cases[@]}"
        fi
        exec task-submit --device auto --device-num 1 --timeout 3600 --max-time 2700 "${forward[@]}" --run "$command"
        ;;
    board|diagnose-mla-board)
        : "${TASKQUEUE_TASK_ID:?请通过任务队列提交}" "${TASKQUEUE_DEVICE_CONF:?缺少队列配置}"
        if [[ ! "${TASK_DEVICE:-}" =~ ^[0-9]+$ ]]; then
            echo "需要一张自动分配的 NPU，实际 TASK_DEVICE=${TASK_DEVICE:-}" >&2
            exit 2
        fi
        export RUN="$prepared/jobs/$TASKQUEUE_TASK_ID"
        mkdir -p "$prepared/jobs"
        mkdir "$RUN"
        log="$RUN/logs/$TASKQUEUE_TASK_ID"
        mkdir -p "$log" "$RUN"/{results,compile,tmp}
        printf '%s\n' "$TASK_DEVICE" > "$log/device"
        printf 'TASK_DEVICE=%s\nRUN=%s\n' "$TASK_DEVICE" "$RUN"
        ln -s "$prepared/inputs" "$prepared/compatibility" "$RUN/"
        if [[ -f "$prepared/shape.json" ]]; then ln -s "$prepared/shape.json" "$RUN/"; fi
        if [[ "$action" == diagnose-mla-board ]]; then
            with_python B diagnose_mla.py capture
            with_python A diagnose_mla.py compare
            exit
        fi
        failed=0
        for item in "${cases[@]}"; do
            for suffix in path runtime; do ln -s "$prepared/$item.$suffix" "$RUN/"; done
            for segment in A1 B1 B2 A2; do
                side=${segment:0:1}
                if [[ "$side" == A ]]; then driver=board_A.py; else driver=dsl_cases.py; fi
                args=("$item" 5 "$segment")
                if [[ "$side" == B && "$item" == reuse ]]; then
                    args+=(--reuse-entry "${DSV41_REUSE_ENTRY:-equal_length}")
                fi
                output="$log/$item-$segment.log"
                printf '%s %s\n' "$item" "$segment"
                if with_python "$side" "$driver" "${args[@]}" > "$output" 2>&1; then
                    continue
                fi
                tail -n 12 "$output" >&2
                failed=1
                break
            done
        done
        exit "$failed"
        ;;
esac
