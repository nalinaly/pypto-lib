#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-Version-2.0
set -eo pipefail

bench_index_src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
bench_index_lib=$(cd "$bench_index_src/../../.." && pwd -P)
: "${INDEX_RUN:?请设置数据与编译目录}" "${DSL:?请设置 cannbot-dsl 样例仓路径}"
bench_index_prepared=$(realpath -m "$INDEX_RUN")
bench_index_samples=$(realpath -e "$DSL")

run_python() (
    side=$1 file=$2
    shift 2
    if [[ "$side" == A ]]; then
        python_bin=${PYPTO_PYTHON:-python3}
        if [[ -n "${PYPTO_ENV:-}" ]]; then source "$PYPTO_ENV"; fi
        export PYTHONPATH="$bench_index_lib/models/deepseek_v4_1_flash:$bench_index_lib${PYTHONPATH:+:$PYTHONPATH}"
        export PYPTO_PROG_BUILD_DIR="$bench_index_prepared/compile" PYPTO_LIB_A5_RUNTIME=host_build_graph_experimental
        export SIMPLER_DEVICE_STRACE_ENABLE=1
    else
        python_bin=${DSL_PYTHON:-python3}
        if [[ -n "${DSL_ENV:-}" ]]; then source "$DSL_ENV"; fi
        export CANNBOTDSL_CACHE_DIR="$bench_index_prepared/cache"
    fi
    export INDEX_RUN="$bench_index_work" DSL="$bench_index_samples" TMPDIR="$bench_index_work/tmp"
    export CANNBOTDSL_NPU_ARCH=dav-3510 TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
    cd "$bench_index_work"
    exec "$python_bin" "$bench_index_src/$file" "$@"
)

action=$1
case "$action" in
    prepare)
        bench_index_work=$bench_index_prepared
        mkdir -p "$bench_index_work"/{compile,cache,tmp}
        run_python A fixture.py
        run_python A build.py qli
        run_python A build.py qsli
        ;;
    submit)
        case "$2" in qli|qsli) ;; *) exit 2 ;; esac
        : "${TASKQUEUE_DEVICE_CONF:?请设置工作区的 performance-task-submit.conf}"
        forward=(--env INDEX_RUN --env DSL --env TASKQUEUE_DEVICE_CONF)
        for name in PYPTO_ENV DSL_ENV PYPTO_PYTHON DSL_PYTHON INDEX_BATCH INDEX_STEP INDEX_HISTORY; do
            [[ -z "${!name:-}" ]] || forward+=(--env "$name")
        done
        printf -v command '%q ' bash "$bench_index_src/run.sh" board "$2"
        exec task-submit --device auto --device-num 1 --max-time 1200 "${forward[@]}" --run "$command"
        ;;
    board)
        [[ "${TASK_DEVICE:-}" =~ ^[0-9]+$ && -n "${TASKQUEUE_TASK_ID:-}" ]]
        case "$2" in qli|qsli) ;; *) exit 2 ;; esac
        bench_index_work="$bench_index_prepared/$TASKQUEUE_TASK_ID"
        mkdir "$bench_index_work"
        mkdir -p "$bench_index_work"/{tmp,logs}
        ln -s "$bench_index_prepared/$2.path" "$bench_index_prepared/fixture.pt" "$bench_index_work"
        for segment in A1 B1 B2 A2; do
            logfile="$bench_index_work/logs/$TASKQUEUE_TASK_ID-$2-$segment"
            if ! run_python "${segment:0:1}" board.py "$2" "$segment" 5 >"$logfile" 2>&1; then
                tail -15 "$logfile" >&2
                exit 1
            fi
        done
        run_python A collect.py "$2"
        ;;
    *) echo '使用 prepare，或 submit {qli|qsli}' >&2; exit 2 ;;
esac
