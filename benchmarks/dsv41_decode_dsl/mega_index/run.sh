#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-Version-2.0
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
base=${RUN:?设置独立输出目录}
dsl=${DSL:?设置 cannbot-dsl 样例仓}
case_name=${2:?指定 full 或 reindex}
case "$case_name" in full|reindex) ;; *) exit 2 ;; esac
function python_side() (
    local side=$1 entry=$2
    shift 2
    local exe
    if [[ $side == A ]]; then source "${PYPTO_ENV:?}"; exe=${PYPTO_PYTHON:-${PY:-python3}}
    else source "${DSL_ENV:?}"; exe=${DSL_PYTHON:-python3}; fi
    export RUN="$base" DSL="$dsl" TMPDIR="$base/tmp" PYPTO_PROG_BUILD_DIR="$base/compile" CANNBOTDSL_CACHE_DIR="$base/cache"
    export SIMPLER_DEVICE_STRACE_ENABLE=1 CANNBOTDSL_NPU_ARCH=dav-3510 OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1
    if [[ $side == A ]]; then export PYTHONPATH="$here/../../../models/deepseek_v4_1_flash:$here/../../..${PYTHONPATH:+:$PYTHONPATH}"; fi
    cd "$base"
    exec "$exe" "$here/$entry" "$@"
)
case "${1:-}" in
    compile)
        mkdir -p "$base"/{compile,cache,logs,tmp,results}
        python_side A compile.py "$case_name"
        ;;
    submit)
        : "${TASKQUEUE_DEVICE_CONF:?使用工作区 performance-task-submit.conf}"
        forward=(--env RUN --env DSL --env TASKQUEUE_DEVICE_CONF --env PYPTO_ENV --env DSL_ENV)
        for name in PYPTO_PYTHON DSL_PYTHON; do if [[ -n ${!name:-} ]]; then forward+=(--env "$name"); fi; done
        printf -v cmd '%q ' bash "$here/run.sh" board "$case_name"
        exec task-submit --device auto --device-num 1 --timeout 3600 --max-time 2400 "${forward[@]}" --run "$cmd"
        ;;
    board)
        : "${TASKQUEUE_TASK_ID:?通过任务队列提交}"
        [[ ${TASK_DEVICE:-} =~ ^[0-9]+$ ]] || exit 2
        prepared="$base"
        base="$prepared/jobs/$TASKQUEUE_TASK_ID"
        mkdir -p "$base"/{logs,results,tmp}
        ln -s "$prepared/cache" "$prepared/compile" "$prepared/$case_name.path" "$base/"
        mkdir "$base/compatibility"
        if [[ $case_name == full ]]; then sample=mega_full_index; else sample=mega_reindex; fi
        cp -R "$dsl/samples/attention/$sample" "$base/compatibility/"
        patch --fuzz=0 -s -d "$base/compatibility" -p1 < "$here/$case_name-0.8.4.patch"
        echo "$TASK_DEVICE" > "$base/logs/device"
        failed=0
        for seg in A1 B1 B2 A2; do
            side=${seg:0:1}
            if [[ -f "$base/logs/$side.failed" ]]; then continue; fi
            if ! python_side "$side" segment.py "$case_name" "$seg" > "$base/logs/$case_name-$seg" 2>&1; then
                touch "$base/logs/$side.failed"
                tail -n 12 "$base/logs/$case_name-$seg" >&2
                failed=1
            fi
        done
        exit "$failed"
        ;;
    *) exit 2 ;;
esac
