#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-Version-2.0
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
bench=$(dirname "$here")
lib=$(cd "$bench/../.." && pwd -P)
: "${RUN:?设置本次数据目录}" "${DSL:?设置 DSL 样例仓目录}"
prepared=$(realpath -m "$RUN")
samples=$(cd "$DSL" && pwd -P)
action=${1:-}
operator=${2:-}
if [[ $action != prepare && ! $operator =~ ^(qw|k|attn)$ ]]; then
    echo '用法：run.sh prepare | submit qw|k|attn | board qw|k|attn' >&2
    exit 2
fi
execute_python() (
    side=$1 script=$2 target=$RUN
    shift 2
    if [[ -n ${CANN_ENV:-} ]]; then source "$CANN_ENV"; fi
    if [[ $side == A ]]; then
        envfile=${PYPTO_ENV:-}
        interpreter=${PYPTO_PYTHON:-python3}
    else
        envfile=${DSL_ENV:-}
        interpreter=${DSL_PYTHON:-python3}
    fi
    if [[ -n $envfile ]]; then source "$envfile"; fi
    export RUN=$target DSL=$samples TMPDIR=$target/tmp TEMP=$target/tmp TMP=$target/tmp
    export CANNBOTDSL_NPU_ARCH=dav-3510 TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
    export PYTHONPATH=$bench:$lib/models/deepseek_v4_1_flash:$lib${PYTHONPATH:+:$PYTHONPATH}
    if [[ $side == A ]]; then
        export PYPTO_LIB_A5_RUNTIME=host_build_graph_experimental SIMPLER_DEVICE_STRACE_ENABLE=1
        export PYPTO_PROG_BUILD_DIR=$prepared/compile OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    else
        export CANNBOTDSL_CACHE_DIR=$prepared/cache OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    fi
    cd "$TMPDIR"
    exec "$interpreter" "$script" "$@"
)
export RUN=$prepared DSL=$samples
case $action in
    prepare)
        mkdir -p "$RUN"/{inputs,tmp,compile,cache}
        if [[ ! -s $RUN/inputs/newkv.bin ]]; then
            execute_python A "$bench/data.py" --attention-only
        fi
        execute_python A "$here/prepare.py"
        execute_python A "$here/native_attn.py"
        for c in k qw attn; do execute_python A "$here/build.py" "$c"; done
        ;;
    submit)
        : "${TASKQUEUE_DEVICE_CONF:?设置工作区 performance-task-submit.conf 绝对路径}"
        args=(--env RUN --env DSL --env TASKQUEUE_DEVICE_CONF)
        for name in CANN_ENV PYPTO_ENV DSL_ENV PYPTO_PYTHON DSL_PYTHON; do
            if [[ -n ${!name:-} ]]; then args+=(--env "$name"); fi
        done
        printf -v command '%q ' bash "$here/run.sh" board "$operator"
        exec task-submit --device auto --device-num 1 "${args[@]}" --run "$command"
        ;;
    board)
        : "${TASKQUEUE_TASK_ID:?请通过队列分配 NPU}"
        if [[ ! ${TASK_DEVICE:-} =~ ^[0-9]+$ ]]; then echo '需要一张自动分配的 NPU' >&2; exit 2; fi
        export RUN=$prepared/jobs/$TASKQUEUE_TASK_ID
        mkdir -p "$RUN"/{results,tmp} "$RUN/logs/$TASKQUEUE_TASK_ID"
        ln -s "$prepared/inputs" "$prepared/prologue-$operator.path" "$RUN/"
        if [[ -f $prepared/shape.json ]]; then ln -s "$prepared/shape.json" "$RUN/"; fi
        for seg in A1 B1 B2 A2; do
            file=$RUN/logs/$TASKQUEUE_TASK_ID/$operator-$seg.log
            printf 'TASK_DEVICE=%s 用例=%s 分段=%s\n' "$TASK_DEVICE" "$operator" "$seg"
            if [[ $seg == A* ]]; then side=A; script=board_a.py; else side=B; script=board_b.py; fi
            execute_python "$side" "$here/$script" "$operator" 5 "$seg" > "$file" 2>&1 || { tail -n 10 "$file"; exit 1; }
        done
        execute_python A "$here/collect.py" "$operator" "$TASKQUEUE_TASK_ID"
        ;;
    *) echo '用法：run.sh prepare | submit qw|k|attn | board qw|k|attn' >&2; exit 2 ;;
esac
