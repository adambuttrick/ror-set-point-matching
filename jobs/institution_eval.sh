#!/usr/bin/env bash
# Check validation and time the published models. FINAL_EVAL=1 runs the test suite instead of timing.
_CALLER_RECORDS=${RECORDS:-}
source "$(dirname "$0")/lib.sh"
: "${RUN:?choose a fresh output directory}"
case "${FINAL_EVAL:-0}" in 0|1) ;; *) die "expected FINAL_EVAL=0 or 1" ;; esac
[ "$(gpus)" = 1 ] || die "use one GPU"
[ ! -e "$RUN" ] || die "choose a fresh RUN directory"
FAST_ROOT=${FAST_ROOT:-/fast}
if [ -z "$_CALLER_RECORDS" ]; then
    RECORDS=/dataset/data/ror_records
fi
need "$FAST_ROOT/manifest.json" "$FAST_ROOT/training_data/report.json"
export FAST_ROOT RECORDS OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-12}
describe_job
setup_env
mkdir -p "$RUN"
run "$PY" "$CODE/jobs/institution_eval.py"
