#!/usr/bin/env bash
# Check validation and time the published models. FINAL_EVAL=1 runs the test suite instead of timing.
source "$(dirname "$0")/lib.sh"
: "${RUN:?choose a fresh output directory}"
case "${FINAL_EVAL:-0}" in 0|1) ;; *) die "expected FINAL_EVAL=0 or 1" ;; esac
[ "$(gpus)" = 1 ] || die "use one GPU"
[ ! -e "$RUN" ] || die "choose a fresh RUN directory"
need /fast/manifest.json /fast/training_data/report.json
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=12 RECORDS=/dataset/data/ror_records
describe_job
setup_env
mkdir -p "$RUN"
run "$PY" "$CODE/jobs/institution_eval.py"
