#!/usr/bin/env bash
# One independently initialized training-only miner per institution fold.
_CALLER_RECORDS=${RECORDS:-}
source "$(dirname "$0")/lib.sh"
: "${RUN:?choose a fresh output directory}" "${SHARD:?fold index}" "${STEP:?e5 or mine}"
[ "${FINAL_EVAL:-0}" = 0 ] && [ "${EVAL_TESTS:-0}" = 0 ] || die "training data only"
[ "${SHARDS:-5}" = 5 ] && [[ "$SHARD" =~ ^[0-4]$ ]] || die "expected five institution folds"
[ "$(gpus)" = 1 ] || die "use one GPU per fold"
# Read only the audited training rows. Each fold starts from the two base encoders.
FAST_ROOT=${FAST_ROOT:-/fast}
MODE=${MODE:-unseen}
case "$MODE" in unseen|full) ;; *) die "MODE must be unseen or full" ;; esac
if [ -z "${FOUNDATION:-}" ]; then
    if [ -d "$FAST_ROOT/training_data" ]; then FOUNDATION=$FAST_ROOT/training_data; else FOUNDATION=$FAST_ROOT; fi
fi
export MODE FOUNDATION
export AUDIT=${AUDIT:-$FOUNDATION/fit/audit.json}
if [ "$MODE" = unseen ]; then
    HELD=${HELD:-/dataset/data/affiliations_unseen_institutions/held_out_records.jsonl}
else
    HELD=${HELD:-}
fi
export HELD
if [ -z "$_CALLER_RECORDS" ]; then
    RECORDS=/dataset/data/ror_records
fi
export RECORDS
export FOLD_OUT=$RUN/fold-$SHARD
case "$STEP" in
    e5) ;;
    mine) need "${E5_RUN:?fold retriever directory}/fold-$SHARD/manifest.json" ;;
    *) die "unknown training stage" ;;
esac
[ -e "$RECORDS/records.jsonl.gz" ] || [ -e "$RECORDS/records.jsonl" ] || [ -e "$RECORDS/train.jsonl" ]     || die "$RECORDS has no records.jsonl.gz, records.jsonl or train.jsonl"
need "$AUDIT" "$FOUNDATION/retriever_data/train.jsonl.gz"     "$FOUNDATION/set_data/stage1.jsonl.gz" "$FOUNDATION/set_data/stage2.jsonl.gz"
if [ "$MODE" = unseen ]; then need "$HELD"; fi
[ ! -e "$FOLD_OUT" ] || die "choose a fresh fold output"
describe_job
setup_env
mkdir -p "$FOLD_OUT"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-12}
run "$PY" "$CODE/jobs/institution_crossfit.py"
