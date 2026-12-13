#!/usr/bin/env bash
# Mount the fast model at /fast. Its training_data directory contains the strict inputs.
# fit trains the scorer and the initial reviewer. Set LABELS to reuse saved teacher scores.
# merge checks the five pairs of fold jobs. Set E5_RUN and MINE_RUN to their output directories.
# replay uses the released fit and mined rows unless FIT or MINED and MINED_SHA are set.
source "$(dirname "$0")/lib.sh"
: "${RUN:?choose a fresh output directory}" "${STEP:?fit, merge or replay}"
[ "${FINAL_EVAL:-0}" = 0 ] && [ "${EVAL_TESTS:-0}" = 0 ] || die "training data only"
[ ! -e "$RUN" ] || die "choose a fresh RUN directory"
export RECORDS=/dataset/data/ror_records
export HELD=/dataset/data/affiliations_unseen_institutions/held_out_records.jsonl
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=12
need /fast/training_data/fit/audit.json "$HELD" "$RECORDS/train.jsonl"
case "$STEP" in
    fit)
        if [ -n "${LABELS:-}" ]; then need "$LABELS/manifest.json" "$LABELS/checksums.json"; fi
        ;;
    replay)
        if [ -n "${FIT:-}" ]; then need "$FIT/fit.json" "$FIT/scorer.safetensors" "$FIT/reviewer.safetensors"; fi
        if [ -n "${MINED:-}" ]; then
            : "${MINED_SHA:?use the SHA-256 of the merged manifest}"
            need "$MINED/manifest.json"
        fi
        ;;
    merge)
        need "${E5_RUN:?fold retriever outputs}" "${MINE_RUN:?fold mining outputs}"
        describe_job
        setup_env
        run "$PY" "$CODE/jobs/institution_dataset.py" --root /fast/training_data --records "$RECORDS" \
            --held-file "$HELD" --retrievers "$E5_RUN" --miners "$MINE_RUN" --out "$RUN"
        exit
        ;;
    *) die "unknown strict training step" ;;
esac

[ "$(gpus)" = 1 ] || die "use one GPU"
describe_job
setup_env
mkdir -p "$RUN"
run "$PY" "$CODE/jobs/strict_prepare.py"
if [ "$STEP" = fit ]; then
    if [ -z "${LABELS:-}" ]; then
        mkdir "$RUN/labels"
        run "$PY" "$CODE/jobs/interaction_teacher.py" --records "$RECORDS" --out "$RUN/labels" \
            --limit 180000 --held-out "$HELD"
    fi
    run "$PY" "$CODE/jobs/strict_fit.py"
else
    run "$PY" "$CODE/jobs/institution_replay.py"
fi
