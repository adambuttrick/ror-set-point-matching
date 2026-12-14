#!/usr/bin/env bash
# Mount the fast model or foundation training directory at FAST_ROOT (default /fast).
# audit checks training files against validation and test splits and writes RUN/audit.json.
# fit trains the scorer and the initial reviewer. Set LABELS to reuse saved teacher scores.
# merge checks the five pairs of fold jobs. Set E5_RUN and MINE_RUN to their output directories.
# replay uses the released fit and mined rows unless FIT or MINED and MINED_SHA are set.
_CALLER_RECORDS=${RECORDS:-}
source "$(dirname "$0")/lib.sh"
: "${RUN:?choose a fresh output directory}" "${STEP:?audit, fit, merge or replay}"
[ "${FINAL_EVAL:-0}" = 0 ] && [ "${EVAL_TESTS:-0}" = 0 ] || die "training data only"
[ ! -e "$RUN" ] || die "choose a fresh RUN directory"
FAST_ROOT=${FAST_ROOT:-/fast}
MODE=${MODE:-unseen}
case "$MODE" in unseen|full) ;; *) die "MODE must be unseen or full" ;; esac
if [ -z "$_CALLER_RECORDS" ]; then
    RECORDS=/dataset/data/ror_records
fi
if [ "$MODE" = unseen ]; then
    HELD=${HELD:-/dataset/data/affiliations_unseen_institutions/held_out_records.jsonl}
else
    HELD=${HELD:-}
fi
if [ -d "$FAST_ROOT/training_data" ]; then
    TRAIN_ROOT=$FAST_ROOT/training_data
else
    TRAIN_ROOT=$FAST_ROOT
fi
AUDIT=${AUDIT:-$TRAIN_ROOT/fit/audit.json}
export FAST_ROOT TRAIN_ROOT MODE RECORDS HELD AUDIT STEP
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-12}
[ -e "$RECORDS/records.jsonl.gz" ] || [ -e "$RECORDS/records.jsonl" ] || [ -e "$RECORDS/train.jsonl" ]     || die "$RECORDS has no records.jsonl.gz, records.jsonl or train.jsonl"
if [ "$STEP" != audit ]; then need "$AUDIT"; fi
if [ "$MODE" = unseen ]; then need "$HELD"; fi
case "$STEP" in
    audit)
        DATA=${DATA:-/dataset/data}
        RET_AUDIT=$TRAIN_ROOT/retriever
        if [ ! -d "$RET_AUDIT/model" ] && [ -d "$FAST_ROOT/retriever" ]; then RET_AUDIT=$FAST_ROOT/retriever; fi
        SM_AUDIT=$TRAIN_ROOT/set_model
        if [ ! -d "$SM_AUDIT/model" ] && [ -d "$FAST_ROOT/set_model" ]; then SM_AUDIT=$FAST_ROOT/set_model; fi
        need "$DATA" "$TRAIN_ROOT/retriever_data" "$TRAIN_ROOT/set_data" "$RET_AUDIT" "$SM_AUDIT"
        describe_job
        mkdir -p "$RUN"
        run py "$CODE/jobs/strict_audit.py" --mode "$MODE" --data "$DATA" \
            --retriever-data "$TRAIN_ROOT/retriever_data" --set-data "$TRAIN_ROOT/set_data" \
            --retriever-model "$RET_AUDIT" --set-model "$SM_AUDIT" \
            --records "$RECORDS" --out "$RUN/audit.json"
        exit
        ;;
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
        run py "$CODE/jobs/institution_dataset.py" --root "$TRAIN_ROOT" --records "$RECORDS" \
            --held-file "$HELD" --audit-file "$AUDIT" --mode "$MODE" \
            --retrievers "$E5_RUN" --miners "$MINE_RUN" --out "$RUN"
        exit
        ;;
    *) die "unknown strict training step" ;;
esac

[ "$(gpus)" = 1 ] || die "use one GPU"
describe_job
setup_env
mkdir -p "$RUN"
run "$PY" "$CODE/jobs/strict_prepare.py" --step "$STEP"
if [ "$STEP" = fit ]; then
    if [ -z "${LABELS:-}" ]; then
        mkdir -p "$RUN/labels"
        RET_DIR=$FAST_ROOT/retriever
        if [ -d "$RET_DIR/model" ]; then RET_DIR=$RET_DIR/model
        elif [ -d "$TRAIN_ROOT/retriever/model" ]; then RET_DIR=$TRAIN_ROOT/retriever/model; fi
        SM_DIR=$FAST_ROOT/set_model
        if [ -d "$SM_DIR/model" ]; then SM_DIR=$SM_DIR/model
        elif [ -d "$TRAIN_ROOT/set_model/model" ]; then SM_DIR=$TRAIN_ROOT/set_model/model; fi
        teacher_args=(--records "$RECORDS" --out "$RUN/labels" --limit "${TEACHER_LIMIT:-180000}"
            --stage1 "$TRAIN_ROOT/set_data/stage1.jsonl.gz"
            --retriever "$RET_DIR" --set-model "$SM_DIR")
        if [ -n "$HELD" ]; then teacher_args+=(--held-out "$HELD"); fi
        run "$PY" "$CODE/jobs/interaction_teacher.py" "${teacher_args[@]}"
    fi
    run "$PY" "$CODE/jobs/strict_fit.py"
else
    replay_args=()
    if [ "${PRIMARY_ONLY:-0}" = 1 ]; then replay_args+=(--primary-only); fi
    if [ "${REPLAY_SCORER:-0}" = 1 ]; then replay_args+=(--replay-scorer); fi
    if [ "${CALIBRATE_REVIEWER:-0}" = 1 ]; then replay_args+=(--calibrate-reviewer); fi
    run "$PY" "$CODE/jobs/institution_replay.py" "${replay_args[@]}"
fi
