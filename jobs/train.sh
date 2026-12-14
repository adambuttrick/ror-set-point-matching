#!/usr/bin/env bash
# Train the retriever and set model end to end, and score the validation splits. GPU (1x H200 recommended).
#
#   MODE            unseen (default: --held-out + --strict on affiliations_unseen_institutions),
#                   full (all labeled institutions, no --held-out), or
#                   smoke (runs pytest and a 200-row end-to-end smoke test of all stages)
#   OUT             output folder on the bucket (default /bucket/runs/train-$MODE)
#   RUN_TESTS       1 (default) to run pytest before training; 0 to skip
#   EVAL_TESTS      0 (default: keep test splits untouched during training/validation); set 1 only for the final
#                   one-shot test split evaluation after validation is frozen
#   WORKERS         lexical index processes (default: cgroup vCPUs - 1)
#   DATASET_DIR     dataset data folder (default /dataset/data)
#   TRAIN_RECORDS   records folder used for training (default $DATASET_DIR/ror_records)
#   RETRIEVER_BASE  retriever base model (default intfloat/multilingual-e5-base)
#   RETRIEVER_REV   retriever base revision (default d128750597153bb5987e10b1c3493a34e5a4502a)
#   SET_BASE        set-model base model (default jhu-clsp/mmBERT-base)
#   SET_REV         set-model base revision (default c5955035435e2bf121cde7f3c8863ef52ff35d82)
#
# Each completed stage is copied to $OUT with its manifest/summary copied last, so a restarted job skips done stages.
source "$(dirname "$0")/lib.sh"

MODE=${MODE:-unseen}
OUT=${OUT:-/bucket/runs/train-$MODE}
RUN_TESTS=${RUN_TESTS:-1}
EVAL_TESTS=${EVAL_TESTS:-0}
DATASET_DIR=${DATASET_DIR:-/dataset/data}
TRAIN_RECORDS=${TRAIN_RECORDS:-$DATASET_DIR/ror_records}
RETRIEVER_BASE=${RETRIEVER_BASE:-intfloat/multilingual-e5-base}
RETRIEVER_REV=${RETRIEVER_REV:-d128750597153bb5987e10b1c3493a34e5a4502a}
SET_BASE=${SET_BASE:-jhu-clsp/mmBERT-base}
SET_REV=${SET_REV:-c5955035435e2bf121cde7f3c8863ef52ff35d82}
WORKERS=${WORKERS:-$(( $(cpus) > 1 ? $(cpus) - 1 : 1 ))}

case "$MODE" in
    unseen|full|smoke) ;;
    *) die "MODE must be unseen, full or smoke (got $MODE)" ;;
esac

U=$DATASET_DIR/affiliations_unseen_institutions
if [ "$MODE" = full ]; then
    # affiliations_unseen_institutions/test.jsonl is carved out of affiliations/train + openalex_sample/train,
    # and MODE=full is never evaluated on affiliations_unseen_institutions.
    TEST_SPLITS=(
        "$DATASET_DIR/affiliations/test.jsonl"
        "$DATASET_DIR/datacite/test.jsonl"
        "$DATASET_DIR/openalex_sample/test.jsonl"
    )
else
    TEST_SPLITS=(
        "$U/test.jsonl"
        "$DATASET_DIR/affiliations/test.jsonl"
        "$DATASET_DIR/datacite/test.jsonl"
        "$DATASET_DIR/openalex_sample/test.jsonl"
    )
fi
need "$TRAIN_RECORDS" "$DATASET_DIR/teacher_judgments/train.jsonl" "$DATASET_DIR/synthetic_non_latin/train.jsonl" \
    "$DATASET_DIR/affiliations/validation.jsonl" "$U/train.jsonl" "$U/validation.jsonl" "$U/held_out_records.jsonl" \
    "${TEST_SPLITS[@]}"
if [ "$MODE" = full ]; then
    need "$DATASET_DIR/affiliations/train.jsonl" "$DATASET_DIR/openalex_sample/train.jsonl"
fi

describe_job
log "MODE=$MODE OUT=$OUT WORKERS=$WORKERS RUN_TESTS=$RUN_TESTS EVAL_TESTS=$EVAL_TESTS"
WITH_DEV=$RUN_TESTS setup_env
mkdir -p "$OUT"

if [ "$RUN_TESTS" = 1 ]; then
    log "== pre-flight pytest"
    (cd "$WORK/code" && run "$PY" -m pytest -v)
fi

copy_dir() {  # SRC_DIR DST_DIR SENTINEL_FILE
    local src=$1 dst=$2 sentinel=$3 base
    mkdir -p "$dst"
    rm -f "$dst/$sentinel"
    for f in "$src"/*; do
        base=$(basename "$f")
        [ "$base" = "$sentinel" ] && continue
        rm -rf "$dst/$base"
        cp -r "$f" "$dst"/
    done
    cp "$src/$sentinel" "$dst/$sentinel"
}

if [ "$MODE" = smoke ]; then
    log "== smoke test: 200-row slice end to end"
    S=$WORK/smoke
    rm -rf "$S"
    mkdir -p "$S/data"
    head -n 200 "$DATASET_DIR/teacher_judgments/train.jsonl" > "$S/data/teacher.jsonl"
    head -n 200 "$U/train.jsonl" > "$S/data/labelled.jsonl"
    head -n 200 "$DATASET_DIR/synthetic_non_latin/train.jsonl" > "$S/data/synthetic.jsonl"
    head -n 60 "$U/validation.jsonl" > "$S/data/unseen_val.jsonl"
    head -n 60 "$DATASET_DIR/affiliations/validation.jsonl" > "$S/data/aff_val.jsonl"

    run "$PY" -m ror_set_point.training.retriever.build --records "$TRAIN_RECORDS" --workers "$WORKERS" \
        --teacher "$S/data/teacher.jsonl" --labelled "$S/data/labelled.jsonl" \
        --held-out "$U/held_out_records.jsonl" --strict \
        --eval unseen_validation "$S/data/unseen_val.jsonl" \
        --eval affiliations_validation "$S/data/aff_val.jsonl" \
        --exclude-texts "${TEST_SPLITS[@]}" --out "$S/ret_data_1" -v
    run "$PY" -m ror_set_point.training.retriever.train --data "$S/ret_data_1" --out "$S/ret_1" \
        --base "$RETRIEVER_BASE" --base-revision "$RETRIEVER_REV" --steps 5 --k 0 --log-every 5 \
        --no-gradient-checkpointing
    run "$PY" -m ror_set_point.inference.retriever --model "$S/ret_1/model" --records "$TRAIN_RECORDS" \
        --queries "$S/data/synthetic.jsonl" --key-field line --positives-field ror_ids \
        --k 64 --out "$S/synth_top64.jsonl.gz"
    run "$PY" -m ror_set_point.training.retriever.mine --synthetic "$S/data/synthetic.jsonl" \
        --records "$TRAIN_RECORDS" --search "$S/synth_top64.jsonl.gz" --out "$S/mined.jsonl.gz" -v
    run "$PY" -m ror_set_point.training.retriever.build --records "$TRAIN_RECORDS" --workers "$WORKERS" \
        --teacher "$S/data/teacher.jsonl" --labelled "$S/data/labelled.jsonl" \
        --held-out "$U/held_out_records.jsonl" --strict \
        --eval unseen_validation "$S/data/unseen_val.jsonl" \
        --eval affiliations_validation "$S/data/aff_val.jsonl" \
        --exclude-texts "${TEST_SPLITS[@]}" \
        --synthetic "$S/data/synthetic.jsonl" --synthetic-negatives "$S/mined.jsonl.gz" \
        --out "$S/ret_data" -v
    run "$PY" -m ror_set_point.training.retriever.train --data "$S/ret_data" --out "$S/ret" \
        --base "$RETRIEVER_BASE" --base-revision "$RETRIEVER_REV" --steps 5 --log-every 5 \
        --no-gradient-checkpointing
    run "$PY" -m ror_set_point.training.set_model.build --records "$TRAIN_RECORDS" \
        --retrieved "$S/ret/topk.jsonl.gz" --teacher "$S/data/teacher.jsonl" \
        --labelled "$S/data/labelled.jsonl" --synthetic "$S/data/synthetic.jsonl" \
        --held-out "$U/held_out_records.jsonl" --strict --mask-mentions --workers "$WORKERS" \
        --eval unseen_validation "$S/data/unseen_val.jsonl" \
        --eval affiliations_validation "$S/data/aff_val.jsonl" \
        --exclude-texts "${TEST_SPLITS[@]}" --out "$S/set_data" -v
    run "$PY" -m ror_set_point.training.set_model.train --data "$S/set_data" --out "$S/set_model" \
        --base "$SET_BASE" --base-revision "$SET_REV" --steps1 10 --log-every 5
    run "$PY" -m ror_set_point.evaluation.score --gold "$S/data/unseen_val.jsonl" --records "$TRAIN_RECORDS" \
        --train "$S/set_data/stage1.jsonl.gz" "$S/set_data/stage2.jsonl.gz" \
        --system smoke "$S/set_model/predictions/unseen_validation.jsonl" --bootstrap 100
    cp "$S/set_model/calibration.json" "$OUT/smoke_calibration.json"
    cp "$S/set_model/summary.json" "$OUT/smoke_summary.json"
    log "smoke test passed"
    exit 0
fi

# Configure splits and flags for unseen vs full mode
if [ "$MODE" = unseen ]; then
    LABELLED=("$U/train.jsonl")
    HELD_ARGS=(--held-out "$U/held_out_records.jsonl" --strict)
    EVAL_ARGS=(
        --eval unseen_validation "$U/validation.jsonl"
        --eval affiliations_validation "$DATASET_DIR/affiliations/validation.jsonl"
    )
else
    LABELLED=("$DATASET_DIR/affiliations/train.jsonl" "$DATASET_DIR/openalex_sample/train.jsonl")
    HELD_ARGS=()
    EVAL_ARGS=(--eval affiliations_validation "$DATASET_DIR/affiliations/validation.jsonl")
fi

# Stage 1: first retriever (no synthetic strings)
if [ ! -e "$OUT/retriever_first/summary.json" ]; then
    log "== retriever_first"
    rm -rf "$WORK/retriever_data_first" "$WORK/retriever_first"
    run "$PY" -m ror_set_point.training.retriever.build --records "$TRAIN_RECORDS" --workers "$WORKERS" \
        --teacher "$DATASET_DIR/teacher_judgments/train.jsonl" --labelled "${LABELLED[@]}" \
        ${HELD_ARGS[@]+"${HELD_ARGS[@]}"} "${EVAL_ARGS[@]}" --exclude-texts "${TEST_SPLITS[@]}" \
        --out "$WORK/retriever_data_first" -v
    run "$PY" -m ror_set_point.training.retriever.train --data "$WORK/retriever_data_first" \
        --out "$WORK/retriever_first" --base "$RETRIEVER_BASE" --base-revision "$RETRIEVER_REV" \
        --k 0 --no-gradient-checkpointing
    copy_dir "$WORK/retriever_first" "$OUT/retriever_first" summary.json
else
    log "== retriever_first exists: skip"
fi

# Stage 2: mine synthetic hard negatives
if [ ! -e "$OUT/mined.jsonl.gz" ]; then
    log "== mine synthetic negatives"
    rm -f "$WORK/synthetic_top64.jsonl.gz" "$WORK/mined.jsonl.gz"
    run "$PY" -m ror_set_point.inference.retriever --model "$OUT/retriever_first/model" \
        --records "$TRAIN_RECORDS" --queries "$DATASET_DIR/synthetic_non_latin/train.jsonl" \
        --key-field line --positives-field ror_ids --k 64 --out "$WORK/synthetic_top64.jsonl.gz"
    run "$PY" -m ror_set_point.training.retriever.mine --synthetic "$DATASET_DIR/synthetic_non_latin/train.jsonl" \
        --records "$TRAIN_RECORDS" --search "$WORK/synthetic_top64.jsonl.gz" --out "$WORK/mined.jsonl.gz" -v
    cp "$WORK/mined.jsonl.gz" "$OUT/mined.jsonl.gz.tmp"
    mv "$OUT/mined.jsonl.gz.tmp" "$OUT/mined.jsonl.gz"
else
    log "== mined.jsonl.gz exists: skip"
fi

# Stage 3: final retriever + topk search
if [ ! -e "$OUT/retriever/summary.json" ]; then
    log "== retriever"
    rm -rf "$WORK/retriever_data" "$WORK/retriever"
    run "$PY" -m ror_set_point.training.retriever.build --records "$TRAIN_RECORDS" --workers "$WORKERS" \
        --teacher "$DATASET_DIR/teacher_judgments/train.jsonl" --labelled "${LABELLED[@]}" \
        ${HELD_ARGS[@]+"${HELD_ARGS[@]}"} "${EVAL_ARGS[@]}" --exclude-texts "${TEST_SPLITS[@]}" \
        --synthetic "$DATASET_DIR/synthetic_non_latin/train.jsonl" --synthetic-negatives "$OUT/mined.jsonl.gz" \
        --out "$WORK/retriever_data" -v
    run "$PY" -m ror_set_point.training.retriever.train --data "$WORK/retriever_data" \
        --out "$WORK/retriever" --base "$RETRIEVER_BASE" --base-revision "$RETRIEVER_REV" \
        --no-gradient-checkpointing
    copy_dir "$WORK/retriever_data" "$OUT/retriever_data" manifest.json
    copy_dir "$WORK/retriever" "$OUT/retriever" summary.json
else
    log "== retriever exists: skip"
fi

# Stage 4: set model data
if [ ! -e "$OUT/set_data/manifest.json" ]; then
    log "== set_data"
    rm -rf "$WORK/set_data"
    run "$PY" -m ror_set_point.training.set_model.build --records "$TRAIN_RECORDS" \
        --retrieved "$OUT/retriever/topk.jsonl.gz" --teacher "$DATASET_DIR/teacher_judgments/train.jsonl" \
        --labelled "${LABELLED[@]}" --synthetic "$DATASET_DIR/synthetic_non_latin/train.jsonl" \
        ${HELD_ARGS[@]+"${HELD_ARGS[@]}"} "${EVAL_ARGS[@]}" --exclude-texts "${TEST_SPLITS[@]}" \
        --mask-mentions --workers "$WORKERS" --out "$WORK/set_data" -v
    copy_dir "$WORK/set_data" "$OUT/set_data" manifest.json
else
    log "== set_data exists: skip"
fi

# Stage 5: set model training + OOF calibration + validation predictions
if [ ! -e "$OUT/set_model/summary.json" ]; then
    log "== set_model"
    rm -rf "$WORK/set_model"
    run "$PY" -m ror_set_point.training.set_model.train --data "$OUT/set_data" --out "$WORK/set_model" \
        --base "$SET_BASE" --base-revision "$SET_REV"
    copy_dir "$WORK/set_model" "$OUT/set_model" summary.json
else
    log "== set_model exists: skip"
fi

# Stage 6: validation evaluation (always runs; fast CPU scoring)
log "== validation scores"
{
    echo "# Validation results ($MODE)"
    echo
    echo "## Calibration"
    echo '```json'
    cat "$OUT/set_model/calibration.json"
    echo
    echo '```'
    echo
    echo "## affiliations validation"
    echo
    "$PY" -m ror_set_point.evaluation.score --gold "$DATASET_DIR/affiliations/validation.jsonl" \
        --records "$TRAIN_RECORDS" \
        --train "$OUT/set_data/stage1.jsonl.gz" "$OUT/set_data/stage2.jsonl.gz" \
        --group-field source --bootstrap 2000 \
        --system "$MODE" "$OUT/set_model/predictions/affiliations_validation.jsonl"
    echo
    if [ "$MODE" = unseen ]; then
        rm -rf "$WORK/groups"
        "$PY" -m ror_set_point.evaluation.groups --held-out "$U/held_out_records.jsonl" \
            --synthetic "$DATASET_DIR/synthetic_non_latin/train.jsonl" --out "$WORK/groups"
        echo "## affiliations_unseen_institutions validation"
        echo
        "$PY" -m ror_set_point.evaluation.score --gold "$U/validation.jsonl" \
            --records "$TRAIN_RECORDS" \
            --train "$OUT/set_data/stage1.jsonl.gz" "$OUT/set_data/stage2.jsonl.gz" \
            --record-group held_out "$WORK/groups/held_out.txt" \
            --watch https://ror.org/02feahw73 --bootstrap 2000 \
            --system "$MODE" "$OUT/set_model/predictions/unseen_validation.jsonl"
        echo
        echo "## Candidate recall (unseen_validation)"
        echo
        "$PY" -m ror_set_point.evaluation.recall --gold "$U/validation.jsonl" \
            --records "$TRAIN_RECORDS" \
            --train "$OUT/set_data/stage1.jsonl.gz" "$OUT/set_data/stage2.jsonl.gz" \
            --record-group held_out "$WORK/groups/held_out.txt" \
            --candidates retriever "$OUT/retriever/topk.jsonl.gz" --set unseen_validation \
            --lexical --workers "$WORKERS"
        echo
        echo "## Error classes (unseen_validation)"
        echo
        "$PY" -m ror_set_point.evaluation.errors --gold "$U/validation.jsonl" \
            --records "$TRAIN_RECORDS" \
            --train "$OUT/set_data/stage1.jsonl.gz" "$OUT/set_data/stage2.jsonl.gz" \
            --watch https://ror.org/02feahw73 \
            --system "$MODE" "$OUT/set_model/predictions/unseen_validation.jsonl" \
            "$OUT/set_data/eval.jsonl.gz" --set unseen_validation
    fi
} > "$WORK/validation.md"
cp "$WORK/validation.md" "$OUT/validation.md"
cat "$OUT/validation.md"

# Stage 7 (opt-in only): one-shot test split evaluation via match run
if [ "$EVAL_TESTS" = 1 ]; then
    log "== final test split evaluation (EVAL_TESTS=1)"
    mkdir -p "$OUT/test_predictions"
    VEC=$WORK/record_vectors.pt
    if [ "$MODE" = unseen ]; then
        SPLITS=("affiliations_unseen_institutions/test" "affiliations/test" "datacite/test" "openalex_sample/test")
    else
        SPLITS=("affiliations/test" "datacite/test" "openalex_sample/test")
    fi
    {
        echo "# Test split results ($MODE)"
        echo
        for split in "${SPLITS[@]}"; do
            name=${split//\//_}
            name=${name/affiliations_unseen_institutions/unseen}
            gold=$DATASET_DIR/$split.jsonl
            pred=$OUT/test_predictions/$name.jsonl
            if [ ! -e "$pred" ]; then
                run "$PY" -m ror_set_point.inference.match run --input "$gold" --records "$TRAIN_RECORDS" \
                    --retriever "$OUT/retriever/model" --set-model "$OUT/set_model/model" \
                    --record-vectors "$VEC" --workers "$WORKERS" --out "$WORK/$name.jsonl"
                cp "$WORK/$name.jsonl" "$pred.tmp" && mv "$pred.tmp" "$pred"
            fi
            extra=()
            if [ "$name" = affiliations_test ]; then extra+=(--group-field source); fi
            if [ "$name" = unseen_test ]; then
                rm -rf "$WORK/groups"
                "$PY" -m ror_set_point.evaluation.groups --held-out "$U/held_out_records.jsonl" \
                    --synthetic "$DATASET_DIR/synthetic_non_latin/train.jsonl" --out "$WORK/groups"
                extra+=(--record-group held_out "$WORK/groups/held_out.txt")
            fi
            echo "## $split"
            echo
            "$PY" -m ror_set_point.evaluation.score --gold "$gold" --records "$TRAIN_RECORDS" \
                --train "$OUT/set_data/stage1.jsonl.gz" "$OUT/set_data/stage2.jsonl.gz" \
                --bootstrap 2000 ${extra[@]+"${extra[@]}"} --system "$MODE" "$pred"
            echo
        done
    } > "$WORK/test_scores.md"
    cp "$WORK/test_scores.md" "$OUT/test_scores.md"
    cat "$OUT/test_scores.md"
fi
log "train ($MODE) finished; outputs in $OUT"
