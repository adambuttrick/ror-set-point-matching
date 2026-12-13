#!/usr/bin/env bash
# Check the code and the released models end to end, against the published results. GPU.
#
# The job makes the records folder of ROR v2.14 and compares it with the dataset, makes the index, then does each
# split two times: match candidates, compared with the published candidates, and match run, compared with the
# published answers and scored against the gold links. The published files are in the set model's repository, which
# submit.sh mounts at /set_model with this option:
#
#   -v hf://adambuttrick/ror-set-point-set-model-mmbert-base-mask:/set_model
#
#   RUN     the folder for the outputs (default /bucket/runs/verify). A run that stops continues there
#   SPLITS  defaults to the three tests excluded by the full-mode training run.
#           Use institution_eval for the separate strict institution holdout.
source "$(dirname "$0")/lib.sh"
here=$(dirname "$0")

RUN=${RUN:-/bucket/runs/verify}
SPLITS=${SPLITS:-affiliations/test datacite/test openalex_sample/test}
for split in $SPLITS; do
    case "$split" in
        affiliations_unseen_institutions/*) die "use institution_eval with the strict model for unseen institutions" ;;
    esac
done
PUBLISHED=${PUBLISHED:-/set_model/evaluation}
[ "$ROR_VERSION" = v2.14 ] || die "the published results use ROR v2.14"
need "$PUBLISHED"
if [ -n "${EXCLUDE_EQUAL_TO:-}" ]; then
    read -r -a excl <<< "$EXCLUDE_EQUAL_TO"
    need "${excl[@]}"
fi

describe_job
start=$SECONDS
bash "$here/ror_data.sh"
setup_env
bash "$here/index.sh"
mkdir -p "$RUN"
summary=$RUN/summary.md
: > "$summary.tmp"
for split in $SPLITS; do
    name=${split//\//_}
    gold=/dataset/data/$split.jsonl
    log "== $split"
    INPUT=$gold OUT=$RUN/$name.candidates.jsonl MODE=candidates bash "$here/match.sh"
    INPUT=$gold OUT=$RUN/$name.jsonl MODE=run bash "$here/match.sh"
    {
        echo "## $split"
        echo
        if [ -e "$PUBLISHED/candidates/$name.jsonl.gz" ]; then
            py "$CODE/jobs/check.py" candidates "$RUN/$name.candidates.jsonl" "$PUBLISHED/candidates/$name.jsonl.gz"
        else
            echo "candidates: no published file"
        fi
        echo
        py "$CODE/jobs/check.py" answers "$RUN/$name.jsonl" "$PUBLISHED/predictions/$name.jsonl"
        echo
    } >> "$summary.tmp"
    (unset SCORES; GOLD=$gold ANSWERS=$RUN/$name.jsonl REFERENCE=$PUBLISHED/predictions/$name.jsonl \
        EXCLUDE_EQUAL_TO="${EXCLUDE_EQUAL_TO:-}" bash "$here/evaluate.sh" > /dev/null)
    { cat "$RUN/$name.scores.md"; echo; } >> "$summary.tmp"
done
mv "$summary.tmp" "$summary"
cat "$summary"
log "verify: $(( SECONDS - start )) s; outputs in $RUN"
