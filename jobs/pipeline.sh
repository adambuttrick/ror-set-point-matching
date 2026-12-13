#!/usr/bin/env bash
# The whole pipeline in one job: the records folder (step 1), the index (step 2), the answers (step 3) and, with
# GOLD, the scores (step 4). GPU. A step whose output exists is skipped or continued.
#
#   INPUT, OUT, MODE, FAST, WORKERS, MATCH_ARGS   as in match.sh
#   GOLD, REFERENCE, EXCLUDE_EQUAL_TO, SCORE_ARGS   as in evaluate.sh (GOLD=$INPUT for a labeled split of the dataset)
#   ROR_VERSION, RECORDS, RETRIEVER, ...    as in lib.sh
_CALLER_RECORDS=${RECORDS:-}
source "$(dirname "$0")/lib.sh"
here=$(dirname "$0")

: "${INPUT:?set INPUT}" "${OUT:?set OUT}"
describe_job
if [ -n "${FAST:-}" ]; then
    if [ -z "$_CALLER_RECORDS" ] && [ -e /dataset/data/ror_records/train.jsonl ]; then
        RECORDS=/dataset/data/ror_records
    elif [ ! -e "$RECORDS/records.jsonl.gz" ] && [ ! -e "$RECORDS/records.jsonl" ] && [ ! -e "$RECORDS/train.jsonl" ]; then
        bash "$here/ror_data.sh"
    fi
    export RECORDS
else
    bash "$here/ror_data.sh"
    setup_env
    bash "$here/index.sh"
fi
bash "$here/match.sh"
if [ -n "${GOLD:-}" ]; then
    ANSWERS=$OUT bash "$here/evaluate.sh"
fi
