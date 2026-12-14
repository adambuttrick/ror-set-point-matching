#!/usr/bin/env bash
# Step 3: match a file of strings. GPU. With several GPUs, one match process runs on each GPU (jobs/shards.py).
#
#   INPUT             JSON Lines (.jsonl or .jsonl.gz, fields id and text) or .txt (one string on each line), for
#                     example /dataset/data/affiliations/test.jsonl or a file in the bucket
#   OUT               the answers (JSON Lines, not gzip), for example /bucket/runs/<name>/answers.jsonl
#   MODE              run (default), candidates or answer (INPUT then holds candidate rows)
#   FAST              path to the fast model folder, for example /fast. Use with MODE=run only.
#   FAST_CACHE        optional path for the pre-projected fast index cache (auto-prewarmed on multi-GPU FAST)
#   ALLOW_NEW_RECORDS set to 1 to forward --allow-new-records to match --fast
#   PARTITION         sharding mode for jobs/shards.py: hash (default) or contiguous
#   PROCS_PER_GPU     match processes to run on each GPU (default: 1; >1 shards via jobs/shards.py)
#   WORKERS           processes for the lexical index per match process (default: vCPUs per process - 1)
#   MATCH_ARGS        more options of match, for example "--text-field affiliation --chunk-size 50000"
#   RECORDS, RETRIEVER, SET_MODEL, VECTORS as in lib.sh
#
# The run always uses --resume: when a job stops, the same job again (or hf jobs run --attempts) continues OUT.
_CALLER_RECORDS=${RECORDS:-}
source "$(dirname "$0")/lib.sh"

: "${INPUT:?set INPUT}" "${OUT:?set OUT}"
MODE=${MODE:-run}
PROCS_PER_GPU=${PROCS_PER_GPU:-1}
[[ $PROCS_PER_GPU =~ ^[1-9][0-9]*$ ]] || die "PROCS_PER_GPU must be a positive integer (got $PROCS_PER_GPU)"
n_gpus=$(gpus)
if [ "$PROCS_PER_GPU" -gt 1 ] && [ "$n_gpus" -lt 1 ]; then
    die "PROCS_PER_GPU=$PROCS_PER_GPU requires at least 1 GPU"
fi
[ "$n_gpus" -gt 0 ] || log "warning: no GPU; the set model runs on the CPU, about 1 second for each string"
total_procs=$(( (n_gpus > 0 ? n_gpus : 1) * PROCS_PER_GPU ))
per_proc=$(( $(cpus) / total_procs ))
WORKERS=${WORKERS:-$(( per_proc > 1 ? per_proc - 1 : 1 ))}

if [ -n "${FAST:-}" ]; then
    [ "$MODE" = run ] || die "FAST needs MODE=run"
    if [ -z "$_CALLER_RECORDS" ] && [ -e /dataset/data/ror_records/train.jsonl ]; then
        RECORDS=/dataset/data/ror_records
    fi
    need "$FAST/manifest.json"
    [ -e "$RECORDS/records.jsonl.gz" ] || [ -e "$RECORDS/records.jsonl" ] || [ -e "$RECORDS/train.jsonl" ]         || die "$RECORDS has no records.jsonl.gz, records.jsonl or train.jsonl"
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
    export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$(( per_proc > 4 ? (per_proc / 3 > 8 ? 8 : per_proc / 3) : 1 ))}
else
    need "$RECORDS/manifest.json"
fi
[[ $OUT != *.gz ]] || die "OUT must not be gzip (match --resume)"

describe_job
need "$INPUT"
args=("$MODE" --records "$RECORDS" --workers "$WORKERS")
if [ -n "${FAST:-}" ]; then
    args+=(--fast "$FAST")
    if [ "${ALLOW_NEW_RECORDS:-0}" = 1 ]; then args+=(--allow-new-records); fi
else
    if [ "$MODE" != answer ]; then args+=(--retriever "$RETRIEVER" --record-vectors "$VECTORS"); fi
    if [ "$MODE" != candidates ]; then args+=(--set-model "$SET_MODEL"); fi
fi
extra=()
if [ -n "${MATCH_ARGS:-}" ]; then read -r -a extra <<< "$MATCH_ARGS"; fi
if [ "${#extra[@]}" -gt 0 ]; then args+=("${extra[@]}"); fi

fast_cache_arg=${FAST_CACHE:-}
prewarm_quantize=0
prewarm_allow=${ALLOW_NEW_RECORDS:-0}
has_fast_cache_flag=0
for (( i=0; i<${#extra[@]}; i++ )); do
    case "${extra[i]}" in
        --fast-cache)
            has_fast_cache_flag=1
            if (( i + 1 < ${#extra[@]} )); then fast_cache_arg=${extra[i+1]}; fi
            ;;
        --fast-cache=*)
            has_fast_cache_flag=1
            fast_cache_arg=${extra[i]#--fast-cache=}
            ;;
        --quantize-index) prewarm_quantize=1 ;;
        --allow-new-records) prewarm_allow=1 ;;
    esac
done

setup_env
mkdir -p "$(dirname "$OUT")"
start=$SECONDS
if [ "$n_gpus" -gt 1 ] || [ "$PROCS_PER_GPU" -gt 1 ]; then
    if [ -n "${FAST:-}" ]; then
        if [ "$has_fast_cache_flag" = 0 ]; then
            fast_cache_arg=${fast_cache_arg:-$WORK/fast_index.safetensors}
            args+=(--fast-cache "$fast_cache_arg")
        fi
        if [ -n "$fast_cache_arg" ] && [ ! -s "$OUT" ]; then
            mkdir -p "$(dirname "$fast_cache_arg")"
            first_gpu=$(awk -F',' '{gsub(/^[[:space:]]+|[[:space:]]+$/,"",$1); print ($1=="" ? "0" : $1)}' <<< "${CUDA_VISIBLE_DEVICES:-0}")
            run env CUDA_VISIBLE_DEVICES="$first_gpu" "$PY" -c '
import sys
from ror_set_point.inference.fast import ensure_fast_cache
records, model, cache, allow, quant = sys.argv[1:6]
ensure_fast_cache(records, model, cache, allow_new_records=allow == "1", quantize_index=quant == "1")
' "$RECORDS" "$FAST" "$fast_cache_arg" "$prewarm_allow" "$prewarm_quantize"
        fi
    elif [ "$MODE" != answer ]; then
        # Without a valid index, each process would encode the records and write the same file. Check it once first.
        mkdir -p "$(dirname "$VECTORS")"
        run "$PY" -m ror_set_point.inference.retriever --model "$RETRIEVER" --records "$RECORDS"             --record-vectors "$VECTORS"
    fi
    run "$PY" "$CODE/jobs/shards.py" --gpus "$n_gpus" --procs-per-gpu "$PROCS_PER_GPU" \
        --partition "${PARTITION:-hash}" \
        --input "$INPUT" --out "$OUT" --work "$WORK/parts" --python "$PY" -- "${args[@]}"
else
    [ ! -e "$OUT.parts/plan.json" ] || die "$OUT.parts/plan.json exists from a sharded run; resume with the original GPU count and PROCS_PER_GPU, or remove $OUT.parts"
    if [ -n "${FAST:-}" ]; then
        if [ "$has_fast_cache_flag" = 0 ] && [ -n "$fast_cache_arg" ]; then
            mkdir -p "$(dirname "$fast_cache_arg")"
            args+=(--fast-cache "$fast_cache_arg")
        fi
    else
        mkdir -p "$(dirname "$VECTORS")"
    fi
    run "$PY" -m ror_set_point.inference.match "${args[@]}" --input "$INPUT" --out "$OUT" --resume
fi
log "$OUT: $(wc -l < "$OUT") rows, $(( SECONDS - start )) s with loading"
