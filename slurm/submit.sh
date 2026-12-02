#!/bin/bash
# Noninteractive entry point for the OPSD ablation on a Slurm cluster.
#
#   slurm/submit.sh submit  --account def-x [--config configs/qwen3_4b.yaml] [--pipeline full]
#   slurm/submit.sh status  --run-dir runs/qwen3_4b
#   slurm/submit.sh logs    --run-dir runs/qwen3_4b [--lines 80]
#   slurm/submit.sh results --run-dir runs/qwen3_4b
#
# Run with --help for every option.
set -Eeuo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SBATCH=${SBATCH_BIN:-sbatch}
SQUEUE=${SQUEUE_BIN:-squeue}
SACCT=${SACCT_BIN:-sacct}

usage() {
    cat <<'EOF'
Usage: slurm/submit.sh <command> [options]

Commands
  submit     claim a fresh run directory and submit jobs
  status     report the state of every job recorded in a run's receipt
  logs       tail the newest log of every job in a run
  results    print a run's summary table

submit options
  --account ACCT        Slurm account (required; never guessed), e.g. def-denilson
  --config PATH         config file (default: configs/qwen3_4b.yaml)
  --pipeline NAME       smoke | full | train | eval   (default: full)
                          smoke : 1 GPU-slice pilot of every stage on a few problems
                          full  : rewrite -> 15-task training array -> eval, chained with afterok
                          train : training array only, into an existing --run-dir
                          eval  : evaluation only, on an existing --run-dir
  --run-dir DIR         existing run directory (required for train/eval; not allowed for smoke/full)
  --array SPEC          training array indices (default: 0-14 = 5 cells x 3 seeds)
  --resume              train: continue each task from <run>/<cell>_seed<k>/state
  --override KEY=VALUE  config override; repeatable (no spaces in values)
  --project-dir DIR     repo root (default: this script's parent)
  --dry-run             print the sbatch commands instead of submitting

status/logs/results options
  --run-dir DIR         run directory (required)
  --lines N             logs: lines per log (default 60)
EOF
}

die() { echo "error: $*" >&2; exit 2; }
nonempty() { [[ -n "${2:-}" ]] || die "$1 needs a non-empty value"; }
utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }

[[ $# -ge 1 ]] || { usage; exit 2; }
CMD=$1; shift
case "$CMD" in -h|--help) usage; exit 0 ;; submit|status|logs|results) ;; *) usage; die "unknown command '$CMD'" ;; esac

ACCOUNT="" CONFIG="configs/qwen3_4b.yaml" PIPELINE="full" RUN_DIR="" ARRAY="0-14" RESUME=0 DRY=0 LINES=60
OVERRIDES=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --account) nonempty "$1" "${2:-}"; ACCOUNT=$2; shift 2 ;;
        --config) nonempty "$1" "${2:-}"; CONFIG=$2; shift 2 ;;
        --pipeline) nonempty "$1" "${2:-}"; PIPELINE=$2; shift 2 ;;
        --run-dir) nonempty "$1" "${2:-}"; RUN_DIR=${2%/}; shift 2 ;;
        --array) nonempty "$1" "${2:-}"; ARRAY=$2; shift 2 ;;
        --resume) RESUME=1; shift ;;
        --override) nonempty "$1" "${2:-}"; [[ "$2" == *=* && "$2" != *[\ ,]* ]] || die "--override wants KEY=VALUE without spaces or commas"
                    OVERRIDES+=("$2"); shift 2 ;;
        --project-dir) nonempty "$1" "${2:-}"; ROOT=$(cd "$2" && pwd); shift 2 ;;
        --lines) nonempty "$1" "${2:-}"; [[ "$2" =~ ^[0-9]+$ ]] || die "--lines wants a number"; LINES=$2; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        *) die "unknown option '$1' (see --help)" ;;
    esac
done
cd "$ROOT"

# ---------------------------------------------------------------- status / logs / results
job_ids() { [[ -f "$RUN_DIR/receipt.tsv" ]] || die "no receipt at $RUN_DIR/receipt.tsv"; awk -F'\t' 'NR>1 {print $2"\t"$3}' "$RUN_DIR/receipt.tsv"; }

if [[ "$CMD" != submit ]]; then
    [[ -n "$RUN_DIR" ]] || die "--run-dir is required"
    [[ -d "$RUN_DIR" ]] || die "run directory '$RUN_DIR' not found"
    case "$CMD" in
    status)
        worst=0
        while IFS=$'\t' read -r stage jid; do
            q=$(timeout 60 "$SQUEUE" -h --job "$jid" -o "%i %T %r" 2>/dev/null || true)
            a=$(timeout 60 "$SACCT" -n -P -X -j "$jid" -o JobID,State,ExitCode,Elapsed 2>/dev/null || true)
            if [[ -z "$q$a" ]]; then
                echo "$stage $jid UNKNOWN: no squeue/sacct record. Check: sacct -j $jid; squeue --job $jid. Do NOT resubmit blindly."
                worst=3; continue
            fi
            [[ -n "$q" ]] && echo "$stage $jid squeue:" && sed 's/^/    /' <<< "$q"
            [[ -n "$a" ]] && echo "$stage $jid sacct (JobID|State|ExitCode|Elapsed):" && sed 's/^/    /' <<< "$a"
            if grep -qE '\|(FAILED|TIMEOUT|OUT_OF_MEMORY|CANCELLED|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE|REVOKED)' <<< "$a" \
               || grep -qE '\|COMPLETED\|[1-9]' <<< "$a"; then worst=1; fi
            if grep -q 'DependencyNeverSatisfied' <<< "$q"; then
                echo "    $stage $jid can never start (a dependency failed): scancel $jid, fix the dependency, resubmit this stage"
                worst=1
            fi
        done < <(job_ids)
        echo "status files:"; ls -1 "$RUN_DIR/status" 2>/dev/null | grep -vE '\.(modules|pip-freeze\.txt)$' | sed 's/^/    /' || true
        exit "$worst" ;;
    logs)
        while IFS=$'\t' read -r stage jid; do
            for f in logs/*-"$jid"*.out logs/*-"$jid"*.err; do [[ -f "$f" ]] || continue; echo "==== $f"; tail -n "$LINES" "$f"; done
        done < <(job_ids) ;;
    results)
        ls -1 "$RUN_DIR"/summary_*.md >/dev/null 2>&1 || die "no summary yet in $RUN_DIR"
        for f in "$RUN_DIR"/summary_*.md; do echo "==== $f"; cat "$f"; done ;;
    esac
    exit 0
fi

# ---------------------------------------------------------------- submit
[[ -n "$ACCOUNT" ]] || die "--account is required (e.g. --account def-yoursupervisor)"
[[ "$ACCOUNT" =~ ^[A-Za-z0-9_-]+$ ]] || die "invalid account '$ACCOUNT'"
[[ -f "$CONFIG" ]] || die "config '$CONFIG' not found"
case "$PIPELINE" in smoke|full|train|eval) ;; *) die "--pipeline must be smoke|full|train|eval" ;; esac
[[ "$ARRAY" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*(%[0-9]+)?$ ]] || die "invalid --array '$ARRAY' (e.g. 0-14, 2,3,7, 0-4%2)"
IFS=, read -r -a _ranges <<< "${ARRAY%%%*}"
for _r in "${_ranges[@]}"; do
    if [[ "$_r" == *-* ]]; then (( 10#${_r%-*} <= 10#${_r#*-} )) || die "invalid --array range '$_r' (start > end)"; fi
done
(( RESUME == 0 )) || [[ "$PIPELINE" == train ]] || die "--resume only applies to --pipeline train"
for s in slurm/00_smoke.sbatch slurm/01_rewrite.sbatch slurm/02_train.sbatch slurm/03_eval.sbatch slurm/common.sh; do
    [[ -f "$s" ]] || die "missing $s"
done

RUN_NAME=$(python3 -c "import sys; sys.path.insert(0,'src'); from opsd_ablation.config import load_config; print(load_config(sys.argv[1])['run_name'])" "$CONFIG")
MODEL_PATH=$(python3 -c "import sys; sys.path.insert(0,'src'); from opsd_ablation.config import load_config; print(load_config(sys.argv[1])['model']['path'])" "$CONFIG")
if (( DRY == 0 )); then
    [[ -f "$MODEL_PATH/config.json" ]] || die "model not found at $MODEL_PATH; run scripts/download_assets.py on a login node"
fi

if [[ "$PIPELINE" == smoke || "$PIPELINE" == full ]]; then
    [[ -z "$RUN_DIR" ]] || die "--run-dir is not allowed for --pipeline $PIPELINE (a fresh one is claimed)"
    base="runs/$RUN_NAME"; [[ "$PIPELINE" == smoke ]] && base="runs/${RUN_NAME}-smoke"
    RUN_DIR=$base; i=0
    if (( DRY )); then
        while [[ -e "$RUN_DIR" ]]; do i=$((i + 1)); RUN_DIR=$(printf '%s-%03d' "$base" "$i"); done
    else
        mkdir -p runs
        until mkdir "$RUN_DIR" 2>/dev/null; do i=$((i + 1)); RUN_DIR=$(printf '%s-%03d' "$base" "$i"); (( i < 1000 )) || die "cannot claim a run dir"; done
    fi
else
    [[ -n "$RUN_DIR" && -d "$RUN_DIR" ]] || die "--pipeline $PIPELINE needs an existing --run-dir"
    [[ -f "$RUN_DIR/receipt.tsv" ]] || die "$RUN_DIR has no receipt.tsv; not a run directory made by this script"
fi
if (( DRY == 0 )); then
    [[ -w "$RUN_DIR" ]] || die "$RUN_DIR is not writable"
    mkdir -p "$RUN_DIR/status" logs
fi

if command -v diskusage_report >/dev/null 2>&1; then
    if diskusage_report 2>/dev/null | grep -A0 -i '/scratch' | grep -q -- '->'; then
        echo "warning: /scratch usage is near or over quota (see diskusage_report)" >&2
    fi
fi

# Every run keeps its own copy of the selected problems and traces.
OVERRIDES=("data.problems_file=$RUN_DIR/data/problems.jsonl" "data.train_file=$RUN_DIR/data/train.jsonl" "${OVERRIDES[@]}")
TS=$(date -u +%Y%m%dT%H%M%SZ)
RECEIPT="$RUN_DIR/receipt.tsv"
(( DRY )) || [[ -f "$RECEIPT" ]] || printf 'time\tstage\tjob_id\taccount\tconfig\toverrides\tlog_out\tcommand\n' > "$RECEIPT"

submit_stage() {  # stage script dependency [extra sbatch args...]
    local stage=$1 script=$2 dep=$3; shift 3
    local suffix='%j'; [[ "$stage" == train ]] && suffix='%A_%a'
    local out="$ROOT/logs/$stage-$TS-$suffix.out" err="$ROOT/logs/$stage-$TS-$suffix.err"
    local args=(--parsable --account="$ACCOUNT" --chdir="$ROOT" --output="$out" --error="$err"
                --export="ALL,RUN_DIR=$RUN_DIR,CONFIG=$CONFIG,OVERRIDES=${OVERRIDES[*]},RESUME=$RESUME" "$@")
    [[ -n "$dep" ]] && args+=(--dependency="afterok:$dep")
    if (( DRY )); then echo "DRY-RUN: $SBATCH ${args[*]} $script" >&2; echo "$((90000 + ${#stage}))"; return 0; fi
    local o e rc
    o=$(mktemp) e=$(mktemp)
    set +e; "$SBATCH" "${args[@]}" "$script" >"$o" 2>"$e"; rc=$?; set -e
    local jid; jid=$(tr -d '[:space:]' < "$o"); local msg; msg=$(cat "$e"); rm -f "$o" "$e"
    if (( rc != 0 )); then
        printf 'time=%s rc=%s stderr=%s\n' "$(utc)" "$rc" "$msg" > "$RUN_DIR/status/$stage.SUBMISSION_REJECTED"
        die "sbatch rejected $stage (rc=$rc): $msg"
    fi
    if [[ ! "$jid" =~ ^[0-9]+(\;[A-Za-z0-9_-]+)?$ ]]; then
        die "ambiguous sbatch output for $stage: '$jid' (stderr: $msg). Check squeue -u \$USER / sacct before resubmitting."
    fi
    jid=${jid%%;*}
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(utc)" "$stage" "$jid" "$ACCOUNT" "$CONFIG" "${OVERRIDES[*]}" "$out" \
        "$SBATCH ${args[*]} $script" >> "$RECEIPT"
    printf 'time=%s job=%s\n' "$(utc)" "$jid" > "$RUN_DIR/status/$stage.SUBMITTED.tmp"
    mv -f "$RUN_DIR/status/$stage.SUBMITTED.tmp" "$RUN_DIR/status/$stage.SUBMITTED"
    [[ -n "$msg" ]] && echo "sbatch stderr ($stage): $msg" >&2
    echo "$jid"
    sleep 1  # space sbatch calls
}

ntasks=$(python3 -c "
import sys
n = 0
for part in sys.argv[1].split('%')[0].split(','):
    a, _, b = part.partition('-'); n += (int(b) - int(a) + 1) if b else 1
print(n)" "$ARRAY")

case "$PIPELINE" in
    smoke) j=$(submit_stage smoke slurm/00_smoke.sbatch "") ; echo "smoke=$j" ;;
    full)  j1=$(submit_stage rewrite slurm/01_rewrite.sbatch "")
           j2=$(submit_stage train slurm/02_train.sbatch "$j1" --array="$ARRAY")
           j3=$(submit_stage eval slurm/03_eval.sbatch "$j2" --export="ALL,RUN_DIR=$RUN_DIR,CONFIG=$CONFIG,OVERRIDES=${OVERRIDES[*]},EXPECT_RUNS=$ntasks")
           echo "rewrite=$j1 train=$j2 eval=$j3" ;;
    train) j=$(submit_stage train slurm/02_train.sbatch "" --array="$ARRAY"); echo "train=$j" ;;
    eval)  j=$(submit_stage eval slurm/03_eval.sbatch "" --export="ALL,RUN_DIR=$RUN_DIR,CONFIG=$CONFIG,OVERRIDES=${OVERRIDES[*]},EXPECT_RUNS=$ntasks"); echo "eval=$j" ;;
esac
echo "run_dir=$RUN_DIR"
echo "status:   slurm/submit.sh status  --run-dir $RUN_DIR"
echo "logs:     slurm/submit.sh logs    --run-dir $RUN_DIR"
echo "results:  slurm/submit.sh results --run-dir $RUN_DIR"
echo "recover:  (1) scancel the waiting eval job; (2) slurm/submit.sh submit --account $ACCOUNT --config $CONFIG --pipeline train --run-dir $RUN_DIR --resume --array <PREEMPTED indices only>"
echo "          (3) once every train task is SUCCEEDED: slurm/submit.sh submit --account $ACCOUNT --config $CONFIG --pipeline eval --run-dir $RUN_DIR"
