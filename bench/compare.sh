#!/usr/bin/env bash
# compare.sh <before_label> <after_label>
#   Prints a per-(model,prompt) before/after table from results/<label>.csv.
#   Discards iter 1 as warmup; averages iter 2 & 3.
set -euo pipefail
B=${1:-before}
A=${2:-after}
cd "$(dirname "$0")"

avg_csv() {
  local file=$1 col=$2
  awk -F, -v col="$col" '
    NR==1 { for (i=1;i<=NF;i++) idx[$i]=i; next }
    $idx["iter"] != 1 && $idx[col] != "" {
      k = $idx["model"] "|" $idx["prompt_type"]
      sum[k] += $idx[col]; n[k]++
    }
    END { for (k in sum) printf "%s %.2f\n", k, sum[k]/n[k] }
  ' "$file"
}

# Join into one merged view.
B_FILE=results/${B}.csv
A_FILE=results/${A}.csv
[ -f "$B_FILE" ] || { echo "missing $B_FILE"; exit 1; }
[ -f "$A_FILE" ] || { echo "missing $A_FILE"; exit 1; }

printf '%-22s %-6s | %10s %10s %8s | %10s %10s %8s | %10s %10s %8s\n' \
  "model" "prompt" "B prefill" "A prefill" "Δ%" "B eval" "A eval" "Δ%" "B ms" "A ms" "Δ%"
printf '%s\n' "------------------------------------------------------------------------------------------------------------------------------"

paste <(avg_csv "$B_FILE" prompt_eval_rate | sort) \
      <(avg_csv "$A_FILE" prompt_eval_rate | sort) \
      <(avg_csv "$B_FILE" eval_rate | sort) \
      <(avg_csv "$A_FILE" eval_rate | sort) \
      <(avg_csv "$B_FILE" total_ms | sort) \
      <(avg_csv "$A_FILE" total_ms | sort) | \
awk '{
  split($1,k,"|"); model=k[1]; pt=k[2];
  bp=$2; ap=$4; be=$6; ae=$8; bt=$10; at=$12;
  dp = bp>0 ? (ap-bp)/bp*100 : 0;
  de = be>0 ? (ae-be)/be*100 : 0;
  dt = bt>0 ? (at-bt)/bt*100 : 0;
  printf "%-22s %-6s | %10.2f %10.2f %+7.1f%% | %10.2f %10.2f %+7.1f%% | %10.0f %10.0f %+7.1f%%\n",
    model, pt, bp, ap, dp, be, ae, de, bt, at, dt
}'

echo
echo "Swap scenario (sum of total_ms, lower = better):"
for label in "$B" "$A"; do
  f=results/swap_${label}.csv
  if [ -f "$f" ]; then
    awk -F, 'NR>1 { s += $3 } END { printf "  %s: %d ms total\n", label, s }' label="$label" "$f"
  fi
done
