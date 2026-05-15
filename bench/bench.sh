#!/usr/bin/env bash
set -euo pipefail
LABEL=$1
MODELS=("$@")
shift
[ -z "${MODELS[0]:-}" ] && MODELS=("qwen3:8b" "qwen3-coder:30b" "qwen3.6:27b" "deepseek-r1:32b")
SHORT=$(jq -Rs . <<<'Write a Python function that reverses a linked list.')
LONG=$(jq -Rs . < fixtures/long_prompt_8k.txt)
OUT=results/$LABEL.csv
mkdir -p results
echo "model,prompt_type,iter,prompt_eval_rate,eval_rate,total_ms,resident_gb" > "$OUT"
for model in "${MODELS[@]}"; do
  for pt in short long; do
    PROMPT=$( [ "$pt" = short ] && echo "$SHORT" || echo "$LONG" )
    for iter in 1 2 3; do
      R=$(curl -s http://localhost:11434/api/generate -d "{
        \"model\":\"$model\",\"prompt\":$PROMPT,\"stream\":false,
        \"options\":{\"num_predict\":256,\"seed\":42}}")
      PER=$(jq -r '.prompt_eval_count/(.prompt_eval_duration/1e9)' <<<"$R")
      ER=$(jq -r '.eval_count/(.eval_duration/1e9)' <<<"$R")
      TOT=$(jq -r '(.total_duration/1e6)|floor' <<<"$R")
      RES=$(ollama ps | awk -v m="$model" '$1==m {print $3$4}' | sed 's/GB//')
      echo "$model,$pt,$iter,$PER,$ER,$TOT,$RES" >> "$OUT"
    done
  done
done