#!/usr/bin/env bash
set -euo pipefail
LABEL=$1
SMALL=$2   # e.g. qwen3:8b   or my-qwen3:8b
BIG=$3     # e.g. qwen3.6:27b or my-qwen3.6:27b
OUT=results/swap_$LABEL.csv
mkdir -p results
echo "step,model,total_ms" > "$OUT"
for i in 1 2 3 4 5; do
  for m in "$SMALL" "$BIG"; do
    R=$(curl -s http://localhost:11434/api/generate -d "{
      \"model\":\"$m\",\"prompt\":\"Reply with the single word OK.\",\"stream\":false,
      \"options\":{\"num_predict\":4,\"seed\":42}}")
    TOT=$(jq -r '(.total_duration/1e6)|floor' <<<"$R")
    echo "$i,$m,$TOT" >> "$OUT"
  done
done
ollama ps > results/swap_${LABEL}_ps.txt