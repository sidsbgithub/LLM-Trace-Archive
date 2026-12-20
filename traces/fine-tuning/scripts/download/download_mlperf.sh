#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."
mkdir -p data/raw/mlperf
cd data/raw/mlperf

for v in 4.0 4.1 5.0 5.1 6.0 6.1; do
  git clone --depth 1 --filter=blob:none --no-checkout https://github.com/mlcommons/training_results_v$v
  git -C training_results_v$v sparse-checkout set --no-cone '*/results/*/llama2_70b_lora/*' '*/systems/*'
  git -C training_results_v$v checkout
done
