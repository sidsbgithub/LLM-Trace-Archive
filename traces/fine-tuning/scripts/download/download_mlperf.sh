#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."
mkdir -p data/raw/mlperf
cd data/raw/mlperf

declare -A COMMITS=(
  [4.0]=6fe954378efe4a1a1bd665550b18ff8f26018def
  [4.1]=b87b9e396f771345d4ef122ba33456304f15228d
  [5.0]=d7e703fccc1c86e70cb31bac108f99072e34dba0
  [5.1]=441d65f4445cd59687466533fd9f55399136e7a4
  [6.0]=eabf23a07b2a0c60a289ff871dc3a46fff0d0421
  [6.1]=d5458b9f8c3c4a767e6f2c894b008cb95200e6f7
)

for v in 4.0 4.1 5.0 5.1 6.0 6.1; do
  git clone --filter=blob:none --no-checkout https://github.com/mlcommons/training_results_v$v
  git -C training_results_v$v sparse-checkout set --no-cone '*/results/*/llama2_70b_lora/*' '*/systems/*'
  git -C training_results_v$v checkout ${COMMITS[$v]}
done
