#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."
mkdir -p data/raw
git clone --depth 1 https://github.com/hibagus/QLoRA-Experiment data/raw/qlora_experiment
