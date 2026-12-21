#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."
mkdir -p data/raw

COMMIT=52554fce9313d740bdab40565ebcb70c09feeb33
git clone https://github.com/hibagus/QLoRA-Experiment data/raw/qlora_experiment
git -C data/raw/qlora_experiment checkout $COMMIT
