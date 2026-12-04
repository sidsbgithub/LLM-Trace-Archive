#!/usr/bin/env bash

set -e

mkdir -p raw_data

# download acme trace logs
DIRECTORY=raw_data/acme_trace
COMMIT=6d6ac9cd15f3b01151ac6ba00ecddd9156f0dc73
GITHUB_URL="https://github.com/InternLM/AcmeTrace/raw/${COMMIT}/data/job_trace"

mkdir -p ${DIRECTORY}
pushd ${DIRECTORY}
wget -O acme_trace_kalos.csv "${GITHUB_URL}/trace_kalos.csv"
wget -O acme_trace_seren.csv "${GITHUB_URL}/trace_seren.csv"
popd

# download mlperf logs
DIRECTORY=raw_data/mlperf
GITHUB_URL="https://github.com/mlcommons"

mkdir -p ${DIRECTORY}
pushd ${DIRECTORY}
git clone --depth 1 ${GITHUB_URL}/training_results_v4.0
git clone --depth 1 ${GITHUB_URL}/training_results_v4.1
git clone --depth 1 ${GITHUB_URL}/training_results_v5.0
git clone --depth 1 ${GITHUB_URL}/training_results_v5.1
git clone --depth 1 ${GITHUB_URL}/training_results_v6.0
git clone --depth 1 ${GITHUB_URL}/training_results_v6.1

# download power trace logs
DIRECTORY=raw_data/power_trace
ANONYMIZED_URL="https://drive.usercontent.google.com/download?id=15UZUxPoqbEE_U1yWtOIKa8SJ2iVqRSFa&export=download&confirm=t"

mkdir -p ${DIRECTORY}
pushd ${DIRECTORY}
wget -O power_trace.zip "${ANONYMIZED_URL}"
unzip power_trace.zip
popd