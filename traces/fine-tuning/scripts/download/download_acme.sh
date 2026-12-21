#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."
mkdir -p data/raw/acme_trace

COMMIT=6d6ac9cd15f3b01151ac6ba00ecddd9156f0dc73
URL=https://raw.githubusercontent.com/InternLM/AcmeTrace/$COMMIT/data/job_trace
curl -fL $URL/trace_seren.csv -o data/raw/acme_trace/acme_trace_seren.csv
curl -fL $URL/trace_kalos.csv -o data/raw/acme_trace/acme_trace_kalos.csv
