#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."
mkdir -p data/raw/acme_trace

URL=https://raw.githubusercontent.com/InternLM/AcmeTrace/master/data/job_trace
curl -fL $URL/trace_seren.csv -o data/raw/acme_trace/acme_trace_seren.csv
