#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."
mkdir -p data/raw/power_trace
cd data/raw/power_trace

curl -fL "https://drive.usercontent.google.com/download?id=15UZUxPoqbEE_U1yWtOIKa8SJ2iVqRSFa&export=download&confirm=t" -o power_trace.zip
unzip -o power_trace.zip
rm power_trace.zip
