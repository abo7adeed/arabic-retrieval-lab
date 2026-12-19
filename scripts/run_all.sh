#!/usr/bin/env bash
# Download the data, run every configuration, then the tests.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m arabic_retrieval_lab.cli
python -m pytest -q
