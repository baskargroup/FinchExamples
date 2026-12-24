#!/bin/bash
# Run this example with Finch V2; CD_METHOD, CD_DT, ... see main.jl.
# Usage:  CD_METHOD=qs CD_DT=0.001 ./run.sh   (CPU, Julia target)
# Output lands in output/<method>/ (CDI_OUTDIR overrides), with the printed log in runlog.txt.
# FINCH_V2_DIR is the Finch-V2 checkout (default ~/Packages/Finch-V2), run with Julia 1.12
# (JULIA overrides the command, e.g. JULIA=julia where juliaup's `julia +1.12` is not available).
set -e
set -o pipefail          # a Julia failure must not be masked by tee
FINCH_V2_DIR="${FINCH_V2_DIR:-$HOME/Packages/Finch-V2}"
cd "$(dirname "$0")"
CASE="${CD_METHOD:-dss}"
OUT="${CDI_OUTDIR:-output/$CASE}"
mkdir -p "$OUT"
${JULIA:-julia +1.12} --project="$FINCH_V2_DIR" main.jl 2>&1 | tee "$OUT/runlog.txt"
