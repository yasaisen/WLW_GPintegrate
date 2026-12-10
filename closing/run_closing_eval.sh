#!/usr/bin/env bash
# WLW closing evaluation of Exp-1..Exp-9 (metric version: evaluation/__init__.py).
# Usage: closing/run_closing_eval.sh [EXP ...]   (default: all; Exp-2/Exp-3 run before Exp-1, which needs them)
# Environment (defaults in brackets):
#   LAB, OUT, CONDA_ENV   as in run_closing_pipelines.sh
#   EVAL_OUT              evaluation output directory                    [$LAB/run/evaluation_closing]
#   CLEE_MODE             hpc | local                                   [hpc]
#      hpc   : Exp-1/2/3 read closing_exp{1,2,3} after run_Epipeline_SIF.py wrote I + E_run_manifest.json
#      local : Exp-1/2/3 read closing_localclee_exp{1,2,3} (single-GPU context-8 runs; provisional only)
#   WLW_EXP{1,2,3}_ROOT   explicit run-root overrides for Exp-1/2/3
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LAB=${LAB:-$(dirname "$REPO")}
OUT=${OUT:-$LAB/run/output}
EVAL_OUT=${EVAL_OUT:-$LAB/run/evaluation_closing}
CONDA_ENV=${CONDA_ENV:-MVLM_WLW}
CLEE_MODE=${CLEE_MODE:-hpc}
A=$LAB/analysis
BRACS="$A/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json"
GOLDEN=$A/goldenDataset_cleaned_v1.0_2603271640.json
CRITERIA="$A/[typeLevel]visualAttrs_v1.2.1_2612091715.json"   # evaluator copy (N spelled "Normal Tissue(N)")
case $CLEE_MODE in hpc) P=closing_exp ;; local) P=closing_localclee_exp ;; *) echo "CLEE_MODE must be hpc or local"; exit 2 ;; esac
EXP1=${WLW_EXP1_ROOT:-$OUT/${P}1}; EXP2=${WLW_EXP2_ROOT:-$OUT/${P}2}; EXP3=${WLW_EXP3_ROOT:-$OUT/${P}3}
PY="conda run --no-capture-output -n $CONDA_ENV python"
SELECTED="${*:-all}"
sel() { [ "$SELECTED" = "all" ] || [[ " $SELECTED " == *" $1 "* ]]; }
cd "$REPO"
echo "### evaluation -> $EVAL_OUT (CLEE_MODE=$CLEE_MODE)"

if sel Exp-2; then $PY evaluation/Exp-2/evaluator.py --run-root "$EXP2" --gt-bracs "$BRACS" --output-dir "$EVAL_OUT/Exp-2"; echo "Exp-2 exit=$?"; fi
if sel Exp-3; then $PY evaluation/Exp-3/evaluator.py --run-root "$EXP3" --gt-bracs "$BRACS" --output-dir "$EVAL_OUT/Exp-3"; echo "Exp-3 exit=$?"; fi
if sel Exp-1; then $PY evaluation/Exp-1/evaluator.py --run-root "$EXP1" --gt-bracs "$BRACS" \
  --exp2-evaluation-dir "$EVAL_OUT/Exp-2" --exp3-evaluation-dir "$EVAL_OUT/Exp-3" --output-dir "$EVAL_OUT/Exp-1"; echo "Exp-1 exit=$?"; fi
if sel Exp-4; then $PY evaluation/Exp-4/evaluator.py --run-root-k3 "$OUT/closing_exp4_k3" --run-root-k5 "$OUT/closing_exp4_k5" \
  --run-root-k7 "$OUT/closing_exp4_k7" --mapping-table "$A/Histologic_Type_mappingTable.json" --criteria-ref "$CRITERIA" \
  --relevance-judgments "$A/retrieval_judgments_v3.json" --accept-unverified-judgments --output-dir "$EVAL_OUT/Exp-4"; echo "Exp-4 exit=$?"; fi
if sel Exp-5; then $PY evaluation/Exp-5/evaluator.py --run-root "$OUT/closing_exp5" \
  --report-reference "$A/[caseList]WSIReportDecomposed[NAS]_v4.0_2611081806.json" \
  --mapping-table "$A/Histologic_Type_mappingTable.json" --output-dir "$EVAL_OUT/Exp-5"; echo "Exp-5 exit=$?"; fi
if sel Exp-6; then $PY evaluation/Exp-6/evaluator.py --golden-run-root "$OUT/closing_exp6_rep1/goldenDataset_cleaned_v1.0_2603271640" \
  --bracs-roi-run-root "$OUT/closing_exp6_rep1/metadata_dynamicMPP_BRACStest__v2.2_2607241501" \
  --golden-ref "$GOLDEN" --bracs-ref "$BRACS" --output-dir "$EVAL_OUT/Exp-6"; echo "Exp-6 exit=$?"; fi
# Exp-7 only needs J/G/H, which are identical in the HPC-handoff and local-CLEE runs; it always reads closing_exp{1,2}.
if sel Exp-7; then $PY evaluation/Exp-7/evaluator.py --run-root "Exp-1=$OUT/closing_exp1" --run-root "Exp-2=$OUT/closing_exp2" \
  --gt-bracs "$BRACS" --output-dir "$EVAL_OUT/Exp-7"; echo "Exp-7 exit=$?"; fi
if sel Exp-8; then $PY evaluation/Exp-8/evaluator.py \
  --replicate "D_rep1=$OUT/closing_exp6_rep1" --replicate "D_rep2=$OUT/closing_exp6_rep2" \
  --mpp-variant "missing_1.0_default=$OUT/closing_exp6_rep1/goldenDataset_cleaned_v1.0_2603271640" \
  --mpp-variant "missing_0.25=$OUT/closing_exp8_mpp/golden_missingMPP_0.25" \
  --mpp-variant "missing_0.5=$OUT/closing_exp8_mpp/golden_missingMPP_0.5" \
  --mpp-variant "missing_2.0=$OUT/closing_exp8_mpp/golden_missingMPP_2.0" \
  --baseline-variant missing_1.0_default --golden-ref "$GOLDEN" --bracs-ref "$BRACS" \
  --bracs-roi-run-root "$OUT/closing_exp6_rep1/metadata_dynamicMPP_BRACStest__v2.2_2607241501" \
  --output-dir "$EVAL_OUT/Exp-8"; echo "Exp-8 exit=$?"; fi
if sel Exp-9; then ROOTS=(); for pair in "Exp-1=$EXP1" "Exp-2=$EXP2" "Exp-3=$EXP3" "Exp-4_k3=$OUT/closing_exp4_k3" \
    "Exp-4_k5=$OUT/closing_exp4_k5" "Exp-4_k7=$OUT/closing_exp4_k7" "Exp-5=$OUT/closing_exp5" \
    "Exp-6=$OUT/closing_exp6_rep1" "Exp-8_mpp=$OUT/closing_exp8_mpp"; do
    [ -f "${pair#*=}/run_manifest.json" ] && ROOTS+=(--run-root "$pair"); done
  $PY evaluation/Exp-9/evaluator.py "${ROOTS[@]}" --output-dir "$EVAL_OUT/Exp-9"; echo "Exp-9 exit=$?"; fi
