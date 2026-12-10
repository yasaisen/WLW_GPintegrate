#!/usr/bin/env bash
# WLW closing: every pipeline run needed by Exp-1..Exp-9, in dependency order.
# Usage: closing/run_closing_pipelines.sh [STEP ...]   (default: all steps below, in order)
#   steps: exp1 exp2 exp3 exp4 exp5 exp6 exp8mpp localclee1 localclee2 localclee3
# Environment (defaults in brackets):
#   LAB        lab root containing WLW_GPintegrate/, reference/, analysis/, run/   [parent of this repo]
#   OUT        output root (must be below $LAB/run)                                [$LAB/run/output]
#   PREFIX     dataset prefix for relative WSI paths                               [/media/yasaisen/NAS8/for_research/datasets]
#   CONDA_ENV  conda environment                                                   [MVLM_WLW]
#   E_SRC      optional prior run whose Person C E_rois.json Exp-1 should load     [unset: Exp-1 runs Person C]
# Versions (Docker images, see pipeline/run_pipeline.py COMPONENTS): person-a 0.11.2, person-b 0.5.1,
# person-c 0.5.0, person-d 2.4.0 (matching positive_non_null_condition_hit), person-e 1.2.2.
# Exp-1/2/3 stop at H and write clee_handoff.json for the official HPC CLEE (context 500, PP4, FA3:
# pipeline/run_Epipeline_SIF.py). The localclee* steps are the single-GPU feasibility runs
# (context 8, PP1, SDPA); they are NOT comparable to HPC CLEE.
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LAB=${LAB:-$(dirname "$REPO")}
OUT=${OUT:-$LAB/run/output}
PREFIX=${PREFIX:-/media/yasaisen/NAS8/for_research/datasets}
CONDA_ENV=${CONDA_ENV:-MVLM_WLW}
INPUT=$LAB/run/input
CASES=$INPUT/pipeline/cases.json                       # 69 BRACS test cases with structured reports
COND="$LAB/reference/other/[typeLevel]visualAttrs_v1.2.1_2612091715.json"   # corrected type-level criteria (Exp-2)
GOLDEN=$LAB/analysis/goldenDataset_cleaned_v1.0_2603271640.json
BRACS_META="$LAB/analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json"
RUN="conda run --no-capture-output -n $CONDA_ENV python"
LOCAL_CLEE="--max_roi_dxitem_inputs_per_forward 8 --person-e-pp-num-gpus 1 --person-e-attention-implementation sdpa"
STEPS="${*:-exp1 exp2 exp3 exp4 exp5 exp6 exp8mpp localclee1 localclee2 localclee3}"
sel() { [[ " $STEPS " == *" $1 "* ]]; }
cd "$REPO/pipeline"
banner() { echo "### $1 $(date -Is)"; }

if sel exp1; then banner "Exp-1 full pipeline -> H + HPC handoff"
  E_LOAD=(); [ -n "${E_SRC:-}" ] && E_LOAD=(--load-interest-pattern-path "$E_SRC")
  $RUN run_pipeline.py --data-prefix-path "$PREFIX" --case-list "$CASES" --has-structured-report "${E_LOAD[@]}" \
    --pass-to-hpc-clee --artifacts "$OUT/closing_exp1"; echo "EXP1_EXIT=$?"; fi
if sel exp2; then banner "Exp-2 CDE (fixed type-level criteria; E/J loaded from Exp-1)"
  $RUN run_CDEpipeline.py --data-prefix-path "$PREFIX" --case-list "$CASES" --has-structured-report \
    --load-interest-pattern-path "$OUT/closing_exp1" --load-visual-attribute-path "$OUT/closing_exp1" \
    --visualattr-condition-path "$COND" --pass-to-hpc-clee --artifacts "$OUT/closing_exp2"; echo "EXP2_EXIT=$?"; fi
if sel exp3; then banner "Exp-3 CE (no Person D; E loaded from Exp-1)"
  $RUN run_CEpipeline.py --data-prefix-path "$PREFIX" --case-list "$CASES" --has-structured-report \
    --load-interest-pattern-path "$OUT/closing_exp1" --pass-to-hpc-clee --artifacts "$OUT/closing_exp3"; echo "EXP3_EXIT=$?"; fi
if sel exp4; then for K in 3 5 7; do banner "Exp-4 AB chunk=$K"
  $RUN run_ABpipeline.py --case-list "$INPUT/pipeline/7-HTclass-cases.json" --data-prefix-path "$PREFIX" \
    --has-structured-report --chunk_num $K --artifacts "$OUT/closing_exp4_k$K"; echo "EXP4_K${K}_EXIT=$?"; done; fi
if sel exp5; then banner "Exp-5 report decompose (3348 NAS reports)"
  $RUN run_Apipeline.py --case-list "$INPUT/pipeline/NAS-cases.json" --data-prefix-path "$PREFIX" \
    --artifacts "$OUT/closing_exp5"; echo "EXP5_EXIT=$?"; fi
if sel exp6; then for REP in 1 2; do banner "Exp-6 Person D extraction replicate $REP (golden + BRACS ROI)"
  $RUN run_Dpipeline.py --input "$BRACS_META" --input "$GOLDEN" --artifacts "$OUT/closing_exp6_rep$REP"; echo "EXP6_REP${REP}_EXIT=$?"; done; fi
if sel exp8mpp; then banner "Exp-8 golden missing-MPP variants"
  mkdir -p "$INPUT/closing"
  for M in 0.25 0.5 2.0; do
    $RUN "$REPO/evaluation/Exp-6/prepare_golden_mpp_ablation.py" --input "$GOLDEN" \
      --output "$INPUT/closing/golden_missingMPP_$M.json" --mpp $M --only-missing || exit 1
  done
  $RUN run_Dpipeline.py --input "$INPUT/closing/golden_missingMPP_0.25.json" --input "$INPUT/closing/golden_missingMPP_0.5.json" \
    --input "$INPUT/closing/golden_missingMPP_2.0.json" --artifacts "$OUT/closing_exp8_mpp"; echo "EXP8_EXIT=$?"; fi
# Local single-GPU CLEE (feasibility only). Every upstream artifact is loaded from the HPC-handoff runs, so the
# local runs differ from closing_exp{1,2,3} only by executing CLEE.
if sel localclee1; then banner "local CLEE Exp-1 (E/J/F/G loaded from closing_exp1)"
  $RUN run_pipeline.py --data-prefix-path "$PREFIX" --case-list "$CASES" --has-structured-report \
    --load-interest-pattern-path "$OUT/closing_exp1" --load-visual-attribute-path "$OUT/closing_exp1" \
    --load-condition-path "$OUT/closing_exp1" $LOCAL_CLEE --artifacts "$OUT/closing_localclee_exp1"; echo "LOCALCLEE1_EXIT=$?"; fi
if sel localclee2; then banner "local CLEE Exp-2 (E/J loaded from closing_exp1)"
  $RUN run_CDEpipeline.py --data-prefix-path "$PREFIX" --case-list "$CASES" --has-structured-report \
    --load-interest-pattern-path "$OUT/closing_exp1" --load-visual-attribute-path "$OUT/closing_exp1" \
    --visualattr-condition-path "$COND" $LOCAL_CLEE --artifacts "$OUT/closing_localclee_exp2"; echo "LOCALCLEE2_EXIT=$?"; fi
if sel localclee3; then banner "local CLEE Exp-3 (E loaded from closing_exp1)"
  $RUN run_CEpipeline.py --data-prefix-path "$PREFIX" --case-list "$CASES" --has-structured-report \
    --load-interest-pattern-path "$OUT/closing_exp1" $LOCAL_CLEE --artifacts "$OUT/closing_localclee_exp3"; echo "LOCALCLEE3_EXIT=$?"; fi
banner done
