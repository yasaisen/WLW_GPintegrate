
python pipeline/run_pipeline.py \
  --case-list ../run/input/pipeline/BRACStest-labeled-cases.json \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets \
  --has-structured-report \
  --pass-to-hpc-clee \
  --artifacts ../run/output/pipeline-for-hpc_exp1

python pipeline/run_CDEpipeline.py \
  --case-list ../run/input/pipeline/BRACStest-labeled-cases.json \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets \
  --load-interest-pattern-path ../run/output/pipeline-for-hpc_exp1 \
  --load-visual-attribute-path ../run/output/pipeline-for-hpc_exp1 \
  --visualattr-condition-path '../reference/other/[typeLevel]visualAttrs_v1.2.1_2612091715.json' \
  --has-structured-report \
  --pass-to-hpc-clee \
  --artifacts ../run/output/pipeline-for-hpc_exp2

python pipeline/run_CEpipeline.py \
  --case-list ../run/input/pipeline/BRACStest-labeled-cases.json \
  --data-prefix-path /media/yasaisen/NAS8/for_research/datasets \
  --load-interest-pattern-path ../run/output/pipeline-for-hpc_exp1 \
  --has-structured-report \
  --pass-to-hpc-clee \
  --artifacts ../run/output/pipeline-for-hpc_exp3










