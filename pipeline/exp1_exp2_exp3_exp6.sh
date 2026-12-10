
python run_pipeline.py --data-prefix-path /media/yasaisen/NAS8/for_research/datasets --has-structured-report --pass-to-hpc-clee --artifacts ../run/output/pipeline-for-hpc_exp1

python run_CDEpipeline.py --data-prefix-path /media/yasaisen/NAS8/for_research/datasets --has-structured-report --load-interest-pattern-path /home/yasaisen/Desktop/27_research/research_main_v3/lab_24/run/output/pipeline-for-hpc_exp1 --visualattr-condition-path /home/yasaisen/Desktop/27_research/research_main_v3/lab_24/reference/other/[typeLevel]visualAttrs_v1.2.1_2612091715.json --pass-to-hpc-clee --artifacts ../run/output/pipeline-for-hpc_exp2

python run_CEpipeline.py --data-prefix-path /media/yasaisen/NAS8/for_research/datasets --has-structured-report --load-interest-pattern-path /home/yasaisen/Desktop/27_research/research_main_v3/lab_24/run/output/pipeline-for-hpc_exp1 --pass-to-hpc-clee --artifacts ../run/output/pipeline-for-hpc_exp3

python run_Dpipeline.py --input /home/yasaisen/Desktop/27_research/research_main_v3/lab_24/analysis/[metadata]dynamicMPP[BRACStest]_v2.2_2607241501.json --input /home/yasaisen/Desktop/27_research/research_main_v3/lab_24/analysis/goldenDataset_cleaned_v1.0_2603271640.json --artifacts ../run/output/Dpipeline

