#!/bin/bash

workdir=$(dirname "$0")

# **************** modifty ****************
folders=(
    # test
    /home/zhurui/nas317_103/temp/ok 
    # /home/zhurui/nas317_69/data_extraction/lane/0731night/data
    # /home/zhurui/nas317_103/data_extraction/autolabel/0729ramp/data
    # /home/zhurui/nas317_69/data_extraction/lane/07w4/data/1219
    # /home/zhurui/nas317_69/data_extraction/lane/07w4/data/5791
    # /home/zhurui/nas317_69/data_extraction/lane/07w4/data/7238
    # /home/zhurui/nas317_69/data_extraction/lane/07w4/data/7722
    # /home/zhurui/nas317_69/data_extraction/lane/07w4/data/9869
    # /home/zhurui/nas317_69/data_extraction/lane/07w4/data/9871
)
# **************** modifty ****************

for dir in "${folders[@]}"; do
    echo "Process on data dir: $dir"
    python $workdir/../../lane_auto_label/run_autolabeler.py \
            --config_path $workdir/../../lane_auto_label/config/autolabeler_pipeline_vma.yaml \
            --dataset_dir $dir
done


