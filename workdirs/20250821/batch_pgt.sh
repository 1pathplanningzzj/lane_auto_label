# **************** modifty ****************
folders=(
    /home/zhurui/nas317_69/data_extraction/lane/0731night/data
    /home/zhurui/nas317_103/data_extraction/autolabel/0729ramp/data
    /home/zhurui/nas317_69/data_extraction/lane/07w4/data/1219
    /home/zhurui/nas317_69/data_extraction/lane/07w4/data/5791
    /home/zhurui/nas317_69/data_extraction/lane/07w4/data/7238
    /home/zhurui/nas317_69/data_extraction/lane/07w4/data/7722
    /home/zhurui/nas317_69/data_extraction/lane/07w4/data/9869
    /home/zhurui/nas317_69/data_extraction/lane/07w4/data/9871
)
# **************** modifty ****************

for dir in "${folders[@]}"; do
    echo "Process on data dir: $dir"
    python lane_auto_label/run_autolabeler.py \
            --config_path ../../lane_auto_label/config/autolabeler_pipeline_vma.yaml \
            --dataset_dir $dir
    # for bag_dir in "$dir"/*.bag; do
    #     [ -d "$bag_dir" ] || continue
    #     echo "Process on: $bag_dir"
    #     python lane_auto_label/run_autolabeler.py \
    #         --config_path lane_auto_label/config/autolabeler_pipeline_vma.yaml \
    #         --dataset_dir $bag_dir
    # done
done


