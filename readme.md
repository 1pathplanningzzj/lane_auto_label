# lane auto label 

1. 数据拆解
数据按照拆包流程，包括重建点云得到reconstruction点云和fixed posedb

2. 车道线推理
参考[lane_infer](lane_auto_label/core/lane_infer/readme.md)

3. 车道线融合
```
python lane_auto_label/core/lane_fusion/lane_fusion.py --scene_dir /mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/ --out_dir /mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/ --optimize --vis
```


模块化可配置，基于taskflow实现
