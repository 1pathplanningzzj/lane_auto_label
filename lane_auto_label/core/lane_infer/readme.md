# 车道线pgt生成

包含*自动推理*， *数据结构转换*等内容


## 数据推理
1. 3D推理
```
python lane_auto_label/core/lane_infer/lane_infer.py --config_path lane_auto_label/core/lane_infer/config/lane_config.yaml --scenes_dir /mnt/disk2T/process/auto_label/new --outdir /mnt/disk2T/process/auto_label/new --max_workers 32
# 会推理得到lane_autolabel/map_vis和lane_autolabel/trunk_label_ld文件夹

```

2. 2D推理
```
python lane_auto_label/core/lane_infer/condlanenet_infer.py
```



# deps
```
ppdb
lzf

torch
onnxruntime==1.18.0
```