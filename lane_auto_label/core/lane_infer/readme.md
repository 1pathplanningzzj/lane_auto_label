# 车道线pgt生成

包含*自动推理*， *数据结构转换*等内容


## 数据推理
基于tk_lane_infer实现
```
# 对车道线V1.14数据进行推理，结果保存至其他路径下
python tools/dataset_converter/map_tools/lane_infer.py --config_path tools/dataset_converter/map_tools/config/lane_config.yaml --scenes_dir data/mtl/v1.14/scenes/ --outdir data/mtl/v1.14_lanepgt/scenes/ --max_workers 32

# 会推理得到map_vis和trunk_label_ld文件夹

```

2D推理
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