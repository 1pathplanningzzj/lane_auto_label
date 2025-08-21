# lane auto label

## 介绍
lane auto label 是一个用于自动标注车道线的工具，支持点云数据处理、2D&3D车道线推理与融合。项目采用模块化设计，基于 taskflow 实现，支持批量处理和可配置流程，适用于自动驾驶数据集的车道线自动标注。

## 安装
1. 克隆项目代码：
    ```bash
    git clone http://git-rd.trunk.tech/chenjiansong/lane_auto_label.git
    cd lane_auto_label
    ```
2. 安装依赖（建议使用虚拟环境）：  
    虚拟环境的构建可以参考env.yaml
    ```bash
    conda env create -f env.yaml
    ```
    安装项目依赖库
    ```bash
    pip install -r requirements.txt
    ```
    ! 注意requirements中包括部分trunk libs，需要按照需求进行手动安装
    * mergefile
    * trajdb
    * ppdb
    * img3d
    * trunk_lane_devkit
    * tk_lane_infer
    * lane_autolabel_vma
    

## 使用方法
### 1. 数据拆解
此步骤使用trunk统一数据格式，参考链接[数据规范](http://192.168.3.220:8090/pages/viewpage.action?pageId=95453788)。由数据组同事负责按照拆包流程处理原始数据，生成重建点云（reconstruction）和固定姿态数据库（fixed posedb）。

### 2. 车道线推理
参考 [lane_infer](lane_auto_label/core/lane_infer/readme.md) 模块，进行车道线检测与推理。

### 3. 车道线融合
运行 lane_fusion 脚本，融合车道线并可选优化与可视化：
```bash
python lane_auto_label/core/lane_fusion/lane_fusion.py \
  --scene_dir /mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/ \
  --out_dir /mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/ \
  --optimize --vis
```
### 4. 属性打标

### 5. 统一批量处理入口
使用 shell 脚本批量运行：
```bash
bash batch_pgt.sh
```

## 配置说明
项目支持自定义参数和模块配置，详细请参考各模块下的 README 文件。
