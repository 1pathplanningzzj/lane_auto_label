#!/usr/bin/env python3
import sys
import os
import cv2
import json
from typing import Dict, List, Any, Optional
from tqdm import tqdm

from taskflow import task

sys.path.append("/home/cjs/trunk_ws/tools/model_tools/tk_lane_infer")
from img3d import IMG3D
from tk_lane_infer.infer.condalanenet import condalanenet_v2
from tk_lane_infer.infer.bevlanedet import BEVLaneDetector
from trunk_lane_devkit.data_type import LaneLine, LinePt, LaneLineType
from trunk_lane_devkit.visualizer import LaneVisualizer
from lane_auto_label.core.lane_fusion.utils.utils import merge_type


# 车道线类型映射
int2type = {
    0: 1,  # single solid
    1: 2,  # single dashed
    2: 3,  # other
}


def save_result(result_path, xs, ys, lane_types, num):
    """保存推理结果到JSON文件"""
    res = []
    for x, y, lane_type in zip(xs, ys, lane_types):
        lane_type = int2type[lane_type]
        pts = []
        for i in range(len(x)):
            pts.append(LinePt(x[i], y[i], 0))
        res.append(LaneLine(pts, line_type=LaneLineType(lane_type)).to_dict())

    with open(result_path, "w") as f:
        f.write(json.dumps(res, indent=4))


class LaneDetectionTask(task.Task):
    """
        车道线检测任务
        基于dataset进行推理
    """
    def __init__(self, model_path: str, img_topic: str = "camera11_0_compressed", **kwargs):
        super(LaneDetectionTask, self).__init__(**kwargs)
        self.model_path = model_path
        self.img_topic = img_topic
    
    def requires(self):
        """定义任务输入"""
        return ['dataset_dir']
    
    def provides(self):
        """定义任务输出"""
        return ['lane_inference_result']
    
    def execute(self, dataset_dir: str, **kwargs):
        """执行车道线检测"""
        try:
            # 构建路径
            img_dir = os.path.join(dataset_dir, f"img/{self.img_topic}")
            cam_info_path = os.path.join(dataset_dir, f"calibs/{self.img_topic}.json")
            
            # 检查路径是否存在
            if not os.path.exists(img_dir):
                raise ValueError(f"图片目录不存在: {img_dir}")
            if not os.path.exists(cam_info_path):
                raise ValueError(f"相机标定文件不存在: {cam_info_path}")
            if not os.path.exists(self.model_path):
                raise ValueError(f"模型文件不存在: {self.model_path}")
            
            # 初始化IMG3D实例
            img3d_inst = IMG3D(json.load(open(cam_info_path, "r")))
            
            # 创建输出目录
            result_vis_path = os.path.join(dataset_dir, "lane_autolabel/lane_infer_vis_2d/")
            result_json_path = os.path.join(dataset_dir, "lane_autolabel/lane_infer_2d/")
            os.makedirs(result_vis_path, exist_ok=True)
            os.makedirs(result_json_path, exist_ok=True)
            
            # 获取所有图片文件
            img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
            
            print(f"开始处理 {len(img_files)} 张图片...")
            
            # 逐张图片进行推理
            for img_name in tqdm(img_files, desc="车道线检测进度"):
                abs_img_path = os.path.join(img_dir, img_name)
                
                # 读取并预处理图片
                img = cv2.imread(abs_img_path)
                if img is None:
                    print(f"警告: 无法读取图片 {abs_img_path}")
                    continue
                
                # 图像重映射
                img = img3d_inst.img_remap(img)
                
                # 执行车道线检测
                x_s, y_s, lane_types, num, img_show = condalanenet_v2(
                    img,
                    onnx_path=self.model_path,
                    vis_flag=True
                )
                
                # 保存可视化结果
                vis_save_path = os.path.join(result_vis_path, img_name)
                cv2.imwrite(vis_save_path, img_show)
                
                # 保存JSON结果
                json_save_path = os.path.join(result_json_path, img_name.replace(".jpg", ".json"))
                save_result(json_save_path, x_s, y_s, lane_types, num)
            
            print(f"车道线检测完成！")
            print(f"可视化结果保存在: {result_vis_path}")
            print(f"JSON结果保存在: {result_json_path}")
            
            return {
                "status": "success",
                "processed_images": len(img_files),
                "vis_path": result_vis_path,
                "json_path": result_json_path
            }
            
        except Exception as e:
            raise Exception(f"车道线检测失败: {e}")


if __name__ == "__main__":
    # 示例用法
    model_path = "/home/cjs/trunk_ws/tools/model_tools/tk_lane_infer/tk_lane_infer/models/condalanenet_baseline.onnx"
    dataset_dir = "/mnt/disk2T/process/auto_label/0722/TAD_front_lidar_2025-07-01-10-04-26_18_all.bag"
    
    # 创建任务实例
    lane_detection_task = LaneDetectionTask(model_path=model_path)
    
    # 执行任务
    result = lane_detection_task.execute(dataset_dir=dataset_dir)
    print(f"任务执行结果: {result}")