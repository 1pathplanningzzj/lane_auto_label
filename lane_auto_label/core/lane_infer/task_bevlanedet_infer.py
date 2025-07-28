#!/usr/bin/env python3
import sys
import os
import cv2
import json
import yaml
import torch
import gc
from typing import Dict, List, Any, Optional
from tqdm import tqdm

from taskflow import task

sys.path.append("/home/cjs/trunk_ws/tools/model_tools/tk_lane_infer")
from tk_lane_infer import BEVLaneDetector
from lane_auto_label.utils.utils import NumpyEncoder


def save_lanes(lanes, out_path: str):
    """保存车道线结果到JSON文件"""
    res = []
    for lane in lanes:
        res.append(lane.to_dict())
    if out_path.endswith(".json"):
        with open(out_path, "w") as f:
            json.dump(res, f, indent=4, cls=NumpyEncoder)


class BEVLaneDetectionTask(task.Task):
    """
    BEV车道线检测任务
    基于BEVLaneDetector进行3D车道线推理
    """
    
    def __init__(self, config_path: str, img_topic: str = "camera11_0_compressed", device_id: int = 0, **kwargs):
        super(BEVLaneDetectionTask, self).__init__(**kwargs)
        self.config_path = config_path
        self.img_topic = img_topic
        self.device_id = device_id
        
        # 加载配置
        with open(self.config_path, 'r') as f:
            self.configs = yaml.safe_load(f)
        
        # 初始化检测器
        self.detector = None
        self._initialize_detector()
    
    def _initialize_detector(self):
        """初始化BEVLaneDetector"""
        try:
            if torch.cuda.is_available():
                torch.cuda.set_device(self.device_id)
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                print(f"使用GPU {self.device_id} 进行推理")
            else:
                print("使用CPU进行推理")
            
            self.detector = BEVLaneDetector(self.configs, device_id=self.device_id)
            print("BEVLaneDetector初始化成功")
        except Exception as e:
            raise Exception(f"BEVLaneDetector初始化失败: {e}")
    
    def requires(self):
        """定义任务输入"""
        return ['dataset_dir']
    
    def provides(self):
        """定义任务输出"""
        return ['bev_lane_inference_result']
    
    def execute(self, dataset_dir: str, **kwargs):
        """执行BEV车道线检测"""
        try:
            # 构建路径
            img_dir = os.path.join(dataset_dir, f"img/{self.img_topic}")
            calib_path = os.path.join(dataset_dir, f"calibs/{self.img_topic}.json")
            
            # 检查路径是否存在
            if not os.path.exists(img_dir):
                raise ValueError(f"图片目录不存在: {img_dir}")
            if not os.path.exists(calib_path):
                raise ValueError(f"相机标定文件不存在: {calib_path}")
            if not os.path.exists(self.config_path):
                raise ValueError(f"配置文件不存在: {self.config_path}")
            
            # 更新检测器的标定信息
            if not self.detector.update_img3d_for_new_scene(calib_path):
                raise ValueError("更新BEVLaneDetector标定信息失败")
            print("BEVLaneDetector标定信息更新成功")
            
            # 创建输出目录
            result_vis_path = os.path.join(dataset_dir, "lane_autolabel/lane_infer_vis_3d/")
            result_json_path = os.path.join(dataset_dir, "lane_autolabel/lane_infer_3d/")
            os.makedirs(result_vis_path, exist_ok=True)
            os.makedirs(result_json_path, exist_ok=True)
            
            # 获取所有图片文件
            img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
            
            if not img_files:
                raise ValueError(f"在目录 {img_dir} 中未找到图片文件")
            
            print(f"开始处理 {len(img_files)} 张图片...")
            
            success_count = 0
            total_images = len(img_files)
            
            # 逐张图片进行推理
            for img_name in tqdm(img_files, desc="BEV车道线检测进度"):
                try:
                    abs_img_path = os.path.join(img_dir, img_name)
                    
                    # 读取图片
                    img = cv2.imread(abs_img_path)
                    if img is None:
                        print(f"警告: 无法读取图片 {abs_img_path}")
                        continue
                    
                    # 执行BEV车道线检测
                    res_img, pred_lanes = self.detector.run(img, vis_pred=True)
                    
                    # 保存可视化结果
                    if res_img is not None:
                        vis_save_path = os.path.join(result_vis_path, img_name)
                        cv2.imwrite(vis_save_path, res_img)
                    
                    # 保存JSON结果
                    if pred_lanes is not None:
                        json_save_path = os.path.join(result_json_path, img_name.replace(".jpg", ".json"))
                        save_lanes(pred_lanes, json_save_path)
                        success_count += 1
                    
                    # 清理内存
                    if 'img' in locals():
                        del img
                    if 'res_img' in locals() and res_img is not None:
                        del res_img
                    if 'pred_lanes' in locals() and pred_lanes is not None:
                        del pred_lanes
                    
                    # 强制清理GPU内存
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    gc.collect()
                    
                except Exception as e:
                    print(f"处理图片 {img_name} 时出错: {str(e)}")
                    continue
            
            print(f"BEV车道线检测完成！")
            print(f"成功处理: {success_count}/{total_images} 张图片")
            print(f"可视化结果保存在: {result_vis_path}")
            print(f"JSON结果保存在: {result_json_path}")
            
            return {
                "status": "success",
                "processed_images": success_count,
                "total_images": total_images,
                "success_rate": success_count / total_images if total_images > 0 else 0,
                "vis_path": result_vis_path,
                "json_path": result_json_path
            }
            
        except Exception as e:
            raise Exception(f"BEV车道线检测失败: {e}")
        finally:
            # 确保在任务结束时清理资源
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            gc.collect()


if __name__ == "__main__":
    # 示例用法
    config_path = "lane_auto_label/core/lane_infer/config/lane_config.yaml"
    dataset_dir = "/mnt/nas317_103/data_extraction/0656/0701/data/ramps/manual/TAD_front_lidar_2025-07-01-16-09-00_80_all.bag"
    
    # 创建任务实例
    bev_lane_detection_task = BEVLaneDetectionTask(
        config_path=config_path,
        img_topic="camera11_0_compressed",
        device_id=0
    )
    
    # 执行任务
    result = bev_lane_detection_task.execute(dataset_dir=dataset_dir)
    print(f"任务执行结果: {result}") 