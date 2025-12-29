#!/usr/bin/env python3
"""
车道线自动标注器
基于YAML配置的任务管道，串联车道线推理和融合任务
"""

import os
import sys
from PIL.ImageFile import raise_oserror
import yaml
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from taskflow import engines
from taskflow import task
from taskflow.patterns import linear_flow as lf

from lane_auto_label.core.lane_infer.task_condalanenet_infer import CondaLaneDetectionTask
from lane_auto_label.core.lane_infer.task_vma_infer import VMADetectionTask
from lane_auto_label.core.lane_infer.task_bevlanedet_infer import BEVLaneDetectionTask
from lane_auto_label.core.lane_fusion.fusion_task_factory import LaneFusionTaskFactory
from lane_auto_label.core.attr_fusion.task_attr_fusion import AttrFusionTask


class AutoLabeler:
    """
    车道线自动标注器
    基于YAML配置的任务管道
    """
    
    def __init__(self, config_path: str = None):
        """
        初始化自动标注器
        
        Args:
            config_path: 配置文件路径，默认为config/autolabeler_pipeline.yaml
        """
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__), 
                "config", 
                "autolabeler_pipeline.yaml"
            )
        
        self.config_path = config_path
        self._setup_logging()
        self.config = self._load_config()
        self.logger.info(f"成功加载配置文件: {self.config_path}")
        
        # 初始化任务列表
        self.tasks = []
        self._create_tasks()
    
    def _load_config(self) -> Dict[str, Any]:
        """加载YAML配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            raise Exception(f"加载配置文件失败: {e}")
    
    def _setup_logging(self):
        """设置日志"""
        # 使用默认配置，因为此时config还没有加载
        log_level = logging.INFO
        log_dir = 'logs'
        enable_file_logging = True
        
        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)
        
        # 配置日志
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(os.path.join(log_dir, 'autolabeler.log'))
            ] if enable_file_logging else [
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
    
    def _create_tasks(self):
        """根据配置创建任务"""
        tasks_config = self.config.get('tasks', {})
        
        for task_name, task_config in tasks_config.items():
            if not task_config.get('enabled', True):
                self.logger.info(f"跳过禁用的任务: {task_name}")
                continue
            
            task_type = task_config.get('type')
            task_params = task_config.get('params', {})
            
            if task_type == 'condalane_infer':
                task = CondaLaneDetectionTask(
                    model_path=task_params.get('model_path'),
                    img_topic=task_params.get('img_topic', 'camera11_0_compressed'),
                    name=f"lane_inference_{task_name}"
                )
                self.tasks.append((task_name, task, task_params))
                
            elif task_type == 'bev_lane_infer':
                task = BEVLaneDetectionTask(
                    config_path=task_params.get('config_path'),
                    img_topic=task_params.get('img_topic', 'camera11_0_compressed'),
                    device_id=task_params.get('device_id', 0),
                    name=f"bev_lane_inference_{task_name}"
                )
                self.tasks.append((task_name, task, task_params))
                
            elif task_type == 'vma_lane_infer':
                task = VMADetectionTask(
                    config_path=task_params.get('config_path'),
                    img_topic=task_params.get('img_topic', 'camera11_0_compressed'),
                    name=f"vma_lane_inference_{task_name}",
                    server_url=task_params.get('server_url'),
                )
                self.tasks.append((task_name, task, task_params))
                
            elif task_type == 'lane_fusion':
                # 使用工厂模式创建融合任务
                fusion_type = task_params.get('fusion_type')
                task = LaneFusionTaskFactory.create_task(
                    task_type=fusion_type,
                    name=f"lane_fusion_{task_name}",
                    **task_params,
                    # fix_z=task_params.get('fix_z', True),
                    # trans3d_distance_threshold=task_params.get('trans3d_distance_threshold', 0.2),
                    # trans3d_z_tolerance=task_params.get('trans3d_z_tolerance', 0.1),
                    # trans2d_distance_threshold=task_params.get('trans2d_distance_threshold', 10),
                    # optimize=task_params.get('optimize', True),
                    # vis=task_params.get('vis', True),
                    # accumulate=task_params.get('accumulate', 10),
                    # distance_threshold=task_params.get('distance_threshold', 0.3),
                    # z_weight=task_params.get('z_weight', 1.0),
                    # # 距离计算参数
                    # distance_calc_type=task_params.get('distance_calc_type', 'hausdorff'),
                    # distance_percentage=task_params.get('distance_percentage', 0.8),
                    # overlap_threshold=task_params.get('overlap_threshold', 0.5),
                    # cost_weight=task_params.get('cost_weight', 0.5),
                    # # 调试参数
                    # debug_mode=task_params.get('debug_mode', False),
                    # print_cost_matrix=task_params.get('print_cost_matrix', False),
                    # print_matching_details=task_params.get('print_matching_details', False)
                )
                self.tasks.append((task_name, task, task_params))
                
            elif task_type == 'attr_fusion':
                task = AttrFusionTask(
                    name=f"attr_fusion_{task_name}"
                )
                self.tasks.append((task_name, task, task_params))
                
            else:
                self.logger.warning(f"未知的任务类型: {task_type}")
    
    def create_flow(self, dataset_dir: str) -> lf.Flow:
        """
        创建任务流程
        
        Args:
            dataset_dir: 数据集目录路径
            
        Returns:
            TaskFlow流程对象
        """
        flow = lf.Flow(self.config['pipeline']['name'])
        
        for task_name, task_instance, task_params in self.tasks:
            # 添加任务到流程
            flow.add(task_instance)
            
            self.logger.info(f"添加任务到流程: {task_name}")
        
        return flow
    
    def run(self, dataset_dir: str) -> Dict[str, Any]:
        """
        运行自动标注管道
        
        Args:
            dataset_dir: 数据集目录路径
            
        Returns:
            执行结果字典
        """
        # try:
        self.logger.info(f"开始自动标注管道，数据集目录: {dataset_dir}")
        
        # 验证数据集目录
        if not os.path.exists(dataset_dir):
            raise ValueError(f"数据集目录不存在: {dataset_dir}")
        # import pdb; pdb.set_trace()
        
        # 直接执行任务，不使用TaskFlow
        results = []
        
        self.logger.info(f"任务列表: {[task_name for task_name, _, _ in self.tasks]}")
        
        for task_name, task_instance, task_params in self.tasks:
            self.logger.info(f"执行任务: {task_name}")
            
            if task_name == 'lane_inference_2d':
                # 2D车道线推理任务
                result = task_instance.execute(dataset_dir=dataset_dir, **task_params)
                results.append(result)
                
            elif task_name == 'lane_inference_3d':
                # 3D车道线推理任务
                result = task_instance.execute(dataset_dir=dataset_dir, **task_params)
                results.append(result)
                
            elif task_name == 'lane_fusion':
                # 车道线融合任务
                scene_dir = dataset_dir
                out_dir = os.path.join(dataset_dir, self.config['output']['base_dir'])
                result = task_instance.execute(
                    scene_dir=scene_dir,
                    out_dir=out_dir,
                    **task_params
                )
                results.append(result)
                
            elif task_name == 'attr_fusion':
                # 属性融合任务
                scene_dir = dataset_dir
                result = task_instance.execute(
                    scene_dir=scene_dir,
                    **task_params
                )
                results.append(result)
        
        self.logger.info("自动标注管道执行完成")
        
        return {
            'status': 'success',
            'dataset_dir': dataset_dir,
            'tasks_executed': len(self.tasks),
            'results': results
        }
            
        # except Exception as e:
        #     self.logger.error(f"自动标注管道执行失败: {e}")
        #     return {
        #         'status': 'failed',
        #         'error': str(e),
        #         'dataset_dir': dataset_dir
        #     }
    
    def get_task_status(self) -> Dict[str, Any]:
        """获取任务状态信息"""
        return {
            'total_tasks': len(self.tasks),
            'enabled_tasks': [task_name for task_name, _, _ in self.tasks],
            'config_path': self.config_path,
            'pipeline_name': self.config['pipeline']['name']
        }


def main():
    """主函数示例"""
    import argparse
    
    parser = argparse.ArgumentParser(description="车道线自动标注器")
    parser.add_argument(
        '--config', 
        type=str, 
        default=None,
        help='配置文件路径'
    )
    parser.add_argument(
        '--dataset_dir', 
        type=str, 
        required=True,
        help='数据集目录路径'
    )
    
    args = parser.parse_args()
    
    # 创建自动标注器
    autolabeler = AutoLabeler(config_path=args.config)
    
    # 显示任务状态
    status = autolabeler.get_task_status()
    print(f"任务状态: {status}")
    
    # 运行管道
    result = autolabeler.run(args.dataset_dir)
    print(f"执行结果: {result}")


if __name__ == "__main__":
    main()