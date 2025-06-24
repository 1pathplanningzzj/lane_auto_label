# lane infering and convert to pgt format

import os
import sys
import argparse
import numpy as np
import yaml
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
import json
import cv2
import gc
import copy
import logging
from datetime import datetime

sys.path.append("/home/cjs/trunk_ws/tools/model_tools/tk_lane_infer")
from tk_lane_infer import BEVLaneDetector

# Configure logging
def setup_logger(log_dir='logs'):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'lane_infer_{timestamp}.log')
    
    # Create logger
    logger = logging.getLogger('lane_infer')
    logger.setLevel(logging.INFO)
    
    # Create file handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logger()

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.float32):
            return float(obj)
        return super(NumpyEncoder, self).default(obj)

def process_image(bevlane_infer, img_path, dst_vis_dir, dst_json_dir, vis_pred=False):
    try:
        img = cv2.imread(img_path)
        if img is None:
            logger.error(f"Failed to read image: {img_path}")
            return False
            
        res_img, pred_lanes = bevlane_infer.run(img, vis_pred=vis_pred)
        
        if dst_vis_dir is not None and res_img is not None:
            cv2.imwrite(f"{dst_vis_dir}/{os.path.basename(img_path)}", res_img)
        
        if pred_lanes is not None:
            save_lanes(pred_lanes, f"{dst_json_dir}/{os.path.basename(img_path).split('.')[0]}.json")
        
        return True
    except Exception as e:
        logger.error(f"Error processing image {img_path}: {str(e)}")
        return False
    finally:
        # Clear intermediate variables
        if 'img' in locals():
            del img
        if 'res_img' in locals() and res_img is not None:
            del res_img
        if 'pred_lanes' in locals() and pred_lanes is not None:
            del pred_lanes
        # Force cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()

def display_image(res_img):
    cv2.imshow("res", res_img)
    cv2.waitKey(1)

def save_lanes(lanes, out_path:str):
    res = []
    for lane in lanes:
        res.append(lane.to_dict())
    if out_path.endswith(".json"):
        with open(out_path, "w") as f:
            json.dump(res, f, indent=4, cls=NumpyEncoder)

def initialize_detectors(configs, num_detectors, device_id):
    """初始化多个BEVLaneDetector实例"""
    detectors = []
    for _ in range(num_detectors):
        detector = BEVLaneDetector(configs, device_id=device_id)
        detectors.append(detector)
    return detectors

def process_scene(args):
    """
    处理单个场景的完整流程，使用预初始化的检测器
    
    Args:
        args: 包含以下元素的元组:
            - scene_dir: 场景目录路径
            - configs: 配置字典
            - device_id: 使用的GPU设备ID
            - outdir: 输出目录
            - detector: 预初始化的检测器实例
    """
    scene_dir, configs, device_id, outdir, detector = args
    
    # 在每个进程中重新初始化检测器
    try:
        detector = BEVLaneDetector(configs, device_id=device_id)
    except Exception as e:
        logger.error(f"Failed to initialize detector in process: {str(e)}")
        return False
        
    success_count = 0
    total_images = 0
    
    try:
        # 设置CUDA设备
        if torch.cuda.is_available():
            torch.cuda.set_device(device_id)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            logger.info(f"Process {os.getpid()} using GPU {device_id}")
        
        scene_name = os.path.basename(scene_dir)
        logger.info(f"Processing scene {scene_name} on GPU {device_id}")
        
        # 检查标定文件
        calib_path = os.path.join(scene_dir, 'calibs/camera11_0_compressed.json')
        if not os.path.exists(calib_path):
            logger.warning(f"Calib file not found at {calib_path}")
            return False
        
        # 更新检测器的标定信息
        if not detector.update_img3d_for_new_scene(calib_path):
            logger.error("Failed to update BEVLaneDetector for new scene")
            return False
        logger.info("BEVLaneDetector updated successfully")

        # ==================== 目录设置 ====================
        img_dir = os.path.join(scene_dir, 'img/camera11_0_compressed')
        if not os.path.exists(img_dir):
            logger.warning(f"Image directory not found at {img_dir}")
            return False
            
        # 创建输出目录
        dst_vis_dir = os.path.join(outdir, scene_name, 'map_vis')
        os.makedirs(dst_vis_dir, exist_ok=True)
        dst_json_dir = os.path.join(outdir, scene_name, 'trunk_label_ld')
        os.makedirs(dst_json_dir, exist_ok=True)
        
        # ==================== 图像处理 ====================
        img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        if not img_files:
            logger.warning(f"No jpg images found in {img_dir}")
            return False
        
        total_images = len(img_files)
        
        batch_size = 1
        for i in tqdm(range(0, total_images, batch_size), 
                     desc=f"Processing {scene_name}",
                     position=device_id):
            
            batch_files = img_files[i:i+batch_size]
            batch_success = 0
            
            for img_file in batch_files:
                try:
                    img_path = os.path.join(img_dir, img_file)
                    if not os.path.exists(img_path):
                        logger.warning(f"Image file not found: {img_path}")
                        continue
                    
                    # 处理单张图像
                    result = process_image(
                        detector, 
                        img_path, 
                        dst_vis_dir, 
                        dst_json_dir, 
                        vis_pred=True
                    )
                    
                    if result:
                        batch_success += 1
                        success_count += 1
                    
                except Exception as e:
                    logger.error(f"Error processing {img_file}: {str(e)}")
                    continue
            
            # 每批处理完成后记录显存状态
            if torch.cuda.is_available():
                mem_info = torch.cuda.memory_stats(device=device_id)
                allocated = mem_info["allocated_bytes.all.current"] / (1024 ** 2)
                reserved = mem_info["reserved_bytes.all.current"] / (1024 ** 2)
                logger.debug(
                    f"After batch {i//batch_size}: "
                    f"Allocated={allocated:.1f}MB, "
                    f"Reserved={reserved:.1f}MB, "
                    f"Success={batch_success}/{len(batch_files)}"
                )
            
            # 每批处理完成后强制清理
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            gc.collect()
        
        # ==================== 结果统计 ====================
        logger.info(
            f"Scene {scene_name} completed: "
            f"{success_count}/{total_images} images processed successfully "
            f"({success_count/total_images*100:.1f}%)"
        )
        
        return True
        
    except Exception as e:
        logger.error(f"Error processing scene {scene_dir}: {str(e)}", exc_info=True)
        return False
    finally:
        # 确保在函数结束时清理资源
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', type=str, required=True)
    parser.add_argument('--scenes_dir', type=str, required=True)
    parser.add_argument('--outdir', type=str, required=True)
    parser.add_argument('--max_workers', type=int, default=4)
    parser.add_argument('--detectors_per_gpu', type=int, default=1)
    args = parser.parse_args()

    # Load config
    with open(args.config_path, 'r') as f:
        configs = yaml.safe_load(f)

    # Get available GPU count
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        logger.warning("No GPU available, using CPU only")
        num_gpus = 1
    else:
        logger.info(f"Found {num_gpus} GPUs")

    # Prepare scene directories
    scene_dirs = []
    for d in os.listdir(args.scenes_dir):
        scene_path = os.path.join(args.scenes_dir, d)
        if os.path.isdir(scene_path):
            calib_path = os.path.join(scene_path, 'calibs/camera11_0_compressed.json')
            img_dir = os.path.join(scene_path, 'img/camera11_0_compressed')
            if os.path.exists(calib_path) and os.path.exists(img_dir):
                scene_dirs.append(scene_path)
            else:
                logger.warning(f"Skipping scene {d}: missing required files")
    
    scene_dirs = sorted(scene_dirs)
    if not scene_dirs:
        logger.error("No valid scenes found!")
        return
    
    logger.info(f"Found {len(scene_dirs)} valid scenes")
    
    # Create output directory
    os.makedirs(args.outdir, exist_ok=True)

    # 计算每个GPU上的工作进程数
    workers_per_gpu = max(1, args.max_workers // num_gpus)
    total_workers = min(workers_per_gpu * num_gpus, len(scene_dirs))
    logger.info(f"Using {total_workers} workers ({workers_per_gpu} per GPU)")

    # 准备并行处理参数 - 不再传递检测器实例
    process_args = []
    for i, scene_dir in enumerate(scene_dirs):
        device_id = i % num_gpus
        process_args.append((scene_dir, configs, device_id, args.outdir, None))  # 将detector设为None

    # 设置多进程启动方法
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        logger.warning("Multiprocessing start method already set")

    # 分批处理场景
    batch_size = total_workers
    for i in range(0, len(process_args), batch_size):
        batch_args = process_args[i:i + batch_size]
        logger.info(f"Processing batch {i//batch_size + 1}/{(len(process_args) + batch_size - 1)//batch_size}")
        
        try:
            logger.info("Initializing ProcessPoolExecutor...")
            with ProcessPoolExecutor(max_workers=total_workers) as executor:
                logger.info("ProcessPoolExecutor initialized, submitting tasks...")
                futures = []
                for arg in batch_args:
                    future = executor.submit(process_scene, arg)
                    futures.append(future)
                logger.info("Tasks submitted, waiting for completion...")
                
                # 收集所有任务的结果
                results = []
                for future in tqdm(as_completed(futures),
                                 total=len(batch_args),
                                 desc=f"Processing scenes batch {i//batch_size + 1}"):
                    try:
                        result = future.result(timeout=30)
                        results.append(result)
                        logger.info(f"Task completed with result: {result}")
                    except Exception as e:
                        logger.error(f"Task failed with error: {str(e)}", exc_info=True)
                        results.append(False)
                
                # 检查批次结果
                batch_success = sum(1 for r in results if r)
                logger.info(f"Batch {i//batch_size + 1} completed: {batch_success}/{len(batch_args)} successful")
                
        except Exception as e:
            logger.error(f"Error processing batch {i//batch_size + 1}: {str(e)}", exc_info=True)
            continue

    # 检查结果
    success_count = sum(1 for r in results if r)
    logger.info(f"Successfully processed {success_count}/{len(scene_dirs)} scenes")
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()

if __name__ == "__main__":
    main()