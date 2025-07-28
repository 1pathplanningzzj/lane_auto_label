import os
import json
from typing import Dict, Any
import cv2
from taskflow import task
from tqdm import tqdm

from lane_auto_label.core.lane_fusion.lane_fuser_by3d import IMG3D
from lane_auto_label.core.lane_fusion.utils.utils import merge_type
from lane_auto_label.core.lane_fusion.lane_fuser_by3d import LaneLine

from trunk_lane_devkit.visualizer import LaneVisualizer


class AttrFusionTask(task.Task):

    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)
        self.lane_visualizer = LaneVisualizer()

    def requires(self):
        return ['scene_dir', 'out_dir']

    def provides(self):
        return ['attr_fusion_result']

    def execute(self, *args, **kwargs):
        # 从输入参数获取或使用初始化参数
        scene_dir = kwargs.get('scene_dir')
        if not scene_dir:
            raise ValueError("scene_dir is required")
        # lane3d dir 
        sub_3d_dir = kwargs.get('sub_3d_dir', "lane_autolabel/trunk_label_ld_3d")
        lane3d_dir = os.path.join(scene_dir, sub_3d_dir)
        if not os.path.exists(lane3d_dir):
            raise FileNotFoundError(f"Lane3d directory not found: {lane3d_dir}")
        # lane2d dir
        sub_2d_dir = kwargs.get('sub_2d_dir', "lane_autolabel/lane_infer_2d")
        lane2d_dir = os.path.join(scene_dir, sub_2d_dir)
        if not os.path.exists(lane2d_dir):
            raise FileNotFoundError(f"Lane2d directory not found: {lane2d_dir}")
        # img dir 
        sub_img_dir = kwargs.get('sub_img_dir', "img/camera11_0_compressed")
        img_dir = os.path.join(scene_dir, sub_img_dir)
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"Img directory not found: {img_dir}")


        out_label_dir = kwargs.get('out_label_dir', "lane_autolabel/trunk_label_ld")
        if not out_label_dir:
            raise ValueError("out_label_dir is required")
        out_label_dir = os.path.join(scene_dir, out_label_dir)
        if not os.path.exists(out_label_dir):
            os.makedirs(out_label_dir)

        out_vis_dir = kwargs.get('out_vis_dir', "lane_autolabel/trunk_label_ld_vis")
        if not out_vis_dir:
            raise ValueError("out_vis_dir is required")
        out_vis_dir = os.path.join(scene_dir, out_vis_dir)
        if not os.path.exists(out_vis_dir):
            os.makedirs(out_vis_dir)

        # 图像3D实例
        calib_file = os.path.join(scene_dir, "calibs/camera11_0_compressed.json")
        if not os.path.exists(calib_file):
            raise FileNotFoundError(f"Calibration file not found: {calib_file}")
        
        try:
            with open(calib_file, 'r') as f:
                calib_data = json.load(f)
            img3d_inst = IMG3D(calib_data)
        except (json.JSONDecodeError, IOError) as e:
            raise ValueError(f"Failed to load calibration file: {e}")

        # 处理帧数配置
        frame_step = kwargs.get('frame_step', 2)
        vis_match = kwargs.get('vis_match', False)
        vis_gt = kwargs.get('vis_gt', False)

        # 处理每帧数据
        processed_frames = self.process_dir(img_dir,lane3d_dir, lane2d_dir, img3d_inst, frame_step, out_label_dir, out_vis_dir, vis_match=vis_match, vis_gt=vis_gt)

        return {'processed_frames': processed_frames}
        
    def process_dir(self, img_dir: str, lane3d_dir: str, lane2d_dir: str, img3d_inst: IMG3D, 
                   frame_step: int, out_label_dir: str, out_vis_dir: str, vis_match: bool = False,
                   vis_gt: bool = False) -> int:
        """处理目录中的车道线数据
        
        Args:
            img_dir: 图像目录
            lane3d_dir: 3D车道线数据目录
            lane2d_dir: 2D车道线数据目录  
            img3d_inst: 3D图像实例
            frame_step: 帧步长（当前未使用）
            out_dir: 输出目录
            
        Returns:
            处理的帧数
        """
        # 获取所有lane3d文件
        lane3d_files = [os.path.join(lane3d_dir, f) for f in os.listdir(lane3d_dir) if f.endswith('.json')]
        
        processed_frames = 0
        if vis_gt:
            out_writer = cv2.VideoWriter(os.path.join(out_vis_dir, "trunk_label_ld_vis.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), 20, (1280, 720))

        for idx in tqdm(range(0, len(lane3d_files), frame_step), desc="attr fusion"):
            lane3d_file = lane3d_files[idx]
            img_file = os.path.join(img_dir, os.path.basename(lane3d_file).replace('.json', '.jpg'))
            if not os.path.exists(img_file):
                print(f"Img file not found: {img_file}")
                continue
            img = cv2.imread(img_file)

            lane2d_file = os.path.join(lane2d_dir, os.path.basename(lane3d_file))
            if not os.path.exists(lane2d_file):
                print(f"Lane2d file not found: {lane2d_file}")
                continue

            try:
                # 读取lane3d文件
                with open(lane3d_file, 'r') as f:
                    lane3d_data = json.load(f)
                    tk_lanes3d = [LaneLine.from_dict(lane) for lane in lane3d_data]
                
                # 读取lane2d文件
                with open(lane2d_file, 'r') as f:
                    lane2d_data = json.load(f)
                    tk_lanes2d = [LaneLine.from_dict(lane) for lane in lane2d_data]
                
                # merge type
                res, tk_lanes3d, img_vis = merge_type(tk_lanes3d, tk_lanes2d, img3d_inst, vis=vis_match, img=img)
                if vis_match:
                    cv2.imshow("match", img_vis)
                    cv2.waitKey(10)
                if not res:
                    # print(f"Failed to merge type for file: {os.path.basename(lane3d_file)}")
                    continue

                # 保存结果
                output_file = os.path.join(out_label_dir, os.path.basename(lane3d_file))
                with open(output_file, 'w') as f:
                    json.dump([lane.to_dict() for lane in tk_lanes3d], f, indent=4)
                if vis_gt:
                    vis_img = self.lane_visualizer.visualize_tk_lanes_multiimg([img], tk_lanes3d, [img3d_inst])
                    cv2.imwrite(os.path.join(out_vis_dir, os.path.basename(lane3d_file).replace('.json', '.png')), vis_img)
                    vis_img = cv2.resize(vis_img, (1280, 720))
                    out_writer.write(vis_img)
                
                processed_frames += 1
                
            except (json.JSONDecodeError, IOError) as e:
                print(f"Error processing file {os.path.basename(lane3d_file)}: {e}")
                continue
            except Exception as e:
                print(f"Unexpected error processing file {os.path.basename(lane3d_file)}: {e}")
                continue

        if vis_gt:
            out_writer.release()

        return processed_frames


if __name__ == "__main__":
    task = AttrFusionTask(name="attr_fusion")
    result = task.execute(
        scene_dir="/mnt/nas317_103/data_extraction/0656/0701/data/ramps/TAD_front_lidar_2025-07-01-10-38-26_52_all.bag", 
        out_label_dir="lane_autolabel/trunk_label_ld",
        out_vis_dir="lane_autolabel/trunk_label_ld_vis",
        frame_step=1,
        vis_match=False,
        vis_gt=True)
    print(f"Processed {result['processed_frames']} frames")
