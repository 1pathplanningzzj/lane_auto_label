import os
import json
from tqdm import tqdm
from taskflow import task
from taskflow.types import failure

from trajdb import PoseDB
from ppdb import PPDB
from img3d import IMG3D
from trunk_lane_devkit import LaneLine, LinePt
from trunk_lane_devkit.utils import pack_img3d_params, \
    transform_laneline_points_to_local, transform_laneline_points_to_global
from trunk_lane_devkit.visualizer import LaneVisualizer
from trunk_lane_devkit.data_type import LaneLine

from lane_auto_label.core.lane_fusion.lane_fuser_by2d import LaneFusion, trans2d_to_3d


class LaneFusionTask(task.Task):
    """车道线融合任务，封装LaneFusion功能到TaskFlow框架"""

    def __init__(self, name, **kwargs):
        super(LaneFusionTask, self).__init__(name)
        
        # 初始化fuser
        self.fuser = LaneFusion(
            accumulation_threshold=kwargs.get('accumulate', 10), 
            distance_threshold=kwargs.get('distance_threshold', 0.3), 
            max_merge_distance=1.0,
            poly_order=3,
            segment_length=20,
            resample_step=0.5,
            merge_threshold=1.0,
            outlier_std_threshold=0.5,
            min_points_per_segment=5,
            x_weight=kwargs.get('x_weight', 1.0),
            y_weight=kwargs.get('y_weight', 1.0),
            z_weight=kwargs.get('z_weight', 1.0)
        )
    
    def requires(self):
        """定义任务输入"""
        return ['scene_dir', 'out_dir']
    
    def provides(self):
        """定义任务输出"""
        return ['lane_fusion_result']

    def execute(self, *args, **kwargs):
        """执行车道线融合任务"""
        self.fuser.reset()
        try:
            # 从输入参数获取或使用初始化参数
            scene_dir = kwargs.get('scene_dir')
            if not scene_dir:
                raise ValueError("scene_dir is required")
            out_dir = kwargs.get('out_dir')
            if not out_dir:
                raise ValueError("out_dir is required")
            optimize = kwargs.get('optimize')
            vis = kwargs.get('vis')
            
            # 确保输出目录存在
            os.makedirs(out_dir, exist_ok=True)

            # 初始化数据库连接
            lane_dir = os.path.join(scene_dir, "lane_autolabel/lane_infer_2d")
            if not os.path.exists(lane_dir):
                raise FileNotFoundError(f"Lane directory not found: {lane_dir}")
                
            lane_files = sorted([os.path.join(lane_dir, f) for f in os.listdir(lane_dir) if f.endswith(".json")])
            
            pose_db_path = os.path.join(scene_dir, "reconstruction/posedb")
            if not os.path.exists(pose_db_path):
                raise FileNotFoundError(f"PoseDB not found: {pose_db_path}")
                
            pose_db = PoseDB(pose_db_path)

            pc_db_path = os.path.join(scene_dir, "reconstruction/")
            if not os.path.exists(pc_db_path):
                raise FileNotFoundError(f"PCDB not found: {pc_db_path}")
            pp_db = PPDB(pc_db_path)
            
            # 图像3D实例
            img3d_inst = IMG3D(json.load(open(os.path.join(scene_dir, "calibs/camera11_0_compressed.json"), "r")))

            # 处理帧数配置
            frame_step = kwargs.get('frame_step', 2)
            
            # 处理每帧数据
            processed_frames = 0
            for i in tqdm(range(0, len(lane_files), frame_step), desc="Processing frames"):
                lane_file = lane_files[i]
                try:
                    with open(lane_file, "r") as f:
                        frame_lanes = json.load(f)
                        frame_lanes = [LaneLine.from_dict(lane) for lane in frame_lanes]
                    
                    ts = int(os.path.splitext(os.path.basename(lane_file))[0])
                    
                    # 获取位姿
                    pose = pose_db.get(ts)
                    
                    if not pose.status:
                        continue
                    
                    # 查询点云数据
                    pcd = pp_db.query_pc(ts, left=30, right=30, front=30, back=0, up=51, down=2, time_range=600)
                    pcd = pcd[pcd[:, 0] < 30]
                    pcd = pcd[:, :4]
                    
                    # 2D到3D转换
                    frame_lanes = trans2d_to_3d(frame_lanes, pcd, img3d_inst)

                    # 添加当前帧到融合器
                    self.fuser.add_frame(frame_lanes, pose.data)
                    processed_frames += 1
                    
                except Exception as e:
                    print(f"Error processing frame {lane_file}: {e}")
                    continue
            
            # 可视化和保存结果
            if vis:
                if optimize:
                    lines, counts = self.fuser.optimize_map()
                else:  
                    # original map without optimization
                    lines, counts = self.fuser.get_static_map()
                self.fuser.vis_static_map(lines)
                self.fuser.vis_static_map_on_img(lines, scene_dir=scene_dir)
            
            # 保存地图
            output_file = os.path.join(out_dir, "static_lane_map.json")

            if optimize:
                optimized_lines, point_counts = self.fuser.optimize_map()
                map_data = {
                    "lines": [line.tolist() for line in optimized_lines],
                    "counts": point_counts
                }
            else:
                lines, counts = self.fuser.get_static_map()
                map_data = {
                    "lines": [line.tolist() for line in lines],
                    "counts": counts
                }
            
            with open(output_file, 'w') as f:
                json.dump(map_data, f, indent=2)
            
            return {
                'status': 'success',
                'processed_frames': processed_frames,
                'output_file': output_file,
                'optimized': optimize
            }
            
        except Exception as e:
            return {
                'status': 'failed',
                'error': str(e),
                'traceback': failure.Failure().traceback_str
            }

    def revert(self, *args, **kwargs):
        """任务回滚逻辑"""
        result = kwargs.get('result', {})
        if result.get('status') == 'failed':
            print(f"Task {self.name} failed, reason: {result.get('error')}")
            print(f"Traceback: {result.get('traceback')}")
        
        # 清理临时文件或其他回滚操作
        print(f"Reverting task {self.name}...")
        return None


if __name__ == "__main__":
    scene_dir="/mnt/disk2T/process/auto_label/0722/TAD_front_lidar_2025-07-01-10-04-26_18_all.bag"
    out_dir="/mnt/disk2T/process/auto_label/0722/TAD_front_lidar_2025-07-01-10-04-26_18_all.bag/lane_autolabel"
    optimize=True
    vis=True
    frame_step=2
    
    fusion_task = LaneFusionTask(
        name="lane_fusion",
        optimize=optimize,
        vis=vis
    )
    
    result = fusion_task.execute(
        scene_dir=scene_dir,
        out_dir=out_dir,
        optimize=optimize,
        vis=vis,
        frame_step=frame_step
    )
    print(result)