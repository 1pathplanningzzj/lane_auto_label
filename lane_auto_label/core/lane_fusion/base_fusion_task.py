import os
import json
from abc import ABC, abstractmethod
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

from lane_auto_label.core.lane_fusion.fuser.lane_fuser import LaneFusionBase


class BaseLaneFusionTask(task.Task, ABC):
    """车道线融合任务抽象基类，封装LaneFusion功能到TaskFlow框架"""

    def __init__(self, name, **kwargs):
        super(BaseLaneFusionTask, self).__init__(name)
        
        # 打印调试参数
        print(f"=== BaseLaneFusionTask 参数传递检查 ===")
        print(f"  debug_mode: {kwargs.get('debug_mode', False)}")
        print(f"  print_cost_matrix: {kwargs.get('print_cost_matrix', False)}")
        print(f"  print_matching_details: {kwargs.get('print_matching_details', False)}")
        print(f"  distance_calc_type: {kwargs.get('distance_calc_type', 'hausdorff')}")
        print(f"  overlap_threshold: {kwargs.get('overlap_threshold', 0.5)}")
        print(f"  cost_weight: {kwargs.get('cost_weight', 0.5)}")
        print(f"  distance_threshold: {kwargs.get('distance_threshold', 0.3)}")
        print(f"  accumulate: {kwargs.get('accumulate', 10)}")
        print(f"  x_weight: {kwargs.get('x_weight', 1.0)}")
        print(f"  y_weight: {kwargs.get('y_weight', 1.0)}")
        print(f"  z_weight: {kwargs.get('z_weight', 1.0)}")
        print(f"=== 所有kwargs参数 ===")
        for key, value in kwargs.items():
            print(f"  {key}: {value}")
        print(f"=====================================")
        
        self.initialize_fuser(**kwargs)
        
    def initialize_fuser(self, **kwargs):
        # 初始化fuser
        self.fuser = LaneFusionBase(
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
            z_weight=kwargs.get('z_weight', 1.0),
            # roi cut for kdtree search
            x_range=kwargs.get('x_range', [-20, 50]),
            y_range=kwargs.get('y_range', [-50, 50]),
            z_range=kwargs.get('z_range', [-5, 5]),
            match_threshold=kwargs.get('match_threshold', 0.2),
            min_match_points=kwargs.get('min_match_points', 5),
            # 距离计算参数
            distance_calc_type=kwargs.get('distance_calc_type', 'hausdorff'),
            distance_percentage=kwargs.get('distance_percentage', 0.8),
            overlap_threshold=kwargs.get('overlap_threshold', 0.5),
            cost_weight=kwargs.get('cost_weight', 0.5),
            # 调试参数
            debug_mode=kwargs.get('debug_mode', False),
            print_cost_matrix=kwargs.get('print_cost_matrix', False),
            print_matching_details=kwargs.get('print_matching_details', False)
        )
    
    def requires(self):
        """定义任务输入"""
        return ['scene_dir', 'out_dir']
    
    def provides(self):
        """定义任务输出"""
        return ['lane_fusion_result']

    @abstractmethod
    def get_lane_directory(self, scene_dir):
        """获取车道线数据目录，子类需要实现"""
        pass

    @abstractmethod
    def preprocess_lanes(self, ts, lanes, pp_db, img3d_inst):
        """预处理车道线数据，子类需要实现"""
        pass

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
            lane_dir = self.get_lane_directory(scene_dir)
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
            print(f"pp_db.set_ground() start")
            pp_db.set_ground()
            print(f"pp_db.set_ground() done")
            
            # 图像3D实例
            img3d_inst = IMG3D(json.load(open(os.path.join(scene_dir, "calibs/camera11_0_compressed.json"), "r")))

            # 处理帧数配置
            frame_step = kwargs.get('frame_step', 2)
            
            # 处理每帧数据
            processed_frames = 0

            time_clips = kwargs.get('time_clips', None)  # [[ts_start1, ts_end1], [ts_start2, ts_end2], ...]
            time_clips = self.parse_time_clips(time_clips, lane_files)

            for time_clip in time_clips:
                self.fuser.reset()
                ts_start, ts_end = time_clip
                lane_files_clip = [lane_file for lane_file in lane_files if int(os.path.splitext(os.path.basename(lane_file))[0]) >= ts_start and int(os.path.splitext(os.path.basename(lane_file))[0]) <= ts_end]
                lines, counts = self.process_time_clip(lane_files_clip, time_clip, pose_db, pp_db, img3d_inst, frame_step, optimize, vis, scene_dir)
                processed_frames += len(lane_files_clip) // frame_step
                # 保存地图
                output_file = os.path.join(out_dir, f"static_lane_map_{ts_start}_{ts_end}.json")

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

    def parse_time_clips(self, time_clips, lane_files):
        """
        transform the time_clips to timestamp format
            time_clips: [[ts_start1, ts_end1], [ts_start2, ts_end2], ...]
            lane_files: [lane_file1, lane_file2, ...]
        """
        res_time_clips = []
        all_times = sorted([int(os.path.splitext(os.path.basename(lane_file))[0]) for lane_file in lane_files])
        if time_clips is not None:
            if len(time_clips) == 0:
                return [[all_times[0], all_times[-1]]]
            if time_clips[0][0] < 1:
                # if format is reletive normalized to [0, 1]
                time_gap = all_times[-1] - all_times[0]
                for time_clip in time_clips:
                    res_time_clips.append([int(time_clip[0] * time_gap + all_times[0]), int(time_clip[1] * time_gap + all_times[0])])
            else:
                # if format is timestamp format 
                res_time_clips = time_clips
        else:
            # all files
            res_time_clips = [[all_times[0], all_times[-1]]]

        return res_time_clips

    def process_time_clip(self, lane_files, time_clip, pose_db, pp_db, img3d_inst, frame_step, optimize, vis, scene_dir=None):
        """
        对一个时间片段进行处理，进行fuser，输出融合后的车道线
        """
        processed_frames = 0  # 初始化processed_frames变量
        
        for i in tqdm(range(0, len(lane_files), frame_step), desc="Processing frames"):
            lane_file = lane_files[i]
            try:
                with open(lane_file, "r") as f:
                    frame_lanes = json.load(f)
                    frame_lanes = [LaneLine.from_dict(lane) for lane in frame_lanes]
                if len(frame_lanes) == 0:
                    continue
                ts = int(os.path.splitext(os.path.basename(lane_file))[0])
                # 获取位姿
                try:
                    pose = pose_db.get(ts)
                except Exception as e:
                    print(f"Error getting pose for {ts}: {e}")
                    continue
                if not pose.status:
                    continue
                
                frame_lanes = self.preprocess_lanes(ts, frame_lanes, pp_db, img3d_inst)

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
            # self.fuser.vis_static_map(lines)
            if scene_dir:
                self.fuser.vis_static_map_on_img(lines, scene_dir=scene_dir, time_range=time_clip)

        return lines, counts 