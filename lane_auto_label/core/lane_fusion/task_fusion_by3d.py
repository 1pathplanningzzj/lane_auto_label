import os
import json
from tqdm import tqdm
import numpy as np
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

from lane_auto_label.core.lane_fusion.utils import filter_range, trans3d_to_3d
from lane_auto_label.core.lane_fusion.fuser.lane_fuser import LaneFusionBase
from lane_auto_label.core.lane_fusion.base_fusion_task import BaseLaneFusionTask


class LaneFusionTask3D(BaseLaneFusionTask):
    """3D车道线融合任务，继承自BaseLaneFusionTask"""
    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)
        self.fix_z = kwargs.get("fix_z", True)
        self.trans3d_distance_threshold = kwargs.get("trans3d_distance_threshold", 0.2)
        self.trans3d_z_tolerance = kwargs.get("trans3d_z_tolerance", 0.1)
        self.infer_res_dir = kwargs.get("infer_res_dir")
        
        self.filter_range_x_min = kwargs.get("", 0)
        self.filter_range_x_max = kwargs.get("", 40)
        self.filter_range_y_min = kwargs.get("", -20)
        self.filter_range_y_max = kwargs.get("", 20)
        self.filter_range_z_min = kwargs.get("", -5)
        self.filter_range_z_max = kwargs.get("", 5)

        self.front = kwargs.get("", 40)
        self.back = kwargs.get("", 0)
        self.left = kwargs.get("", 20)
        self.right = kwargs.get("", 20)
        self.up = kwargs.get("", 5)
        self.down = kwargs.get("", 0)

    def get_lane_directory(self, scene_dir):
        """获取3D车道线数据目录"""
        return os.path.join(scene_dir, self.infer_res_dir)

    def preprocess_lanes(self, ts, lanes, pp_db, img3d_inst):
        """
        根据时间戳查询pcd，并且和3D关联得到3D车道线结果
        ts: timestamp
        lanes: 当前帧检测的车道线
        pp_db: 点云数据库
        img3d_inst: img3d
        """
        # clip range 
        res_lanes=filter_range(lanes, 
                                x_min=self.filter_range_x_min, x_max=self.filter_range_x_max, 
                                y_min=self.filter_range_y_min, y_max=self.filter_range_y_max, 
                                z_min=self.filter_range_z_min, z_max=self.filter_range_z_max)
        if self.fix_z:
            # 查询点云数据
            pcd = pp_db.query_pc(ts, 
                                left=self.left, right=self.right, 
                                front=self.front, back=self.back, 
                                up=self.up, down=self.down, 
                                time_range=600)
            pcd = pcd[pcd[:, 4] == 1]  # use ground pts
            res_lanes = trans3d_to_3d(res_lanes, pcd, img3d_inst, 
                                      distance_threshold=self.trans3d_distance_threshold, 
                                      z_tolerance=self.trans3d_z_tolerance)
        
        return res_lanes


if __name__ == "__main__":
    scene_dir="/mnt/nas317_103/data_extraction/0656/0701/data/ramps/manual/TAD_front_lidar_2025-07-01-16-09-00_80_all.bag"
    out_dir="/mnt/nas317_103/data_extraction/0656/0701/data/ramps/manual/TAD_front_lidar_2025-07-01-16-09-00_80_all.bag/lane_autolabel"
    optimize=True
    vis=True
    frame_step=2
    
    fusion_task = LaneFusionTask3D(
        name="lane_fusion_3d",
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