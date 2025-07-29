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

from lane_auto_label.core.lane_fusion.lane_fuser import LaneFusionBase
from lane_auto_label.core.lane_fusion.utils import trans2d_to_3d
from lane_auto_label.core.lane_fusion.base_fusion_task import BaseLaneFusionTask


class LaneFusionTask2D(BaseLaneFusionTask):
    """2D车道线融合任务，继承自BaseLaneFusionTask"""
    filter_range_x_min = 0
    filter_range_x_max = 30
    filter_range_y_min = -20
    filter_range_y_max = 20
    filter_range_z_min = -5
    filter_range_z_max = 5

    def get_lane_directory(self, scene_dir):
        """获取2D车道线数据目录"""
        return os.path.join(scene_dir, "lane_autolabel/lane_infer_2d")

    def preprocess_lanes(self, ts, lanes, pp_db, img3d_inst):
        """
        根据时间戳查询pcd，并且和2D关联得到3D车道线结果
        ts: timestamp
        lanes: 当前帧检测的车道线2D
        pp_db: 点云数据库
        img3d_inst: img3d

        return: 3D车道线
        """
        # 查询点云数据
        pcd = pp_db.query_pc(ts, 
                            left=self.filter_range_y_max, right=self.filter_range_y_min, 
                            front=self.filter_range_x_max, back=self.filter_range_x_min, 
                            up=self.filter_range_z_max, down=self.filter_range_z_min, 
                            time_range=600)
        pcd = pcd[pcd[:, 0] < self.filter_range_x_max]
        pcd = pcd[:, :4]
        
        # 2D到3D转换
        lanes3d = trans2d_to_3d(lanes, pcd, img3d_inst)

        return lanes3d


if __name__ == "__main__":
    scene_dir="/mnt/disk2T/process/auto_label/0722/TAD_front_lidar_2025-07-01-10-04-26_18_all.bag"
    out_dir="/mnt/disk2T/process/auto_label/0722/TAD_front_lidar_2025-07-01-10-04-26_18_all.bag/lane_autolabel"
    optimize=True
    vis=True
    frame_step=2
    
    fusion_task = LaneFusionTask2D(
        name="lane_fusion_2d",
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