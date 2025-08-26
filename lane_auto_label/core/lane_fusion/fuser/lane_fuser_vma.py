
from typing import Tuple, List, Dict
import os 
import argparse
from typing import List, Tuple
import json
import numpy as np
import shutil
import cv2
import csv
from tqdm import tqdm
from scipy.spatial import KDTree
from scipy.optimize import linear_sum_assignment

from scipy.interpolate import splprep, splev
from shapely.geometry import LineString
from collections import defaultdict
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev, splint, interp1d

from trajdb import PoseDB
from img3d import IMG3D
from trunk_lane_devkit import LaneLine, LinePt, LaneLineType
from trunk_lane_devkit.utils import pack_img3d_params, \
    transform_laneline_points_to_local, transform_laneline_points_to_global
from trunk_lane_devkit.visualizer import LaneVisualizer
from lane_autolabel_vma.generator import VMADataGenerator
from lane_autolabel_vma.utils import transform_line_coord_2d

from lane_auto_label.core.lane_fusion.utils import filter_range, distance, calculate_overlap, overlap_with_same_direction_distance
from lane_auto_label.core.lane_fusion.fuser import LaneFusionBase
from lane_auto_label.utils.utils import interpolate_line_shapely

class LaneFusionVMA(LaneFusionBase):
    color_dict = {
        0: (0, 255, 0),
        1: (0, 0, 255),
        2: (255, 0, 0),
    }
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.timeshift = kwargs.get("timeshift", 0)
        
        self.output_label_dir = kwargs.get("output_label_dir")
        self.output_label_vis_dir = kwargs.get("output_label_vis_dir")
    
    # todo(rui)
    # def _match_line_endpoint(endpoints, intersect_thresh, matching_method="end->start"):
        
    # def refine_intersecting_lines(self,
    #                                    lines_tk: List[LaneLine],
    #                                    intersect_thresh: 0.3 # unit: m,
    #                                    ):
    #     lines = [np.array(line_tk.get_pts()).T for line_tk in lines_tk] # [N, 3]
    #     line_types = [line_tk._line_type for line_tk in lines_tk]
        

    #     pairs = self._match_line_endpoint(endpoints, intersect_thresh, matching_method="end->start")
    #     grouped_pairs = self._group_connected_pairs(pairs=pairs)
    #     lines, connections = self._refine_line_from_endpoint(lines, grouped_pairs, dis_thresh, cosine_thresh)
    #     lines, connections = self._merge_line_with_same_type(lines, connections)
    #     # same linetype connect
    #     lines = self._assign_id(lines, connections)
    
    def _load_matched_tses(self, 
                           matched_csv_abs_path, 
                           sensor_topic="camera11_0_compressed"
                           ):
            matched_tses = []
            
            with open(matched_csv_abs_path, 'r') as f:
                reader = csv.reader(f)
                header = next(reader)  # Skip header row
                header = [x.split("/")[-1] for x in header]

                for row in reader:
                    if len(row) < 2:
                        continue
                    for i, ts in enumerate(row, 0):
                        if header[i] == sensor_topic: 
                            if ts:
                                matched_tses.append(ts)
            
            return sorted(matched_tses, key=lambda x: int(x))
    
    def vis_static_map_plain(self, 
                              lines_tk: List[LaneLine],
                              vis_output_dir):
        """vis overall static map and save the global pseudo gt
        """
        
        lines = [np.array(line.get_pts()).T for line in lines_tk] # [..., N, 3]
        line_types = [line._line_type.value for line in lines_tk] # [0, 1, 2]
        
        color_dict = {0: "y", 1: "r", 2: "b"}
        plt.figure(figsize=(16, 12), dpi=300)
        for line, line_type in zip(lines, line_types):
            plt.plot(line[:, 0], line[:, 1], c=color_dict[line_type], alpha=0.5, lw=1)
        plt.xlabel("x")
        plt.ylabel("y")
        plt.savefig(vis_output_dir+"/autolabel_res_plain.jpg")
        plt.close()
        
        static_map_annot_path = vis_output_dir + "/autolabel_res_annot.json"
        res = [line.to_dict() for line in lines_tk]
        with open(static_map_annot_path, "w") as f:
            json.dump(res, f, indent=4)
    
    def vis_static_map_on_pcd(self, 
                              lines_tk: List[LaneLine],
                              pcd_path,
                              vis_output_dir):
        vma_data_generator = VMADataGenerator(generate_z_map=False, 
                                              generate_view_map=False,)
        pcd = vma_data_generator.load_pcd(pcd_path)
        pcd_map, _, _ = vma_data_generator.proj_pcd_to_bev(pcd)
        
        lines = [np.array(line.get_pts()).T for line in lines_tk] # [..., N, 3]
        line_types = [line._line_type.value for line in lines_tk] # [0, 1, 2]
        
        cv2.imwrite(vis_output_dir+"/ori.jpg", pcd_map)
        
        for line, line_type in zip(lines, line_types):
            line_on_pcd = transform_line_coord_2d(line, 
                                                  vma_data_generator.M_world2bev)
            pts_x, pts_y = line_on_pcd[:, 0], line_on_pcd[:, 1]
            pts = np.vstack([pts_x, pts_y]).T.reshape(1, -1, 2).astype(np.int32)
            
            color = self.color_dict[line_type]
            cv2.circle(pcd_map, (int(pts_x[0]), int(pts_y[0])), radius=5, color=color, thickness=-1)
            cv2.circle(pcd_map, (int(pts_x[-1]), int(pts_y[-1])), radius=5, color=color, thickness=-1)
            cv2.polylines(pcd_map, [pts], isClosed=False, color=color, thickness=1)
        
        cv2.imwrite(vis_output_dir+"/autolabel_res_on_pcd.jpg", pcd_map)
    
    def vis_static_map_on_img(self, 
                              tk_lanes: List[LaneLine], 
                              scene_dir,
                              matched_csv_path=None,
                              frame_step=1,
                              roi_range=[0, 150, -20, 20, -10, 10],
                              time_range=None, 
                              vis_window=False
                              ):
        """ 
            vis static map on img and save it
        """
        x_min, x_max, y_min, y_max, z_min, z_max = roi_range
        # img_dir
        img_dir = os.path.join(scene_dir, "img/camera11_0_compressed")
        if matched_csv_path is not None:
            print("use matched csv to apply lidar sync!")
            matched_csv_abs_path = os.path.join(scene_dir, matched_csv_path)
            matched_tses = self._load_matched_tses(matched_csv_abs_path, 
                                                   "camera11_0_compressed") # str
            img_files = [os.path.join(img_dir, ts+".jpg") for ts in matched_tses]
        else:
            img_files = sorted([os.path.join(img_dir, f) \
                for f in os.listdir(img_dir) if f.endswith(".jpg")])
            
        if time_range is not None:
            img_files = [img_file for img_file in img_files \
                if time_range[0] < int(os.path.splitext(os.path.basename(img_file))[0]) <= time_range[1]]

        # pose_db
        pose_db_path = os.path.join(scene_dir, "reconstruction/posedb")
        pose_db = PoseDB(pose_db_path)

        calib_file = os.path.join(scene_dir, "calibs/camera11_0_compressed.json")
        calib_img3d = IMG3D(json.load(open(calib_file, "r")))

        pgt_dir = os.path.join(scene_dir, self.output_label_dir)
        if os.path.exists(pgt_dir):
            shutil.rmtree(pgt_dir)
        os.makedirs(pgt_dir)

        visualizer = LaneVisualizer()

        # import pdb; pdb.set_trace()
        video_writer = cv2.VideoWriter(os.path.join(scene_dir, f"{self.output_label_dir}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
        out_vis_dir = os.path.join(scene_dir, self.output_label_vis_dir)
        if os.path.exists(out_vis_dir):
            shutil.rmtree(out_vis_dir)
        os.makedirs(out_vis_dir) 
        
        for img_file in tqdm(img_files[::frame_step], desc="generate frame gt"):  # 限制显示的帧数
            img = cv2.imread(img_file)
            img = calib_img3d.img_remap(img)
            ts = int(os.path.splitext(os.path.basename(img_file))[0])
            pose = pose_db.get(ts + self.timeshift)
            if not pose.status:
                continue
                
            pose_img3d = pack_img3d_params(pose.data)
            tmp_tk_lanes = [transform_laneline_points_to_local(pose_img3d, lane) for lane in tk_lanes]
            # 过滤掉不在视野范围内的车道线
            tmp_tk_lanes = filter_range(tmp_tk_lanes, x_min, x_max, y_min, y_max, z_min, z_max)
            tmp_tk_lanes_res = tmp_tk_lanes
            
            lane_res = visualizer.visualize_tk_lanes_multiimg(
                [img], tmp_tk_lanes_res, [calib_img3d],
                x_range=[x_min, x_max],
                y_range=[y_min, y_max],
                z_range=[z_min, z_max],
                )
            if vis_window:
                cv2.imshow("lane_res", lane_res)
                cv2.waitKey(1)
            lane_res = cv2.resize(lane_res, (1280, 720))
            video_writer.write(lane_res)
            cv2.imwrite(os.path.join(out_vis_dir, os.path.basename(img_file)), lane_res)

            # tmp save json 
            pgt_type_path = os.path.join(pgt_dir, os.path.basename(img_file).replace(".jpg", ".json"))
            res = [line.to_dict() for line in tmp_tk_lanes_res]
            with open(pgt_type_path, "w") as f:
                json.dump(res, f, indent=4)