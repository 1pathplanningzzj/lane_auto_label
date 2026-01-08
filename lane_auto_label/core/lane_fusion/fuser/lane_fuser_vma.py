
from typing import Tuple, List, Dict
import os 
import argparse
import logging
from typing import List, Tuple
import json
import numpy as np
import shutil
import cv2
import csv
from tqdm import tqdm

from shapely.ops import substring
from shapely.geometry import LineString
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import networkx as nx

from trajdb import PoseDB
from img3d import IMG3D
from trunk_lane_devkit.data_type import *
from trunk_lane_devkit.visualizer import LaneVisualizer
from trunk_lane_devkit.utils import pack_img3d_params, \
    transform_laneline_points_to_local, transform_laneline_points_to_global
from lane_autolabel_vma.generator import VMADataGenerator
from lane_autolabel_vma.utils import transform_line_coord_2d

from lane_auto_label.core.lane_fusion.utils import filter_range, distance, calculate_overlap, overlap_with_same_direction_distance
from lane_auto_label.core.lane_fusion.fuser import LaneFusionBase
from lane_auto_label.utils.utils import chamfer_distance, douglas_peucker_nd_weighted
from lane_auto_label.utils.tk_line_utils import assemble_frameinfo_from_insts

class LaneFusionVMA(LaneFusionBase):
    color_dict = {
        0: (0, 255, 0),
        1: (0, 0, 255),
        2: (255, 0, 0),
    }
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.timeshift = kwargs.get("timeshift", 0)
        self.interp_interval = kwargs.get("interp_interval")
        
        self.output_label_dir = kwargs.get("output_label_dir", None)
        self.output_label_vis_dir = kwargs.get("output_label_vis_dir", None)
        
    def remove_overlapped_lines(self,
                                lines_tk: List[TrafficLine], 
                                dist_thresh, # [m]
                                ):
        """
        Use [chamfer dist] to determine whether overlaps or not
        and remove those lines (mainly for short line)
        """
        lines = [np.array(line.get_pts()).T for line in lines_tk]
        line_num = len(lines)
        
        dist_mat = 1e6 * np.ones((line_num, line_num))
        for i in range(line_num):
            target = lines[i]
            for j in range(line_num):
                dist = chamfer_distance(target, lines[j], method="single")
                dist_mat[i][j] = dist
                
        row_min = dist_mat.min(axis=1)
        overlapped = np.where(row_min < dist_thresh)[0]
        if len(overlapped) > 0:
            logging.warning(f"Remove {len(overlapped)} overlapped line(s)! ")
        
        res = [lines_tk[i] for i in range(line_num) if i not in overlapped]
        return res
    
    def _match_line_endpoints(self, endpoints, intersect_thresh, matching_method="end->start"):
        endpoint_type_1, endpoint_type_2 = matching_method.split("->")
        endpoints_1 = [pt for pt in endpoints if pt[-1] == endpoint_type_1]
        endpoints_2 = [pt for pt in endpoints if pt[-1] == endpoint_type_2]
        
        endpoints_1_loc = [pt[0] for pt in endpoints_1]
        endpoints_2_loc = [pt[0] for pt in endpoints_2]
        tree = cKDTree(endpoints_2_loc)
        dists, indices = tree.query(endpoints_1_loc, k=1)
        
        ids = np.where(dists < intersect_thresh)[0]
        pairs = [(endpoints_1[id], endpoints_2[indices[id]]) for id in ids \
            if endpoints_1[id][1] != endpoints_2[indices[id]][1]]
        
        return pairs
    
    def _group_connected_pairs(self, pairs):
        """ Group endpoints that share the same "start" or "end" id
        
        Args:
            pairs (tuple): (pt, id, "start"/"end")
        """
        G = nx.Graph()
        G.add_nodes_from(range(len(pairs)))  # 每个pair是一个节点
        
        start_map, end_map = {}, {}
        for i, pair in enumerate(pairs):
            start_id = pair[0][1]
            end_id = pair[1][1]
            
            if start_id in start_map:
                G.add_edge(i, start_map[start_id])
            start_map[start_id] = i
            
            if end_id in end_map:
                G.add_edge(i, end_map[end_id])
            end_map[end_id] = i
        
        grouped_pairs = []
        for comp in nx.connected_components(G):
            seen = set()
            unique_elements = []
            for i in comp:
                for elem in pairs[i]:
                    key = elem[1] # line id
                    if key not in seen:
                        seen.add(key)
                        unique_elements.append(elem)
            grouped_pairs.append(unique_elements)
        
        return grouped_pairs
    
    def _refine_line(self, line, center, endpoint_type, cosine_thresh):
        if endpoint_type == "end":
            line = line[::-1] # temporally reverse
            
        cur_idx = 0
        refined = False
        while cur_idx < len(line) - 1:
            # if np.linalg.norm(line[cur_idx] - center) > dist_thresh:
            #     break 
            v1 = line[cur_idx + 1] - line [cur_idx]
            v2 = line[cur_idx] - center
            cosine = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            if cosine > cosine_thresh:
                refined = True
                break
            cur_idx += 1
            
        if refined:
            line = np.vstack([center, line[cur_idx:]])
        else:
            line = np.vstack([center, line])
            logging.warning("Refining line failed!")
        
        if endpoint_type == "end":
            line = line[::-1] # reverse again
            
        return line
                
    def _refine_lines_from_endpoint(self,
                                   lines, 
                                   grouped_pairs,
                                   cosine_thresh=0.8660, # 30 deg
                                   ):
        for grouped_pair in grouped_pairs:
            endpoints_loc = [pt[0] for pt in grouped_pair]
            center = np.mean(endpoints_loc, axis=0)
            
            for endpoint in grouped_pair:
                line_id = endpoint[1]
                line = lines[line_id]
                endpoint_type = endpoint[2]
                
                line = self._refine_line(line, center, endpoint_type, cosine_thresh)
                lines[line_id] = line
                
        return lines
    
    def _refine_lines_from_overlap(self, lines, overlap_thresh, cosine_thresh):
        
        pairs = []
        for i in range(len(lines)):
            for j in range(i, len(lines)):
                if i == j:
                    continue
                
                li = lines[i]
                lj = lines[j]
                li_shapely = LineString(li[:, :2])
                lj_shapely = LineString(lj[:, :2])
                
                buffer_r = 0.1 # [m], polygon as 0.2 * len_line
                inter_geom = li_shapely.buffer(buffer_r).intersection(lj_shapely.buffer(buffer_r))
                overlap_len = inter_geom.area / buffer_r / 2
                
                if overlap_len > overlap_thresh:
                    ## determine the overlapping end
                    # assume start: i -> end: j
                    line_start_i = substring(
                        li_shapely, 0, min(li_shapely.length, overlap_len))
                    line_end_j = substring(
                        lj_shapely, max(lj_shapely.length - overlap_len, 0), lj_shapely.length)
                    dist = chamfer_distance(np.array(line_start_i.coords), np.array(line_end_j.coords))
                    # import pdb; pdb.set_trace()
                    if dist < self.interp_interval * 4:
                        center = (li[0] + lj[-1]) / 2
                        lines[i] = self._refine_line(li, center, "start", cosine_thresh)
                        lines[j] = self._refine_line(lj, center, "end", cosine_thresh)
                        
                        pairs.append([
                            (lines[i][0], i, "start"),
                            (lines[j][-1], j, "end")
                        ])
                    else:
                        # assume start: j -> end: i
                        line_start_j = substring(
                            lj_shapely, 0, min(lj_shapely.length, overlap_len))
                        line_end_i = substring(
                            li_shapely, max(li_shapely.length - overlap_len, 0), li_shapely.length)
                        dist = chamfer_distance(np.array(line_start_j.coords), np.array(line_end_i.coords))
                        # import pdb; pdb.set_trace()
                        if dist < self.interp_interval * 4:
                            center = (li[-1] + lj[0]) / 2
                            lines[i] = self._refine_line(li, center, "end", cosine_thresh)
                            lines[j] = self._refine_line(lj, center, "start", cosine_thresh)
                            
                            pairs.append([
                                (lines[j][0], j, "start"),
                                (lines[i][-1], i, "end")
                            ])
                        else:
                            logging.warning("Refining ovelapping lines failed!")
                            
        return lines, pairs
    
    def refine_intersecting_lines(self,
                                    lines_tk: List[TrafficLine],
                                    intersect_thresh=0.5, # [m],
                                    refine_cosine_thresh=0.8660,
                                    refine_overlap_thresh=2, # [m]
                                    ):
        """ Refine the endpoints from the intersecting lines
        A few assumptions:
        (a) lines are along the vehicle proceeding direction 
        (b) no same-type lines intersect (all being fused or removing)
        (c) tbc.
        """
        lines = [np.array(line_tk.get_pts()).T for line_tk in lines_tk] # [N, 3]
        line_types = [line_tk._line_type for line_tk in lines_tk]
        
        endpoints = []
        for i, line in enumerate(lines):
            endpoints.append((line[0], i, 'start'))
            endpoints.append((line[-1], i, 'end'))
        
        ''' [I] Refine endpoint for nearby intersecting endpoints '''
        pairs_intersect = self._match_line_endpoints(endpoints, intersect_thresh, matching_method="end->start")
        grouped_pairs = self._group_connected_pairs(pairs=pairs_intersect)
        lines = self._refine_lines_from_endpoint(lines, grouped_pairs, refine_cosine_thresh)
        
        ''' [II] Refine endpoint for end-overlapping lines '''
        lines, pairs_overlap = self._refine_lines_from_overlap(lines, refine_overlap_thresh, refine_cosine_thresh)
        
        ''' [III] Merge & Assign id '''
        # todo(rui)
        connections = pairs_intersect + pairs_overlap
        # lines, connections = self._merge_line_with_same_type(lines, connections)
        # lines = self._assign_id(lines, connections)
        
        res = []
        for i in range(len(lines)):
            line_tk = lines_tk[i]
            line_tk.update_pts(lines[i])
            line_tk._id = i # !: [temp]: simply assign id
            res.append(line_tk)
        
        return res
    
    def sparsificate_lines(
        self,
        lines_tk: List[TrafficLine],
        dist_thresh: float,
        weights: List,
        ):
        
        # from matplotlib import pyplot as plt
        # plt.figure(figsize=(20, 16), dpi=300)
        # cmap = plt.get_cmap("tab20")
        # colors = [cmap(i) for i in np.linspace(0, 1, len(lines_tk))]
        
        insts = []
        for i, line_tk in enumerate(lines_tk):
            line = np.array(line_tk.get_pts()).T
            line_sparse = douglas_peucker_nd_weighted(line, dist_thresh, weights)
            line_tk.update_pts(line_sparse)
            insts.append(line_tk)
            
        #     plt.plot(line[:, 0], line[:, 1], color=colors[i], linestyle="-", linewidth=2, alpha=0.5)
        #     plt.plot(line_sparse[:, 0], line_sparse[:, 1], color=colors[i], linestyle="--", linewidth=1,)
        #     plt.scatter(line_sparse[:, 0], line_sparse[:, 1], c=colors[i], marker='o')
            
        # plt.savefig("sparse.jpg")
        # plt.close()
        # import pdb; pdb.set_trace()
        
        return insts
    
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
                              lines_tk: List[TrafficLine],
                              vis_output_dir):
        """vis overall static map and save the global pseudo gt
        """
        
        lines = [np.array(line.get_pts()).T for line in lines_tk] # [..., N, 3]
        show_color_dict = LaneVisualizer._show_color_dict
        colors4cv2 = [show_color_dict[line._line_type] for line in lines_tk]
        colors4plt = [(x[2]/255, x[1]/255, x[0]/255) for x in colors4cv2]
        
        plt.figure(figsize=(16, 12), dpi=300)
        for line, color in zip(lines, colors4plt):
            plt.plot(line[:, 0], line[:, 1], c=color, alpha=0.4, lw=1)
            
            # draw line points
            plt.scatter(line[:, 0], line[:, 1], c=color, alpha=0.3, s=1)
            start, end = line[0], line[-1]
            plt.scatter(start[0], start[1], c="black", s=2)
            plt.scatter(end[0], end[1],
                        facecolors='none', edgecolors='black',
                        s=8, linewidths=1)

        plt.xlabel("x")
        plt.ylabel("y")
        plt.savefig(vis_output_dir+"/autolabel_res_plain.jpg")
        plt.close()
        
        static_map_annot_path = vis_output_dir + "/autolabel_res_annot.json"
        frameinfo = assemble_frameinfo_from_insts(lines_tk)
        with open(static_map_annot_path, "w") as f:
            json.dump(frameinfo.to_dict(), f, indent=4)
    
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
                              tk_lanes: List[TrafficLine], 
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

        if self.output_label_dir is not None:
            pgt_dir = os.path.join(scene_dir, self.output_label_dir)
            if os.path.exists(pgt_dir):
                shutil.rmtree(pgt_dir)
            os.makedirs(pgt_dir)
        else:
            pgt_dir = None

        visualizer = LaneVisualizer()
        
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
            if pgt_dir is not None:
                pgt_type_path = os.path.join(pgt_dir, os.path.basename(img_file).replace(".jpg", ".json"))
                frameinfo = assemble_frameinfo_from_insts(tmp_tk_lanes_res)
                with open(pgt_type_path, "w") as f:
                    json.dump(frameinfo.to_dict(), f, indent=4)