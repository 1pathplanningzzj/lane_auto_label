from shapely.geometry import Polygon, LineString, Point
import copy
import numpy as np
from typing import List, Any
from trunk_lane_devkit.data_type import LaneLine
from img3d import IMG3D
import json 
import cv2
from scipy.optimize import linear_sum_assignment

def distrance(line1, line2, type=""):
    """
    计算两条线之间的距离
    """
    line1 = LineString(line1)
    line2 = LineString(line2)
    return line1.distance(line2)



def merge_type(tk_lanes: List[LaneLine], img3d_inst:IMG3D, pgt_lanes: List[LaneLine], vis=False):
    """
    tk_lanes: pgt 3d
    img3d_inst: img3d instance
    pgt_lanes: pgt 2d
    """
    # proj 3d lane to 2d 
    lanes_pts2d = []
    for tk_lane in tk_lanes:
        pts3d = np.array(tk_lane.get_pts()).T
        pts2d = []
        # get 2d projections
        pc_cam = img3d_inst.car2cam(pts3d)
        img_arr, valid_mask = img3d_inst.cam2img(pc_cam)
        for pt, mask in zip(img_arr, valid_mask):
            if mask and pt[0] > 0 and pt[0] < 1280 and pt[1] > 0 and pt[1] < 720:
                pts2d.append([pt[0], pt[1]])
        lanes_pts2d.append(np.array(pts2d, dtype=np.int32))
        
    # get pgt 2d lane 
    pgt_lanes_pts2d = [np.array(pgt_lane.get_pts(), dtype=np.int32).T for pgt_lane in pgt_lanes]
    
    # do matching 
    matches, cost_matrix = match_lane(lanes_pts2d, pgt_lanes_pts2d)

    # Draw matched lanes on image
    img = np.ones((720, 1280, 3), dtype=np.uint8)*255  # Fixed image dimensions
    
    if vis:
        # Draw pgt lanes in red
        for lane in pgt_lanes_pts2d:
            if len(lane) >= 2:  # Need at least 2 points to draw a line
                for i in range(len(lane)-1):
                    pt1 = tuple(lane[i][:2])
                    pt2 = tuple(lane[i+1][:2]) 
                    cv2.line(img, pt1, pt2, (0,0,255), 2)  # Red color
            
                    
        # Draw projected 3D lanes in green
        for lane in lanes_pts2d:
            if len(lane) >= 2:
                for i in range(len(lane)-1):
                    pt1 = tuple(lane[i][:2])
                    pt2 = tuple(lane[i+1][:2])
                    cv2.line(img, pt1, pt2, (0,255,0), 2)  # Green color
                    
        # Draw correspondence info from matches
        for idx, (i, j) in enumerate(matches):
            # Draw text for projected 3D lane (green)
            if len(lanes_pts2d[i]) > 0:
                pt = tuple(lanes_pts2d[i][0][:2])
                cv2.putText(img, f"m-{idx}: 3D-{i} cost: {cost_matrix[i,j]:.2f}", pt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 128, 0), 2)
            # Draw text for pgt 2D lane (red)
            if len(pgt_lanes_pts2d[j]) > 0:
                pt = tuple(pgt_lanes_pts2d[j][0][:2])
                cv2.putText(img, f"m-{idx}: 2D-{j} cost: {cost_matrix[i,j]:.2f}", pt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 128), 2)

        # Display the image
        cv2.imshow("Lane Matching", img)
        cv2.waitKey(10)

    # update the lane type 
    for i, j in matches:
        tk_lanes[i]._line_type = pgt_lanes[j]._line_type

    # Check if all tk_lanes have matches
    matched_3d_indices = [i for i, j in matches]
    for i in range(len(tk_lanes)):
        if i not in matched_3d_indices:
            return False, None, img if vis else None
    
    # update the lane type 
    for i, j in matches:
        tk_lanes[i]._line_type = pgt_lanes[j]._line_type

    return True, tk_lanes, img if vis else None


def dist(line1, line2):
    """
    计算两条线之间的距离
    """
    line1 = LineString(line1)
    line2 = LineString(line2)
    return line1.distance(line2)


def match_lane(lanes1, lanes2):
    """
    lanes1: np.array(), shape: (num_lanes1, N, 2)
    lanes2: np.array(), shape: (num_lanes2, M, 2)
    """
    """
    使用匈牙利算法匹配两组车道线
    
    参数:
        lanes1: 第一组车道线点集, shape (num_lanes1, N, 2)
        lanes2: 第二组车道线点集, shape (num_lanes2, M, 2)
        
    返回:
        matches: 匹配结果列表, 每个元素为(idx1, idx2)表示lanes1[idx1]与lanes2[idx2]匹配
    """
    # 计算距离矩阵
    num_lanes1 = len(lanes1)
    num_lanes2 = len(lanes2)
    cost_matrix = np.zeros((num_lanes1, num_lanes2))
    
    # 计算每对车道线之间的距离
    for i in range(num_lanes1):
        for j in range(num_lanes2):
            # 计算两条车道线之间的平均距离
            lane1 = lanes1[i]
            lane2 = lanes2[j]
            
            cost_matrix[i,j] = dist(lane1, lane2)
    
    # 使用匈牙利算法进行匹配
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # 过滤掉距离过大的匹配
    matches = []
    for i, j in zip(row_ind, col_ind):
        if cost_matrix[i,j] < 50:  # 距离阈值
            matches.append((i,j))
            
    return matches, cost_matrix
    

if __name__ == "__main__":
    import os 
    pgt3d_dir = "/mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/trunk_label_ld_3d"
    pgt2d_dir = "/mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/trunk_label_ld_2d"
    img3d_inst = IMG3D(json.load(open(os.path.join(pgt3d_dir, "../calibs/camera11_0_compressed.json"), "r")))
    out_pgt3d_dir = "/mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/trunk_label_ld_3d_pgt"
    os.makedirs(out_pgt3d_dir, exist_ok=True)
    
    files = sorted([os.path.join(pgt3d_dir, f) for f in os.listdir(pgt3d_dir) if f.endswith(".json")])
    success_num = 0

    video_writer = cv2.VideoWriter(os.path.join(out_pgt3d_dir, "../lane_matching.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), 10, (1280, 720))
    for pgt3d_path in files:
        pgt2d_path = pgt3d_path.replace(pgt3d_dir, pgt2d_dir)
        if not os.path.exists(pgt2d_path):
            print(f"pgt2d_path {pgt2d_path} not exists")
            continue
        tk_lanes = json.load(open(pgt3d_path, "r"))
        tk_lanes = [LaneLine.from_dict(tk_lane) for tk_lane in tk_lanes]
        pgt_lanes = json.load(open(pgt2d_path, "r"))
        pgt_lanes = [LaneLine.from_dict(pgt_lane) for pgt_lane in pgt_lanes]

        res, tk_lanes, vis_img = merge_type(tk_lanes, img3d_inst, pgt_lanes, vis=True)
        if res:
            out_path = pgt3d_path.replace(pgt3d_dir, out_pgt3d_dir)
            res = [tk_lane.to_dict() for tk_lane in tk_lanes]
            json.dump(res, open(out_path, "w"), indent=4)
            # print("merge success")
            success_num += 1
            video_writer.write(vis_img)
        else:
            print("merge failed")
    video_writer.release()
    print(f"success_num: {success_num}/{len(files)}")
