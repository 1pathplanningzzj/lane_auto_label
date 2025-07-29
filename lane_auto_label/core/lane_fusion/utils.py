from shapely.geometry import Polygon, LineString, Point
import copy
import numpy as np
from typing import List, Any
from trunk_lane_devkit.data_type import LaneLine, LinePt, LaneLineType
from img3d import IMG3D
import json 
import cv2
import random
from scipy.optimize import linear_sum_assignment
from trunk_lane_devkit.visualizer import LaneVisualizer


def distance(line1, line2, type=""):
    """
    计算两条线之间的距离
    """
    line1 = LineString(line1)
    line2 = LineString(line2)
    return line1.distance(line2)

def merge_type(lanes3d: List[LaneLine], lanes2d: List[LaneLine], img3d_inst:IMG3D, vis=False, img=None):
    """
    lanes3d: pgt 3d
    img3d_inst: img3d instance
    lanes2d: pgt 2d
    """
    # proj 3d lane to 2d 
    lanes3d_pts2d = []
    for lane3d in lanes3d:
        pts3d = np.array(lane3d.get_pts()).T
        pts2d = []
        # get 2d projections
        pc_cam = img3d_inst.car2cam(pts3d)
        img_arr, valid_mask = img3d_inst.cam2img(pc_cam)
        for pt, mask in zip(img_arr, valid_mask):
            if mask and pt[0] > 0 and pt[0] < 1280 and pt[1] > 0 and pt[1] < 720:
                pts2d.append([pt[0], pt[1]])
        lanes3d_pts2d.append(np.array(pts2d, dtype=np.int32))
        
    # get pgt 2d lane 
    lanes2d_pts2d = [np.array(lane2d.get_pts(), dtype=np.int32).T for lane2d in lanes2d]
    
    # do matching 
    matches, cost_matrix = match_lane(lanes3d_pts2d, lanes2d_pts2d)

    if vis:
        if img is None:
            img = np.ones((720, 1280, 3), dtype=np.uint8)*255  # Fixed image dimensions
        
        # Draw correspondence info from matches
        for idx, (i, j) in enumerate(matches):
            color = (255, 0, 0)
            # color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            # Draw text for projected 3D lane (green)
            if len(lanes3d_pts2d[i]) > 0:
                pt = tuple(lanes3d_pts2d[i][0][:2])
                cv2.putText(img, f"m-{idx}: 3D-{i} cost: {cost_matrix[i,j]:.2f}", pt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 128, 0), 2)
                if len(lanes3d_pts2d[i]) >= 2:
                    for idx in range(len(lanes3d_pts2d[i])-1):
                        pt1 = tuple(lanes3d_pts2d[i][idx][:2])
                        pt2 = tuple(lanes3d_pts2d[i][idx+1][:2])
                        cv2.line(img, pt1, pt2, color, 3)  
            # Draw text for pgt 2D lane (red)
            if len(lanes2d_pts2d[j]) > 0:
                pt = tuple(lanes2d_pts2d[j][0][:2])
                if len(lanes2d_pts2d[j]) >= 2:  # Need at least 2 points to draw a line
                    for idx in range(len(lanes2d_pts2d[j])-1):
                        pt1 = tuple(lanes2d_pts2d[j][idx][:2])
                        pt2 = tuple(lanes2d_pts2d[j][idx+1][:2]) 
                        cv2.line(img, pt1, pt2, color, 1)  # Red color
                cv2.putText(img, f"m-{idx}: 2D-{j} cost: {cost_matrix[i,j]:.2f}", pt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 128), 2)
        if len(lanes3d) > 0:
            for i in range(len(lanes3d)):
                if i not in [i for i, j in matches]:
                    color = (0, 0, 255)
                    cv2.putText(img, f"3D-{i}", tuple(lanes3d_pts2d[i][0][:2]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if len(lanes3d_pts2d[i]) >= 2:
                        for idx in range(len(lanes3d_pts2d[i])-1):
                            pt1 = tuple(lanes3d_pts2d[i][idx][:2])
                            pt2 = tuple(lanes3d_pts2d[i][idx+1][:2])
                            cv2.line(img, pt1, pt2, color, 1)
                    cv2.putText(img, f"3D-{i}", tuple(lanes3d_pts2d[i][0][:2]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if len(lanes2d) > 0:
            for j in range(len(lanes2d)):
                if j not in [j for i, j in matches]:
                    color = (0, 255, 0)
                    cv2.putText(img, f"2D-{j}", tuple(lanes2d_pts2d[j][0][:2]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if len(lanes2d_pts2d[j]) >= 2:
                        for idx in range(len(lanes2d_pts2d[j])-1):
                            pt1 = tuple(lanes2d_pts2d[j][idx][:2])
                            pt2 = tuple(lanes2d_pts2d[j][idx+1][:2])
                            cv2.line(img, pt1, pt2, color, 1)
                    cv2.putText(img, f"2D-{j}", tuple(lanes2d_pts2d[j][0][:2]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # # Display the image
        # cv2.imshow("Lane Matching", img)
        # cv2.waitKey(10)

    # update the lane type 
    for i, j in matches:
        lanes3d[i]._line_type = lanes2d[j]._line_type

    # Check if all-near tk_lanes have matches
    matched_3d_indices = [i for i, j in matches]
    for i in range(len(lanes3d)):
        if i not in matched_3d_indices:
            lanes3d[i]._line_type = LaneLineType.UNKNOWN

            # # check if the lane is near enough, if it is far, skip it
            # pts3d = np.array(lanes3d[i].get_pts()).T
            # minx = np.min(pts3d[:, 0])
            # if abs(minx) > 50:
            #     lanes3d[i]._line_type = LaneLineType.UNKNOWN
            # else:
            #     return False, None, img if vis else None
    
    # update the lane type that matched
    for i, j in matches:
        lanes3d[i]._line_type = lanes2d[j]._line_type

    return True, lanes3d, img if vis else None


def dist(line1, line2):
    """
    计算两条线之间的距离
    """
    if len(line1) <= 1 or len(line2) <= 1:
        return 10000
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
    try:
        # 检查成本矩阵是否包含有效值
        if np.all(np.isinf(cost_matrix)):
            print("警告: 成本矩阵中所有值都是无穷大，跳过匹配")
            return [], cost_matrix
        
        # 检查成本矩阵是否包含NaN值
        if np.any(np.isnan(cost_matrix)):
            print("警告: 成本矩阵包含NaN值，跳过匹配")
            return [], cost_matrix
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # 过滤掉距离过大的匹配
        matches = []
        for i, j in zip(row_ind, col_ind):
            if cost_matrix[i,j] < 50:  # 距离阈值
                matches.append((i,j))
                
    except Exception as e:
        print(f"匈牙利算法匹配失败: {e}")
        print("成本矩阵形状:", cost_matrix.shape)
        print("成本矩阵统计:", {
            'min': np.min(cost_matrix),
            'max': np.max(cost_matrix),
            'mean': np.mean(cost_matrix),
            'inf_count': np.sum(np.isinf(cost_matrix)),
            'nan_count': np.sum(np.isnan(cost_matrix))
        })
        return [], cost_matrix
            
    return matches, cost_matrix
    

def filter_range(lane_lines: List[LaneLine],
                    x_min: float = 10,
                    x_max: float = 20,
                    y_min: float = -10,
                    y_max: float = 10,
                    z_min: float = -1,
                    z_max: float = 1) -> List[LaneLine]:
    """过滤掉不在视野范围内的车道线"""
    for idx, lane_line in enumerate(lane_lines):
        pts = np.array(lane_line.get_pts()).T
        if pts.size == 0:
            continue
        # 筛选在范围内的点 - 新增Z坐标范围
        valid_mask = (pts[:, 0] > x_min) & (pts[:, 0] < x_max) & \
                        (pts[:, 1] > y_min) & (pts[:, 1] < y_max) & \
                        (pts[:, 2] > z_min) & (pts[:, 2] < z_max)
        valid_pts = pts[valid_mask]
        lane_lines[idx]._pts = [LinePt(x, y, z) for x, y, z in zip(valid_pts[:, 0], valid_pts[:, 1], valid_pts[:, 2])]
    
    return lane_lines


if __name__ == "__main__":
    import os 
    import sys
    dir_path = sys.argv[1]
    pgt3d_dir = os.path.join(dir_path, "lane_autolabel/trunk_label_ld_3d")
    pgt2d_dir = os.path.join(dir_path, "lane_autolabel/lane_infer_2d")  # 2d infer
    img_dir = os.path.join(dir_path, "img/camera11_0_compressed")
    img3d_inst = IMG3D(json.load(open(os.path.join(dir_path, "calibs/camera11_0_compressed.json"), "r")))
    out_pgt3d_dir = os.path.join(dir_path, "lane_autolabel/trunk_label_ld_3d_refine2d")
    os.makedirs(out_pgt3d_dir, exist_ok=True)
    
    lane_visualizer = LaneVisualizer()

    files = sorted([os.path.join(pgt3d_dir, f) for f in os.listdir(pgt3d_dir) if f.endswith(".json")])
    success_num = 0

    matching_video_writer = cv2.VideoWriter(os.path.join(out_pgt3d_dir, "../lane_matching.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), 10, (1280, 720))
    refine_video_writer = cv2.VideoWriter(os.path.join(out_pgt3d_dir, "../lane_refine.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), 10, (1280, 720))
    for pgt3d_path in files:
        pgt2d_path = pgt3d_path.replace(pgt3d_dir, pgt2d_dir)
        if not os.path.exists(pgt2d_path):
            print(f"pgt2d_path {pgt2d_path} not exists")
            continue
        lanes3d = json.load(open(pgt3d_path, "r"))
        lanes3d = [LaneLine.from_dict(lane) for lane in lanes3d]
        lanes2d = json.load(open(pgt2d_path, "r"))
        lanes2d = [LaneLine.from_dict(lane) for lane in lanes2d]

        img = cv2.imread(os.path.join(img_dir, os.path.basename(pgt3d_path).replace(".json", ".jpg")))
        res, lanes3d, vis_img = merge_type(lanes3d, lanes2d, img3d_inst, vis=True, img=img)
        if res:
            out_path = pgt3d_path.replace(pgt3d_dir, out_pgt3d_dir)
            res = [lane.to_dict() for lane in lanes3d]
            json.dump(res, open(out_path, "w"), indent=4)
            # print("merge success")
            success_num += 1
            matching_video_writer.write(vis_img)
            vis_img = lane_visualizer.visualize_tk_lanes_multiimg([img], lanes3d, [img3d_inst])
            vis_img = cv2.resize(vis_img, (1280, 720))
            refine_video_writer.write(vis_img)

        else:
            print("merge failed")
    matching_video_writer.release()
    print(f"success_num: {success_num}/{len(files)}")


def trans2d_to_3d(lane_lines: List[LaneLine], pcd: np.ndarray, img3d_inst: IMG3D):
    """将2D车道线转换为3D车道线"""
    # Project 3D points to 2D image plane
    pts3d = pcd[:, :3]  # N x 3 points

    pts3d_cam = img3d_inst.car2cam(pts3d)
    pts3d_img, mask = img3d_inst.cam2img(pts3d_cam)
    in_img = pts3d_img[:, 0] > 0 
    in_img = np.logical_and(in_img, pts3d_img[:, 0] < img3d_inst.cam_info['IMG_W'])
    in_img = np.logical_and(in_img, pts3d_img[:, 1] > 0)
    in_img = np.logical_and(in_img, pts3d_img[:, 1] < img3d_inst.cam_info['IMG_H'])
    mask = np.logical_and(mask, in_img)
    pts3d = pts3d[mask]
    pts3d_img = pts3d_img[mask]
    pts3d_img = pts3d_img.astype(np.int32)

    # # debug show 
    # img = np.ones((img3d_inst.cam_info['IMG_H'], img3d_inst.cam_info['IMG_W'], 3)) * 255
    # for pt in pts3d_img:
    #     img[pt[1], pt[0]] = 0
    # cv2.imshow("img", img)
    # cv2.waitKey(0)

    for i, lane in enumerate(lane_lines):
        pts2d = np.array(lane.get_pts()).T

        # Skip if no points
        if len(pts2d) == 0:
            # print(f"车道线 {i}: 原始2D点数为0")
            continue

        # For each 2D lane point, find closest projected 3D point
        new_pts = []
        for idx, pt2d in enumerate(pts2d):
            # Calculate distances to all 3D points
            dists = np.sqrt(np.sum((pts3d_img[:, :2] - pt2d[:2][None, :])**2, axis=1))
            
            # Find closest point within threshold
            min_idx = np.argmin(dists)
            min_dist = dists[min_idx]
            
            if min_dist < 10: # Distance threshold, unit pixel
                # Use 3D point Z value
                new_pt = LinePt(pts3d[min_idx, 0], pts3d[min_idx, 1], pts3d[min_idx, 2])
                new_pts.append(new_pt)
                
        # Update lane points with Z values
        lane._pts = new_pts

    return lane_lines
