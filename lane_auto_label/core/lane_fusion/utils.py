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
import concurrent.futures
from scipy.spatial import KDTree
from scipy.stats import linregress

from trunk_lane_devkit.visualizer import LaneVisualizer


def distance(line1, line2, type="hausdorff", percentage=0.8):
    """
    计算两条线之间的距离
    支持2D和3D点集，使用Hausdorff距离或百分比Chamfer距离
    """
    line1 = np.asarray(line1)
    line2 = np.asarray(line2)
    if len(line1) == 0 or len(line2) == 0:
        return float('inf')
    if line1.shape[1] == 3 and line2.shape[1] == 3:
        line1_2d = line1[:, :2]
        line2_2d = line2[:, :2]
    else:
        line1_2d = line1
        line2_2d = line2
    try:
        if type == "percent_chamfer":
            return percent_chamfer_distance(line1_2d, line2_2d, percentage)
        else:
            return hausdorff_distance(line1_2d, line2_2d)
    except Exception as e:
        print(f"计算距离时出错: {e}")
        return float('inf')

# 计算重叠度
def calculate_overlap(set1, set2, threshold=0.5):
    """计算两个点集的重叠度"""
    overlap_count = 0
    for point in set1:
        distances = np.linalg.norm(set2 - point, axis=1)
        if np.min(distances) < threshold:
            overlap_count += 1
    return overlap_count / len(set1) if len(set1) > 0 else 0


def hausdorff_distance(set1, set2):
    """计算两个点集之间的Hausdorff距离"""
    min_distances_1_to_2 = []
    for point in set1:
        distances = np.linalg.norm(set2 - point, axis=1)
        min_distances_1_to_2.append(np.min(distances))
    
    min_distances_2_to_1 = []
    for point in set2:
        distances = np.linalg.norm(set1 - point, axis=1)
        min_distances_2_to_1.append(np.min(distances))
    
    return max(np.max(min_distances_1_to_2), np.max(min_distances_2_to_1))


def percent_chamfer_distance(set1, set2, percentage=0.8):
    """
    计算两个点集之间的百分比Chamfer距离
    
    参数:
    set1: 第一个点集
    set2: 第二个点集  
    percentage: 百分比，默认0.8，表示选取前80%的最小距离
    
    返回:
    distance: 百分比Chamfer距离
    """
    if len(set1) == 0 or len(set2) == 0:
        return float('inf')
    
    # 计算set1中每个点到set2中所有点的距离，取最小值
    min_distances_1_to_2 = []
    for point in set1:
        distances = np.linalg.norm(set2 - point, axis=1)
        min_distances_1_to_2.append(np.min(distances))
    
    # 计算set2中每个点到set1中所有点的距离，取最小值
    min_distances_2_to_1 = []
    for point in set2:
        distances = np.linalg.norm(set1 - point, axis=1)
        min_distances_2_to_1.append(np.min(distances))
    
    # 对距离进行排序，选取前percentage%的最小距离
    min_distances_1_to_2.sort()
    min_distances_2_to_1.sort()
    
    # 计算选取的数量
    num_1 = max(1, int(len(min_distances_1_to_2) * percentage))
    num_2 = max(1, int(len(min_distances_2_to_1) * percentage))
    
    # 计算平均距离
    avg_dist_1_to_2 = np.mean(min_distances_1_to_2[:num_1])
    avg_dist_2_to_1 = np.mean(min_distances_2_to_1[:num_2])
    
    # 返回两个方向的平均距离
    return (avg_dist_1_to_2 + avg_dist_2_to_1) / 2.0


def overlap_with_same_direction_distance(set1, set2, min_overlap_pt_num=5, direction_threshold=0.9):
    """
    简化的重叠方向距离计算 - 基于匹配点对计算方向
    
    参数:
    set1: 第一个点集 (N x 2 或 N x 3 的数组)
    set2: 第二个点集 (M x 2 或 M x 3 的数组)
    min_overlap_pt_num: 最小匹配点数要求
    direction_threshold: 方向相似性阈值 (余弦值)
    
    返回:
    composite_score: 组合相似度评分 (0-1, 值越大表示越相似)
    """
    if len(set1) < 2 or len(set2) < 2:
        return float('inf')
    

    # 确保点集是二维的 (N x 2)
    set1_2d = set1[:, :2] if set1.ndim > 2 and set1.shape[2] > 2 else set1
    set2_2d = set2[:, :2] if set2.ndim > 2 and set2.shape[2] > 2 else set2
    
    # 计算双向最近邻
    kdtree1 = KDTree(set1_2d)
    kdtree2 = KDTree(set2_2d)
    
    # 从set1到set2的最近邻
    dist1, idx1 = kdtree2.query(set1_2d, k=1)
    
    # 从set2到set1的最近邻
    dist2, idx2 = kdtree1.query(set2_2d, k=1)
    
    # 存储有效的匹配点对
    match_points_set1 = []  # set1中匹配点的索引
    match_points_set2 = []  # set2中匹配点的索引
    match_distances = []    # 匹配点对的距离
    
    # 收集相互一致的匹配点对
    for i, j in enumerate(idx1):
        if idx2[j] == i:  # 检查是否相互最近
            match_points_set1.append(i)
            match_points_set2.append(j)
            match_distances.append(dist1[i])
    
    num_matches = len(match_points_set1)
    
    # 检查是否满足最小匹配数
    if num_matches < min_overlap_pt_num:
        return float('inf')
    
    # 从匹配点集中提取点的位置
    match_pts_set1 = set1_2d[match_points_set1] if num_matches > 0 else np.array([])
    match_pts_set2 = set2_2d[match_points_set2] if num_matches > 0 else np.array([])
    
    # 计算匹配点集的平均距离
    avg_distance = np.mean(match_distances) if match_distances else float('inf')
    
    # 计算匹配点集的方向相似度
    direction_similarity = 0.0
    
    if num_matches >= 3:  # 至少3个点才能拟合直线
        # 为set1的匹配点集计算方向
        try:
            slope1, _, _, _, _ = linregress(match_pts_set1[:, 0], match_pts_set1[:, 1])
            direction1 = np.array([1.0, slope1])
            direction1 /= np.linalg.norm(direction1)  # 归一化
        except:
            direction1 = np.array([1.0, 0.0])
        
        # 为set2的匹配点集计算方向
        try:
            slope2, _, _, _, _ = linregress(match_pts_set2[:, 0], match_pts_set2[:, 1])
            direction2 = np.array([1.0, slope2])
            direction2 /= np.linalg.norm(direction2)  # 归一化
        except:
            direction2 = np.array([1.0, 0.0])
        
        # 计算方向相似度 (余弦相似度)
        direction_similarity = np.dot(direction1, direction2)
    
    # 计算匹配点比例
    match_ratio = min(1.0, num_matches / max(len(set1), len(set2)))
    
    # 组合相似度评分 - 综合考虑距离、方向相似度和匹配比例
    # 距离因子 (距离越小越好)
    distance_factor = np.exp(-avg_distance) if avg_distance < float('inf') else 0.0
    
    # 方向因子
    direction_factor = direction_similarity if direction_similarity > 0 else 0.0
    
    # 匹配点比例因子
    ratio_factor = match_ratio
    
    # 加权组合得分
    weights = [0.4, 0.4, 0.2]  # 距离权重, 方向权重, 比例权重
    composite_score = (distance_factor * weights[0] + 
                       direction_factor * weights[1] + 
                       ratio_factor * weights[2])
    
    # 考虑方向相似性阈值
    if direction_factor < direction_threshold:
        composite_score *= 0.3  # 方向不满足阈值时严重惩罚
    
    # 归一化到0-1范围
    composite_score = max(0.0, min(1.0, composite_score))
    
    # 转换为距离（相似度越高，距离越小）
    return 1.0 - composite_score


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
    res_lane_lines = []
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
        if len(valid_pts)==0:
            continue
        res_lane_lines.append(lane_lines[idx])
    return res_lane_lines

def trans2d_to_3d(lane_lines: List[LaneLine], pcd: np.ndarray, img3d_inst: IMG3D, distance_threshold=10):
    """
    使用KDTree和批处理实现2D车道线到3D的转换
    
    优化点：
    1. 使用KDTree进行图像平面空间索引
    2. 批量处理所有2D点而非逐个处理
    3. 减少投影和过滤步骤的计算开销
    """
    res_lanes = []  # with 3d points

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
    if len(pts3d_img) == 0:
        return res_lanes
    kdtree = KDTree(pts3d_img[:, :2])
    
    all_lane_points_2d = []
    lane_line_mapping = {}
    point_counter = 0
    for lane_idx, lane in enumerate(lane_lines):
        pts2d = np.array(lane.get_pts()).T[:,:2]
        if len(pts2d) > 0:
            all_lane_points_2d.extend(pts2d)
            lane_line_mapping[lane_idx] = (point_counter, point_counter + len(pts2d))
            point_counter += len(pts2d)
    if not all_lane_points_2d:
        return res_lanes
    
    all_lane_points_2d = np.array(all_lane_points_2d)
    
    dists, indices = kdtree.query(all_lane_points_2d, k=1, distance_upper_bound=distance_threshold)
    
    valid_matches = dists <= distance_threshold
    
    for lane_idx, lane in enumerate(lane_lines):
        if lane_idx not in lane_line_mapping:
            continue
            
        start_idx, end_idx = lane_line_mapping[lane_idx]
        lane_points = np.array(lane.get_pts()).T[:,:2]
        new_pts = []
        
        for i in range(len(lane_points)):
            global_idx = start_idx + i
            
            if valid_matches[global_idx]:
                pcd_idx = indices[global_idx]
                matched_pt = pts3d[pcd_idx]
                new_pts.append(LinePt(matched_pt[0], matched_pt[1], matched_pt[2]))
        lane._pts = new_pts
        if len(new_pts) > 2:
            res_lanes.append(lane)
    
    return res_lanes

def trans3d_to_3d(lane_lines: List[LaneLine], pcd: np.ndarray, img3d_inst, distance_threshold=0.5, z_tolerance=0.1):
    """
    使用KDTree和批处理进行车道线点与激光雷达点的匹配
    
    1. 使用KDTree进行空间索引
    2. 批量处理所有车道点而非逐个处理
    3. 使用并行计算加速
    4. 添加高度过滤和最近点搜索
    """
    if pcd.size == 0:
        return lane_lines
    
    pts3d = pcd[:, :3]  # N x 3 points
    
    # 创建KDTree空间索引（仅使用XY坐标）
    kdtree = KDTree(pts3d[:, :2])
    
    # 收集所有车道点（仅XY）
    all_lane_points = []
    lane_index_mapping = {}
    
    current_offset = 0
    for i, lane in enumerate(lane_lines):
        lane_pts = np.array(lane.get_pts()).T[:,:2]
        if len(lane_pts) > 0:
            all_lane_points.append(lane_pts)
            # 记录每条车道线的点索引：点数量和起始偏移
            lane_index_mapping[i] = (len(lane_pts), current_offset)
            current_offset += len(lane_pts)
    
    if not all_lane_points:
        return lane_lines

    # 批量查询所有车道点
    lane_points_xy = np.vstack(all_lane_points)
    # 批量查询最近点（返回索引和距离）
    distances, indices = kdtree.query(lane_points_xy, k=1, distance_upper_bound=distance_threshold)
    # 并行处理：为每个车道点找到最佳匹配
    def process_point(idx):
        if distances[idx] > distance_threshold:
            return None
        
        point_xy = lane_points_xy[idx]
        # 候选点：在XY阈值内的点
        candidate_indices = kdtree.query_ball_point(point_xy, distance_threshold)
        
        if not candidate_indices:
            return None
        
        candidate_points = pts3d[candidate_indices]
        candidate_z = candidate_points[:, 2]
        
        # 找到高度最接近的点
        min_z_diff = float('inf')
        best_z_idx = candidate_indices[0]
        
        # 如果有高度约束，使用原始Z值作为参考
        original_z = point_xy[2] if len(point_xy) > 2 else None
        
        for j, cand_z in enumerate(candidate_z):
            # 如果有原始高度参考，优先选择高度相近的点
            if original_z is not None:
                z_diff = abs(cand_z - original_z)
                if z_diff < z_tolerance and z_diff < min_z_diff:
                    min_z_diff = z_diff
                    best_z_idx = candidate_indices[j]
        
        return idx, best_z_idx
    
    # 使用多线程处理
    with concurrent.futures.ThreadPoolExecutor() as executor:
        results = list(executor.map(process_point, range(len(lane_points_xy))))
    
    # 重建匹配结果映射
    match_mapping = {}
    for result in results:
        if result:
            global_idx, pcd_idx = result
            match_mapping[global_idx] = pcd_idx

    # 更新每条车道线的点
    for lane_idx, lane in enumerate(lane_lines):
        if lane_idx not in lane_index_mapping:
            continue
        
        point_count, point_offset = lane_index_mapping[lane_idx]
        new_pts = []
        
        for i in range(point_count):
            global_idx = point_offset + i
            if global_idx in match_mapping:
                p = pts3d[match_mapping[global_idx]]
                new_pts.append(LinePt(p[0], p[1], p[2]))
        lane._pts = new_pts
    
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
