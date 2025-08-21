import os 
import argparse
from typing import List, Tuple
import json
import numpy as np
import cv2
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
from trunk_lane_devkit import LaneLine, LinePt
from trunk_lane_devkit.utils import pack_img3d_params, \
    transform_laneline_points_to_local, transform_laneline_points_to_global
from trunk_lane_devkit.visualizer import LaneVisualizer

from lane_auto_label.core.lane_fusion.utils import filter_range, distance, calculate_overlap, overlap_with_same_direction_distance


class LaneFusionBase:
    """车道线融合的抽象基类"""
    
    def __init__(self, 
                 accumulation_threshold=5, 
                 distance_threshold=0.3, 
                 max_merge_distance=1.0,
                 poly_order=3,
                 segment_length=5.0,
                 resample_step=0.2,
                 merge_threshold=1.0,
                 outlier_std_threshold=3.0,
                 min_points_per_segment=5,
                 x_weight=1.0,
                 y_weight=1.0,
                 z_weight=1.0,
                 # roi cut for kdtree search
                 x_range=[-20, 50],
                 y_range=[-50, 50],
                 z_range=[-5, 5],
                 match_threshold=0.2,
                 min_match_points=5,
                 # 距离计算参数
                 distance_calc_type="hausdorff",
                 overlap_threshold=0.5,
                 cost_weight=0.5,
                 distance_percentage=0.8,
                 # 调试参数
                 debug_mode=False,
                 print_cost_matrix=False,
                 print_matching_details=False,
                 *args,
                 **kwargs,
                 ):
        """
        初始化车道线融合器基类
        
        参数:
        accumulation_threshold: 被观察到的最小次数，大于此值的车道线被视为可靠
        distance_threshold: 判断两个点是否匹配的最大距离（米）
        max_merge_distance: 融合车道线时的最大连接距离（米）
        poly_order: 多项式拟合的阶数
        segment_length: 分段的长度（米）
        resample_step: 重采样步长（米）
        merge_threshold: 线段连接阈值（米）
        outlier_std_threshold: 离群点检测的标准差阈值
        min_points_per_segment: 每个分段的最小点数
        z_weight: Z坐标在距离计算中的权重因子
        """
        self.accumulation_threshold = accumulation_threshold
        self.distance_threshold = distance_threshold
        self.max_merge_distance = max_merge_distance  # not used 
        self.poly_order = poly_order
        self.segment_length = segment_length
        self.resample_step = resample_step
        self.merge_threshold = merge_threshold
        self.outlier_std_threshold = outlier_std_threshold
        self.min_points_per_segment = min_points_per_segment
        self.x_weight = x_weight
        self.y_weight = y_weight
        self.z_weight = z_weight
        self.x_range = x_range
        self.y_range = y_range
        self.z_range = z_range
        self.match_threshold = match_threshold
        self.min_match_points = min_match_points
        self.cost_threshold = kwargs.get("cost_threshold")
        self.merge_dist_threshold = kwargs.get("merge_dist_threshold")
        
        # 距离计算参数
        self.distance_calc_type = distance_calc_type
        self.overlap_threshold = overlap_threshold
        self.cost_weight = cost_weight
        self.distance_percentage = distance_percentage
        
        # 调试参数
        self.debug_mode = debug_mode
        self.print_cost_matrix = print_cost_matrix
        self.print_matching_details = print_matching_details
        
        # 打印初始化确认
        print(f"=== LaneFusionBase 初始化确认 ===")
        print(f"  debug_mode: {self.debug_mode}")
        print(f"  print_cost_matrix: {self.print_cost_matrix}")
        print(f"  print_matching_details: {self.print_matching_details}")
        print(f"  distance_calc_type: {self.distance_calc_type}")
        print(f"  distance_percentage: {self.distance_percentage}")
        print(f"  overlap_threshold: {self.overlap_threshold}")
        print(f"  cost_weight: {self.cost_weight}")
        print(f"  cost_threshold: {self.cost_threshold}")
        print(f"  merge_dist_threshold: {self.merge_dist_threshold}")
        print(f"  accumulation_threshold: {self.accumulation_threshold}")
        print(f"  x_weight: {self.x_weight}")
        print(f"  y_weight: {self.y_weight}")
        print(f"  z_weight: {self.z_weight}")
        print(f"=====================================")
        # 存储融合状态的核心数据结构
        self.global_points = {}          # 点ID -> (x, y, z, count)
        self.lines = defaultdict(list)   # 车道线ID -> [有序点ID列表]
        self.observations = []            # 存储观测历史 [(img3d_pose, tk_lines), ...]
        self.point_counter = 0            # 用于生成全局唯一点ID
        self.lane_counter = 0             # 用于生成全局唯一车道线ID

    def reset(self):
        """重置融合器状态"""
        self.global_points = {}
        self.lines = defaultdict(list)
        self.observations = []
        self.point_counter = 0
        self.lane_counter = 0

    def add_frame(self, lane_lines, pose):
        """
        添加新一帧的检测结果和位姿 - 子类需要实现具体的预处理逻辑
        
        参数:
        lane_lines: 当前帧检测到的车道线列表
        pose: 字典格式的位姿信息，包含x, y, z等字段
        """
        # 存储当前帧观测
        img3d_pose = pack_img3d_params(pose)
        self.observations.append((img3d_pose, lane_lines))
        
        # import pdb; pdb.set_trace()
        # 子类实现具体的预处理逻辑
        processed_lines = self._preprocess_lane_lines(lane_lines, img3d_pose)
        
        # 融合当前帧检测到的车道线
        self._fuse_frame(processed_lines, pose)

    def _preprocess_lane_lines(self, lane_lines, img3d_pose):
        """
        预处理车道线数据 - 子类需要实现
        
        参数:
        lane_lines: 原始车道线数据
        img3d_pose: 相机位姿
        
        返回:
        processed_lines: 预处理后的车道线列表
        """
        global_lines = []
        for tk_line in lane_lines:
            # 这里需要实现2D到3D的投影逻辑
            # 假设已经有了3D点数据，直接变换到全局坐标
            global_line = transform_laneline_points_to_global(img3d_pose, tk_line)
            global_lines.append(global_line)
        
        return global_lines
    
    def _fuse_frame(self, global_lines: List[LaneLine], global_pose):
        """融合当前帧检测到的车道线到全局地图"""
        
        # 如果没有现存车道线，直接添加所有点
        if not self.global_points:
            for tk_line in global_lines:
                self._add_new_line(tk_line)
            return

        # 为所有全局点构建KDTree加速最近邻搜索
        global_points_array = np.array([[p[0]*self.x_weight, p[1]*self.y_weight, p[2] * self.z_weight] for p in self.global_points.values()])
        kdtree = KDTree(global_points_array)
        
        # 计算当前检测点的范围边界
        bounds = self._calculate_search_bounds(global_lines, self.x_range, self.y_range, self.z_range)
        
        # 计算全局匹配成本矩阵
        cost_matrix = self._compute_matching_cost_matrix(global_lines, bounds)
        
        # 使用匈牙利算法进行全局最优匹配
        # print(f"=== 匈牙利算法匹配检查 ===")
        # print(f"  cost_matrix.size: {cost_matrix.size}")
        # print(f"  cost_matrix.shape: {cost_matrix.shape}")
        print(f"  len(global_lines): {len(global_lines)}")
        print(f"  len(self.lines): {len(self.lines)}")
        
        if cost_matrix.size > 0 and cost_matrix.shape[0] > 0 and cost_matrix.shape[1] > 0:
            try:
                # 检查成本矩阵是否包含有效值
                if np.all(np.isinf(cost_matrix)):
                    print("警告: 成本矩阵中所有值都是无穷大，跳过匹配")
                    # 直接添加所有新车道线
                    for line in global_lines:
                        self._add_new_line(line)
                    return
                
                # 检查成本矩阵是否包含NaN值
                if np.any(np.isnan(cost_matrix)):
                    print("警告: 成本矩阵包含NaN值，跳过匹配")
                    # 直接添加所有新车道线
                    for line in global_lines:
                        self._add_new_line(line)
                    return
                
                print(f"  开始匈牙利算法匹配...")
                row_indices, col_indices = linear_sum_assignment(cost_matrix)
                
                # 过滤匹配结果，只保留匹配度足够高的
                matched_pairs = []
                cost_threshold = self.cost_threshold
                # print(f"=== 匈牙利算法匹配 ===")
                # print(f"  cost_threshold: {cost_threshold}")
                # print(f"  distance_threshold: {self.distance_threshold}")
                # print(f"  print_matching_details: {self.print_matching_details}")
                # print(f"===============================")
                
                for row_idx, col_idx in zip(row_indices, col_indices):
                    cost = cost_matrix[row_idx, col_idx]
                    if cost < cost_threshold and cost < np.inf:  # 成本越低表示匹配度越高
                        matched_pairs.append((row_idx, col_idx, cost))

                # 按匹配度排序（成本越低越好）
                matched_pairs.sort(key=lambda x: x[2])
                
                # 执行匹配更新
                used_new_lines = set()
                used_existing_lines = set()
                
                for new_idx, existing_idx, cost in matched_pairs:
                    if new_idx in used_new_lines or existing_idx in used_existing_lines:
                        continue
                        
                    # 合并新车道线到现有车道线
                    existing_lane_id = list(self.lines.keys())[existing_idx]
                    self._merge_line(existing_lane_id, global_lines[new_idx])
                    used_new_lines.add(new_idx)
                    used_existing_lines.add(existing_idx)
                
                # 处理未匹配的新车道线
                for i, line in enumerate(global_lines):
                    if i not in used_new_lines:
                        ppp = np.array(line.get_pts()).T
                        print(f"add new line: {ppp[0,:], ppp[-1,:]}")
                        # import pdb; pdb.set_trace()
                        self._add_new_line(line)
                        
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
                # 发生错误时，直接添加所有新车道线
                for line in global_lines:
                    self._add_new_line(line)
        else:
            print("成本矩阵为空或无效，直接添加所有新车道线")
            # 如果没有现有车道线，直接添加所有新车道线
            for line in global_lines:
                self._add_new_line(line)

    def _add_new_line(self, tk_line: LaneLine):
        """添加全新车道线到地图"""
        new_point_ids = []
        pts = np.array(tk_line.get_pts()).T
        if pts.size == 0:
            return

        for point in pts:
            self.global_points[self.point_counter] = (point[0], point[1], point[2], 1)  # (x, y, z, count)
            new_point_ids.append(self.point_counter)
            self.point_counter += 1
            
        self.lines[self.lane_counter] = new_point_ids
        self.lane_counter += 1

    def _merge_line(self, lane_id, new_line):
        """将新点合并到现有车道线"""
        existing_points = [self.global_points[pid] for pid in self.lines[lane_id]]
        # 创建带Z缩放的现有点用于距离计算
        weighted_points = [[p[0], p[1], p[2] * self.z_weight] for p in existing_points]
        existing_tree = KDTree(weighted_points)
        
        # 遍历新点并尝试匹配
        pts = np.array(new_line.get_pts()).T
        for point in pts:
            # 创建带Z缩放的查询点
            weighted_point = [point[0], point[1], point[2] * self.z_weight]
            dist, idx = existing_tree.query(weighted_point, k=1, distance_upper_bound=self.distance_threshold)
            if dist < self.merge_dist_threshold:
                pid = self.lines[lane_id][idx]
                x, y, z, count = self.global_points[pid]
                
                # 更新Z坐标采用加权平均，保持XY不变
                # new_z = (z * count + point[2]) / (count + 1)
                # self.global_points[pid] = (x, y, new_z, count + 1)
                
                new_x = (x  + point[0]) / 2
                new_y = (y  + point[1]) / 2
                new_z = (z  + point[2]) / 2
                self.global_points[pid] = (new_x, new_y, new_z, count + 1)
            else:
                # 创建新点
                self.global_points[self.point_counter] = (point[0], point[1], point[2], 1)
                self.lines[lane_id].append(self.point_counter)
                self.point_counter += 1
        
        # 重新排序点以保持连续性
        self._sort_line_points(lane_id)

    def _sort_line_points(self, lane_id):
        """确保车道线上的点按空间顺序排列"""
        points = [self.global_points[pid][:3] for pid in self.lines[lane_id]]  # 使用XYZ
        
        # 计算平均方向向量
        if len(points) > 2:
            direction = np.mean(np.diff(points, axis=0), axis=0)
            direction /= np.linalg.norm(direction)  # 规范化
            
            # 按主方向投影排序
            projection = np.dot(points, direction)
            sorted_indices = np.argsort(projection)
            self.lines[lane_id] = [self.lines[lane_id][i] for i in sorted_indices]
        else:
            # 简单按X坐标排序
            sorted_indices = np.argsort([p[0] for p in points])
            self.lines[lane_id] = [self.lines[lane_id][i] for i in sorted_indices]

    def get_static_map(self) -> Tuple[List[np.ndarray], List[List[int]]]:
        """
        获取静态地图表示
        
        返回:
        reliable_lines: 可靠车道线列表，每个元素是Nx3数组表示点坐标
        point_counts: 每条车道线各点的观测次数列表
        """
        reliable_lines = []
        point_counts = []
        
        for lane_id, point_ids in self.lines.items():
            # 跳过观测次数不足的车道线
            counts = [self.global_points[pid][3] for pid in point_ids]  # 第3个值是count
            if max(counts) < self.accumulation_threshold:
                continue
                
            # 获取点坐标 (x, y, z)
            points = np.array([self.global_points[pid][:3] for pid in point_ids])
            reliable_lines.append(points)
            point_counts.append(counts)
        
        return reliable_lines, point_counts

    def _remove_outliers(self, points: np.ndarray, counts: List[int]) -> Tuple[np.ndarray, List[int]]:
        """
        分区段去除车道线上的离群点 - 3D版本
        
        参数:
        points: 车道线点集, Nx3数组
        counts: 各点的观测次数列表
        
        返回:
        filtered_points: 过滤后的点集
        filtered_counts: 过滤后的观测次数
        """
        if len(points) < self.min_points_per_segment:
            return points, counts
        
        # 计算沿车道线的3D距离
        segment_vectors = np.diff(points, axis=0)
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        distances = np.cumsum(segment_lengths)
        distances = np.insert(distances, 0, 0)
        
        filtered_indices = []
        filtered_points = []
        filtered_counts = []
        
        # 分区段处理
        current_start = 0
        segment_ends = np.arange(self.segment_length, distances[-1], self.segment_length)
        
        for segment_end in segment_ends:
            # 找到当前分段内的点
            segment_mask = (distances >= current_start) & (distances <= segment_end)
            segment_points = points[segment_mask]
            segment_counts = np.array(counts)[segment_mask]
            
            if len(segment_points) < self.min_points_per_segment:
                current_start = segment_end
                continue
            
            # 使用RANSAC拟合3D线段
            best_inliers = set()
            best_error = float('inf')
            
            # 多次尝试以找到最佳拟合
            for _ in range(5):
                # 随机选择两点
                idx1, idx2 = np.random.choice(len(segment_points), 2, replace=False)
                p1, p2 = segment_points[idx1], segment_points[idx2]
                
                # 方向向量
                direction = p2 - p1
                direction_norm = direction / np.linalg.norm(direction)
                
                # 计算所有点到直线的距离
                vectors = segment_points - p1
                cross_products = np.cross(vectors, direction)
                distances_to_line = np.linalg.norm(cross_products, axis=1) / np.linalg.norm(direction)
                
                # 找出内点
                inliers = np.where(distances_to_line < 0.3)[0]
                
                # 检查是否改进
                if len(inliers) > len(best_inliers) or (len(inliers) == len(best_inliers) and 
                                                       np.mean(distances_to_line[inliers]) < best_error):
                    best_inliers = set(inliers)
                    best_error = np.mean(distances_to_line[inliers]) if len(inliers) > 0 else float('inf')
            
            # 添加内点
            filtered_indices.extend(np.where(segment_mask)[0][list(best_inliers)])
            filtered_points.extend(segment_points[list(best_inliers)])
            filtered_counts.extend(segment_counts[list(best_inliers)])
            
            current_start = segment_end
        
        # 添加最后一分段的点
        segment_mask = distances > current_start
        if np.sum(segment_mask) > 0:
            segment_points = points[segment_mask]
            segment_counts = np.array(counts)[segment_mask]
            
            # 使用整个分段进行拟合
            if len(segment_points) >= 2:
                # 主成分分析获取方向
                centroid = np.mean(segment_points, axis=0)
                centered = segment_points - centroid
                cov = centered.T @ centered
                _, _, Vt = np.linalg.svd(cov)
                direction = Vt[0]
                
                # 计算点到直线的距离
                vectors = segment_points - centroid
                projections = np.dot(vectors, direction)
                cross_products = np.cross(vectors, direction)
                distances_to_line = np.linalg.norm(cross_products, axis=1)
                
                # 使用中位数绝对偏差（MAD）检测离群点
                median_dist = np.median(distances_to_line)
                mad = np.median(np.abs(distances_to_line - median_dist))
                std_est = 1.4826 * mad  # MAD到标准差的转换
                
                if std_est > 0:
                    valid_mask = distances_to_line < median_dist + 3 * std_est
                    filtered_indices.extend(np.where(segment_mask)[0][valid_mask])
                    filtered_points.extend(segment_points[valid_mask])
                    filtered_counts.extend(segment_counts[valid_mask])
                else:
                    filtered_indices.extend(np.where(segment_mask)[0])
                    filtered_points.extend(segment_points)
                    filtered_counts.extend(segment_counts)
        
        # 确保原始顺序
        if filtered_indices:
            sorted_indices = np.argsort(filtered_indices)
            return np.array(filtered_points)[sorted_indices], np.array(filtered_counts)[sorted_indices].tolist()
        else:
            return points, counts

    def _parameterize_lane_3d(self, points: np.ndarray) -> np.ndarray:
        """
        对车道线进行3D参数化曲线拟合，并按5米间隔重采样
        
        参数:
        points: 车道线点集, Nx3数组
        
        返回:
        resampled_points: 按5米间隔重采样后的点集
        """
        # 1. 输入检查和处理
        points = np.asarray(points)
        if len(points) < 2:
            return points
        
        # 移除NaN和重复点
        points = points[~np.isnan(points).any(axis=1)]
        points = np.unique(points, axis=0)
        
        if len(points) < 2:
            return points
        
        # 3. 线性插值回退方案
        try:
            # 计算累积距离
            deltas = np.diff(points, axis=0)
            distances = np.linalg.norm(deltas, axis=1)
            cumulative_dist = np.insert(np.cumsum(distances), 0, 0)
            
            # 确保距离严格递增（避免重复点导致的0距离）
            valid_mask = np.hstack([True, distances > 1e-6])
            points = points[valid_mask]
            cumulative_dist = cumulative_dist[valid_mask]
            
            if len(points) < 2:
                return points
                
            # 按5米间隔重采样
            total_length = cumulative_dist[-1]
            num_points = max(2, int(np.ceil(total_length / 5)))
            t = np.linspace(0, total_length, num_points)
            
            # 对每个维度进行插值
            interp_points = []
            for dim in range(3):
                interp_func = interp1d(cumulative_dist, points[:, dim], 
                                    kind='linear', fill_value='extrapolate')
                interp_points.append(interp_func(t))
                
            return np.column_stack(interp_points)
            
        except Exception as e:
            print(f"Linear interpolation also failed: {e}, returning original points")
            return points

    def _parameterize_lane_xy(self, points: np.ndarray) -> np.ndarray:
        """
        对车道线在XY平面进行参数化，Z坐标单独处理
        
        参数:
        points: 车道线点集, Nx3数组
        
        返回:
        resampled_points: 重采样后的点集
        """
        if len(points) < 4:
            return points
            
        # 提取XY坐标进行拟合
        xy_points = points[:, :2].T  # 转置为(2, N)格式
        try:
            tck, u = splprep(xy_points, s=0.1, k=min(3, len(xy_points[0])-1))
            
            # 计算曲线长度
            u_new = np.linspace(0, 1, max(5, int(np.ceil(np.max(u) / self.resample_step))))
            
            # 重采样XY坐标
            xy_resampled = splev(u_new, tck)
            
            # 处理Z坐标
            z_coords = points[:, 2]
            # 如果Z值变化不大，取均值
            if np.max(z_coords) - np.min(z_coords) < 0.5:
                z_avg = np.mean(z_coords)
                z_resampled = np.full(len(u_new), z_avg)
            else:
                # 对Z坐标单独插值
                t = np.linspace(0, 1, len(z_coords))
                t_new = np.linspace(0, 1, len(u_new))
                z_resampled = np.interp(t_new, t, z_coords)
                
            return np.column_stack((xy_resampled[0], xy_resampled[1], z_resampled))
        except Exception as e:
            print(f"XY spline fitting failed: {e}, using linear interpolation instead")
            distance = np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=0))
            distance = np.insert(distance, 0, 0)
            num_points = int(distance[-1] / self.resample_step) + 1
            t = np.linspace(0, distance[-1], num_points)
            
            # 对每个维度分别插值
            interp_points = []
            for dim in range(3):
                interp_points.append(np.interp(t, distance, points[:, dim]))
            return np.column_stack(interp_points)

    def optimize_map(self) -> Tuple[List[np.ndarray], List[List[int]]]:
        """
        优化地图: 去除离群点并参数化车道线
        
        返回:
        optimized_lines: 优化后的车道线列表
        point_counts: 每条车道线各点的观测次数列表
        """
        # 获取原始地图
        lines, counts = self.get_static_map()
        
        optimized_lines = []
        optimized_counts = []
        
        # 对每条车道线进行优化
        for line, count_list in zip(lines, counts):
            if len(line) == 0:
                continue
                
            # 去除离群点
            filtered_line, filtered_counts = self._remove_outliers(line, count_list)
            
            # 参数化曲线拟合 - 使用3D拟合
            # param_line = self._parameterize_lane_3d(filtered_line)
            # 备选XY拟合：param_line = self._parameterize_lane_xy(filtered_line)
            param_line = filtered_line

            optimized_lines.append(param_line)
            optimized_counts.append(filtered_counts)
        
        # 连接相邻线段
        connected_lines = self._connect_lines(optimized_lines)
        self.connected_lines = connected_lines
        self.optimized_counts = optimized_counts

        return connected_lines, optimized_counts

    def _connect_lines(self, lines: List[np.ndarray]) -> List[np.ndarray]:
        """
        连接相邻的车道线段 - 3D版本
        
        参数:
        lines: 车道线列表 (Nx3数组)
        
        返回:
        connected_lines: 连接后的车道线列表
        """
        if len(lines) < 2:
            return lines
            
        # 创建端点列表 (起点和终点)
        endpoints = []
        for i, line in enumerate(lines):
            if len(line) < 2:
                continue
            endpoints.append((line[0], i, 'start'))
            endpoints.append((line[-1], i, 'end'))
        
        # 构建端点KDTree (使用XYZ坐标)
        points = np.array([e[0] for e in endpoints])
        # 应用Z权重缩放
        weighted_points = np.zeros_like(points)
        weighted_points[:, :2] = points[:, :2]
        weighted_points[:, 2] = points[:, 2] * self.z_weight
        kdtree = KDTree(weighted_points)
        
        # 查找可连接的端点
        connections = []
        for idx1, (pt1, i, type1) in enumerate(endpoints):
            # 查找最近的端点 (排除自身)
            dists, idxs = kdtree.query(pt1, k=2)
            if len(dists) < 2:
                continue
                
            idx2 = idxs[1]  # 最近的是自己，取第二近的
            pt2, j, type2 = endpoints[idx2]
            dist = dists[1]  # 已考虑了Z权重
            
            # 检查距离阈值
            if dist > self.merge_threshold:
                continue
                
            # 检查是否同一条线
            if i == j:
                continue
                
            # 检查端点类型 (只有一端起点另一端终点才连接)
            if not ((type1 == 'end' and type2 == 'start') or 
                    (type1 == 'start' and type2 == 'end')):
                continue
                
            # 避免重复连接
            connection_set = set([i, j])
            if any(connection_set == set(c) for c in connections):
                continue
                
            connections.append((i, j, dist))
        
        # 按距离排序
        connections = sorted(connections, key=lambda x: x[2])
        
        # 连接线段
        merged_indices = set()
        connected_lines = []
        
        for i, j, dist in connections:
            if i in merged_indices or j in merged_indices:
                continue
                
            line_i = lines[i]
            line_j = lines[j]
            
            # 计算连接点处的向量方向
            vec_i = line_i[-1] - line_i[0] if type1 == 'end' else line_i[0] - line_i[-1]
            vec_j = line_j[0] - line_j[-1] if type2 == 'start' else line_j[-1] - line_j[0]
            
            # 计算向量夹角余弦值
            dot_product = np.dot(vec_i / np.linalg.norm(vec_i), vec_j / np.linalg.norm(vec_j))
            
            # 如果夹角大于90度，可能方向不一致
            if dot_product < 0:
                line_j = np.flipud(line_j)
            
            # 确保连接顺序正确
            if type1 == 'end' and type2 == 'start':
                connected_line = np.vstack([line_i, line_j])
            elif type1 == 'start' and type2 == 'end':
                connected_line = np.vstack([line_j, line_i])
            elif type1 == 'end' and type2 == 'end':
                connected_line = np.vstack([line_i, np.flipud(line_j)])
            else:  # type1 == 'start' and type2 == 'start'
                connected_line = np.vstack([np.flipud(line_i), line_j])
            
            # 检查连接点Z值的差异
            if abs(connected_line[-1][2] - connected_line[0][2]) > 1.0:
                # Z值差异太大，不连接
                continue
                
            connected_lines.append(connected_line)
            merged_indices.add(i)
            merged_indices.add(j)
        
        # 添加未连接的车道线
        for i in range(len(lines)):
            if i not in merged_indices:
                connected_lines.append(lines[i])
        
        return connected_lines

    def _calculate_search_bounds(self, global_lines, x_range, y_range, z_range):
        """
        计算当前检测点的搜索范围边界
        
        参数:
        global_lines: 当前帧检测到的全局车道线
        x_range: x方向搜索范围 [min, max]
        y_range: y方向搜索范围 [min, max]
        z_range: z方向搜索范围 [min, max]
        
        返回:
        bounds: (x_min, x_max, y_min, y_max, z_min, z_max) 搜索范围边界
        """
        # 收集所有当前检测点的全局坐标
        all_points = []
        for line in global_lines:
            pts = np.array(line.get_pts()).T
            if pts.size > 0:
                all_points.extend(pts)
        
        if not all_points:
            # 如果没有检测点，使用默认范围
            return (x_range[0], x_range[1], y_range[0], y_range[1], z_range[0], z_range[1])
        
        all_points = np.array(all_points)
        
        # 直接计算全局坐标系下的范围
        x_min, x_max = all_points[:, 0].min(), all_points[:, 0].max()
        y_min, y_max = all_points[:, 1].min(), all_points[:, 1].max()
        z_min, z_max = all_points[:, 2].min(), all_points[:, 2].max()

        return (x_min + x_range[0], x_max + x_range[1], 
                y_min + y_range[0], y_max + y_range[1], 
                z_min + z_range[0], z_max + z_range[1])

    def _compute_matching_cost_matrix(self, global_lines: List[LaneLine], bounds):
        """
        计算新车道线与现有车道线之间的匹配成本矩阵
        
        参数:
        global_lines: 新检测的车道线列表
        
        返回:
        cost_matrix: 成本矩阵，形状为 (len(global_lines), len(self.lines))
        """
        try:
            print(f"=== 计算成本矩阵 ===")
            print(f"  len(global_lines): {len(global_lines)}")
            print(f"  len(self.lines): {len(self.lines)}")
            
            if not global_lines or not self.lines:
                print("  没有车道线数据，返回空矩阵")
                return np.array([])
            
            num_new_lines = len(global_lines)
            num_existing_lines = len(self.lines)
            cost_matrix = np.full((num_new_lines, num_existing_lines), 1000.0, dtype=np.float32)
            
            print(f"  成本矩阵形状: {cost_matrix.shape}")
            
            # 遍历所有新车道线和现有车道线的组合
            for new_idx, new_line in enumerate(global_lines):
                new_pts = np.array(new_line.get_pts()).T
                if new_pts.size == 0:
                    print(f"  新车道线 {new_idx} 没有有效点")
                    continue
                    
                for existing_idx, (lane_id, point_ids) in enumerate(self.lines.items()):
                    # 计算新车道线与现有车道线的匹配成本
                    cost = self._compute_line_matching_cost(new_pts, point_ids, bounds)
                    cost_matrix[new_idx, existing_idx] = cost
            
            # 打印cost_matrix信息
            print(f"=== 成本矩阵信息 ===")
            print(f"  cost_matrix: {cost_matrix}")
            print(f"  num_new_lines: {num_new_lines}")
            print(f"  num_existing_lines: {num_existing_lines}")
            print(f"  debug_mode: {self.debug_mode}")
            print(f"  print_cost_matrix: {self.print_cost_matrix}")
            print(f"===============================")
            
            return cost_matrix
            
        except Exception as e:
            print(f"计算成本矩阵失败: {e}")
            return np.array([])
    
    def _compute_line_matching_cost(self, new_pts: np.ndarray, existing_point_ids: List[int], bounds):
        """
        计算单条新车道线与现有车道线的匹配成本
        
        参数:
        new_pts: 新车道线的点集，形状为 (N, 3)
        existing_point_ids: 现有车道线的点ID列表
        
        返回:
        cost: 匹配成本，越小表示匹配度越高
        """
        try:
            if len(new_pts) == 0 or len(existing_point_ids) == 0:
                return 1000
            # 检查输入数据的有效性
            if np.any(np.isnan(new_pts)) or np.any(np.isinf(new_pts)):
                return 1000
            # 根据bounds范围筛选新车道线的点
            if bounds is not None:
                x_min, x_max, y_min, y_max, z_min, z_max = bounds
                # 创建筛选掩码
                new_mask = ((new_pts[:, 0] >= x_min) & (new_pts[:, 0] <= x_max) &
                           (new_pts[:, 1] >= y_min) & (new_pts[:, 1] <= y_max) &
                           (new_pts[:, 2] >= z_min) & (new_pts[:, 2] <= z_max))
                
                # 应用筛选
                new_pts = new_pts[new_mask]
                
                # 如果筛选后没有点，返回高成本
                if len(new_pts) == 0:
                    return 1000
            
            # 获取现有车道线的点坐标
            existing_points = np.array([self.global_points[pid][:3] for pid in existing_point_ids])
            # 检查现有点数据的有效性
            if np.any(np.isnan(existing_points)) or np.any(np.isinf(existing_points)):
                return 1000
            # 根据bounds范围筛选现有车道线的点
            if bounds is not None:
                x_min, x_max, y_min, y_max, z_min, z_max = bounds
                # 创建筛选掩码
                existing_mask = ((existing_points[:, 0] >= x_min) & (existing_points[:, 0] <= x_max) &
                               (existing_points[:, 1] >= y_min) & (existing_points[:, 1] <= y_max) &
                               (existing_points[:, 2] >= z_min) & (existing_points[:, 2] <= z_max))
                
                # 应用筛选
                existing_points = existing_points[existing_mask]
                # 如果筛选后没有点，返回高成本
                if len(existing_points) == 0:
                    return 1000
            # 为现有车道线的点构建KDTree
            if len(existing_points) == 0:
                return 1000
            
            # 使用更复杂的匹配策略
            if len(new_pts) == 0 or len(existing_points) == 0:
                return 1000

            # 根据配置选择距离计算方法
            if self.distance_calc_type == "hausdorff":
                dist = distance(new_pts, existing_points, "hausdorff")
            elif self.distance_calc_type == "percent_chamfer":
                dist = distance(new_pts, existing_points, "percent_chamfer", self.distance_percentage)
            elif self.distance_calc_type == "overlap_with_same_direction":
                dist = overlap_with_same_direction_distance(new_pts, existing_points)
            else:
                # 默认使用Hausdorff距离
                dist = distance(new_pts, existing_points, "hausdorff")
            
            overlap_ratio = calculate_overlap(new_pts, existing_points, self.overlap_threshold)
            
            # 综合成本：距离 * 权重 * (1 - 重叠度 * 权重)
            cost = dist * self.cost_weight * (1 - overlap_ratio * self.cost_weight)
            
            # print(f"=== 匹配成本计算 ===")
            # print(f"  距离: {dist:.4f}")
            # print(f"  重叠度: {overlap_ratio:.4f}")
            # print(f"  综合成本: {cost:.4f}")
            # print(f"  distance_calc_type: {self.distance_calc_type}")
            # print(f"  overlap_threshold: {self.overlap_threshold}")
            # print(f"  cost_weight: {self.cost_weight}")
            # print(f"===============================")
            
            return cost
            
        except Exception as e:
            print(f"计算匹配成本失败: {e}")
            return 1000

    def _constrained_search(self, kdtree, query_point, bounds):
        """
        基于范围约束的KDTree搜索
        
        参数:
        kdtree: KDTree对象
        query_point: 查询点 [x, y, z]
        bounds: (x_min, x_max, y_min, y_max, z_min, z_max) 搜索范围边界
        
        返回:
        dist, idx: 距离和索引
        """
        try:
            x, y, z = query_point
            x_min, x_max, y_min, y_max, z_min, z_max = bounds
            
            # 检查输入参数的有效性
            if np.any(np.isnan(query_point)) or np.any(np.isinf(query_point)):
                return np.inf, 0
            
            if np.any(np.isnan(bounds)) or np.any(np.isinf(bounds)):
                return np.inf, 0
            
            # 检查查询点是否在预期范围内
            if (x_min <= x <= x_max) and (y_min <= y <= y_max) and (z_min <= z <= z_max):
                # 在范围内则使用标准阈值
                dist, idx = kdtree.query(query_point, k=1, distance_upper_bound=self.distance_threshold)
            else:
                # 范围外则放宽阈值
                dist, idx = kdtree.query(query_point, k=1, distance_upper_bound=2*self.distance_threshold)
            
            # 检查返回值的有效性
            if np.isnan(dist) or np.isinf(dist):
                return np.inf, 0
            
            return dist, idx
            
        except Exception as e:
            print(f"KDTree搜索失败: {e}")
            return np.inf, 0

    def vis_static_map(self, lines):
        """可视化静态地图"""
        print("lines", len(lines))
        # 创建3D图形
        fig = plt.figure(figsize=(12, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制所有车道线
        for line in lines:
            if len(line) < 2:
                continue
            # 提取XYZ坐标
            x = line[:, 0]
            y = line[:, 1]
            z = line[:, 2]
            
            ax.plot(x, y, z, 'b-', linewidth=2)
            ax.scatter(x, y, z, s=10, c='r')
        
        # 设置坐标轴标签
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('3D Lane Map')
        
        # 自动调整视角
        ax.view_init(elev=30, azim=45)
        # plt.show()

    def interp_line3d(self, line: np.ndarray) -> np.ndarray:
        """对 3D 线段按固定间隔插值（基于 X 轴间隔）
        
        Args:
            line: 输入线段，形状为 (N,3) 的 numpy 数组，每行是 [x,y,z]
        
        Returns:
            插值后的线段，形状为 (M,3) 的 numpy 数组
        """
        if len(line) < 2:
            return line
        
        new_line = []
        for i in range(len(line)-1):
            start, end = line[i], line[i+1]
            new_line.append(start)  # 添加当前起点
            
            # 计算 X 轴距离
            x_dist = end[0] - start[0]
            
            # 仅当 X 方向间隔 >0.5 时插值
            if x_dist > 0.5:
                # 2D 平面插值 (XY 平面)
                line_xy = LineString([start[:2], end[:2]])
                # XZ 平面插值（注意：LineString 只能处理 2D，需单独处理）
                line_xz = LineString([(start[0], start[2]), (end[0], end[2])])
                
                # 生成 X 轴插值点（不包括起点和终点）
                interp_xs = np.linspace(start[0], end[0], num=int(x_dist/0.5) + 1)[1:-1]
                
                # 对每个插值点计算 Y 和 Z
                for x in interp_xs:
                    y = float(line_xy.interpolate(x - start[0]).y)  # 传入沿线的距离
                    z = float(line_xz.interpolate(x - start[0]).y)  # XZ 平面中 Y 实际是 Z
                    new_line.append(np.array([x, y, z]))
        
        new_line.append(line[-1])  # 添加终点
        return np.array(new_line)

    def vis_static_map_on_img(self, lines, scene_dir, time_range=None, vis_window=False):
        """可视化静态地图和pose - 在图像上显示投影"""
        # transform to tk lanes 
        tk_lanes = []
        for line in lines:
            pts = []
            # line = self.interp_line3d(line)
            for i in range(len(line)):
                pts.append(LinePt(line[i][0], line[i][1], line[i][2]))
            tk_lanes.append(LaneLine(
                pts=pts,
            ))

        # img_dir
        img_dir = os.path.join(scene_dir, "img/camera11_0_compressed")
        img_files = sorted([os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith(".jpg")])

        # pose_db
        pose_db_path = os.path.join(scene_dir, "reconstruction/posedb")
        pose_db = PoseDB(pose_db_path)

        calib_file = os.path.join(scene_dir, "calibs/camera11_0_compressed.json")
        calib_img3d = IMG3D(json.load(open(calib_file, "r")))

        pgt_dir = os.path.join(scene_dir, "lane_autolabel/trunk_label_ld_3d")
        os.makedirs(pgt_dir, exist_ok=True)

        visualizer = LaneVisualizer()

        video_writer = cv2.VideoWriter(os.path.join(scene_dir, f"lane_autolabel/trunk_label_ld_3d_{time_range[0]}_{time_range[1]}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
        out_vis_dir = os.path.join(scene_dir, "lane_autolabel/trunk_label_ld_3d_vis")
        os.makedirs(out_vis_dir, exist_ok=True)

        if time_range is not None:
            img_files = [img_file for img_file in img_files if int(os.path.splitext(os.path.basename(img_file))[0]) >= time_range[0] and int(os.path.splitext(os.path.basename(img_file))[0]) <= time_range[1]]

        for img_file in tqdm(img_files, desc="generate frame gt"):  # 限制显示的帧数
            img = cv2.imread(img_file)
            img = calib_img3d.img_remap(img)
            # 获取pose
            ts = int(os.path.splitext(os.path.basename(img_file))[0])
            pose = pose_db.get(ts)
            if not pose.status:
                continue
                
            pose_img3d = pack_img3d_params(pose.data)
            # 转换到当前相机坐标系
            tmp_tk_lanes = [transform_laneline_points_to_local(pose_img3d, lane) for lane in tk_lanes]
            # 过滤掉不在视野范围内的车道线
            tmp_tk_lanes = filter_range(tmp_tk_lanes, x_min=-30, x_max=150, y_min=-10, y_max=10, z_min=-5, z_max=5)
            tmp_tk_lanes_res = []
            for idx in range(len(tmp_tk_lanes)):
                pts = np.array(tmp_tk_lanes[idx].get_pts()).T
                pts = pts[pts[:, 0].argsort()]  # 按X坐标排序

                # 跳过点数不足的情况
                if len(pts) < 2:
                    continue

                # 提取X、Y、Z坐标
                x = pts[:, 0]
                y = pts[:, 1]
                z = pts[:, 2]

                # 3次多项式拟合（Y = f(X), Z = f(X)）
                degree = 3
                coeffs_y = np.polyfit(x, y, degree)
                coeffs_z = np.polyfit(x, z, degree)

                # 生成新的X坐标（2米间隔）
                x_min, x_max = x.min(), x.max()
                x_new = np.arange(x_min, x_max, 2.0)

                # 计算拟合后的Y和Z值
                y_new = np.polyval(coeffs_y, x_new)
                z_new = np.polyval(coeffs_z, x_new)

                # 生成插值点
                interp_pts = [LinePt(x, y, z) for x, y, z in zip(x_new, y_new, z_new)]
                if len(interp_pts) > 0:
                    tmp_tk_lanes[idx]._pts = interp_pts
                    tmp_tk_lanes_res.append(tmp_tk_lanes[idx])
            
            lane_res = visualizer.visualize_tk_lanes_multiimg([img], tmp_tk_lanes_res, [calib_img3d])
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