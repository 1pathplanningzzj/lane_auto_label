import os 
import argparse
from typing import List
import json
import numpy as np
from scipy.spatial import KDTree
from collections import defaultdict

from trajdb import PoseDB
from trunk_lane_devkit import LaneLine, LinePt
from trunk_lane_devkit.utils import pack_img3d_params, \
    transform_laneline_points_to_local, transform_laneline_points_to_global


class LaneFusion:
    def __init__(self, ):
        pass 


    def runs(self, scene_dir, out_dir):
        print(f"Fusing lanes for scene: {scene_dir}")
        print(f"Output directory: {out_dir}")

        # 读取pose_db
        pose_db = PoseDB(os.path.join(scene_dir, "reconstruction/posedb"))  # todo 修正为arg传参
        print(f"Loaded {len(pose_db)} poses from {scene_dir}/reconstruction/posedb")

        # fusion lane
        lane_dir = os.path.join(scene_dir, "trunk_label_ld")
        lane_files = sorted([os.path.join(lane_dir, f) for f in os.listdir(lane_dir) if f.endswith(".json")])
        print(f"Found {len(lane_files)} lane files in {lane_dir}")

        # 读取lane文件
        lanes = []
        for lane_file in lane_files:
            with open(lane_file, "r") as f:
                lane_data = json.load(f)
                lanes.append(LaneLine.from_dict(lane_data))
    
    def fusion_lanes(self, lanes:List[LaneLine]):
        pass 


class LaneFusion:
    def __init__(self, 
                 accumulation_threshold=5, 
                 distance_threshold=0.3, 
                 max_merge_distance=1.0):
        """
        初始化车道线融合器
        
        参数:
        accumulation_threshold: 被观察到的最小次数，大于此值的车道线被视为可靠
        distance_threshold: 判断两个点是否匹配的最大距离（米）
        max_merge_distance: 融合车道线时的最大连接距离（米）
        """
        self.accumulation_threshold = accumulation_threshold
        self.distance_threshold = distance_threshold
        self.max_merge_distance = max_merge_distance
        
        # 存储融合状态的核心数据结构
        self.global_points = {}          # 点ID -> (x, y, count)
        self.lines = defaultdict(list)   # 车道线ID -> [有序点ID列表]
        self.observations = []            # 存储观测历史 [(img3d_pose, tk_lines), ...]
        self.point_counter = 0            # 用于生成全局唯一点ID
        self.lane_counter = 0             # 用于生成全局唯一车道线ID

    def filter_range(self, lane_lines:List[LaneLine]):
        """过滤掉不在视野范围内的车道线"""
        range_x_min = 10
        range_x_max = 20
        range_y_min = -10
        range_y_max = 10
        for idx, lane_line in enumerate(lane_lines):
            pts = np.array(lane_line.get_pts()).T
            pts = pts[pts[:, 0] > range_x_min]
            pts = pts[pts[:, 0] < range_x_max]
            pts = pts[pts[:, 1] > range_y_min]
            pts = pts[pts[:, 1] < range_y_max]
            lane_lines[idx].pts = [LinePt(x, y, z) for x, y, z in zip(pts[:, 0], pts[:, 1], pts[:, 2])]
        return lane_lines

    def add_frame(self, lane_lines, pose):
        """
        添加新一帧的检测结果和位姿
        
        参数:
        lane_lines: 当前帧检测到的车道线列表，每个车道线是Nx2的numpy数组 (x, y)
        pose: 4x4变换矩阵，将当前帧的点变换到全局坐标系
        """
        # 存储当前帧观测
        img3d_pose = pack_img3d_params(pose)
        self.observations.append((img3d_pose, lane_lines))
        
        # 将当前帧的点变换到全局坐标系
        global_lines = []
        for tk_line in lane_lines:
            # 变换到全局坐标
            global_line = transform_laneline_points_to_global(img3d_pose, tk_line)
            global_lines.append(global_line)
        
        # 融合当前帧检测到的车道线
        self._fuse_frame(global_lines)

    def _fuse_frame(self, global_lines:List[LaneLine]):
        """融合当前帧检测到的车道线到全局地图"""
        # 如果没有现存车道线，直接添加所有点
        if not self.global_points:
            for tk_line in global_lines:
                self._add_new_line(tk_line)
            return
        
        # 为现有全局点构建KDTree加速最近邻搜索
        global_points_array = np.array([p[:2] for p in self.global_points.values()])
        kdtree = KDTree(global_points_array)
        
        # 处理每条新检测的车道线
        for line in global_lines:
            # 寻找所有匹配点
            matched_indices = set()
            for point in np.array(line.get_pts()).T:
                point = point[:2]
                dist, idx = kdtree.query(point, k=1, distance_upper_bound=self.distance_threshold)
                if dist < self.distance_threshold:
                    matched_indices.add(idx)
            
            # 如果没有任何点匹配，添加为新车道线
            if not matched_indices:
                self._add_new_line(line)
                continue
            
            # 尝试合并到现有车道线
            merged = False
            for lane_id, point_ids in self.lines.items():
                # 检查是否有共同点
                common = set(point_ids) & matched_indices
                if not common:
                    continue
                    
                # 合并新点到现有车道线
                self._merge_line(lane_id, line)
                merged = True
                break
                
            # 如果没有找到匹配车道线，创建新车道线
            if not merged:
                self._add_new_line(line)

    def _add_new_line(self, tk_line:LaneLine):
        """添加全新车道线到地图"""
        new_point_ids = []
        pts = np.array(tk_line.get_pts()).T

        for point in pts:
            self.global_points[self.point_counter] = (point[0], point[1], 1)  # (x, y, count)
            new_point_ids.append(self.point_counter)
            self.point_counter += 1
            
        self.lines[self.lane_counter] = new_point_ids
        self.lane_counter += 1

    def _merge_line(self, lane_id, new_line):
        """将新点合并到现有车道线"""
        existing_points = [self.global_points[pid][:2] for pid in self.lines[lane_id]]
        existing_tree = KDTree(existing_points)
        
        # 增加匹配点的计数
        for point in np.array(new_line.get_pts()).T:
            # 检查点是否在阈值范围内
            point = point[:2]
            dist, idx = existing_tree.query(point, k=1, distance_upper_bound=self.distance_threshold)
            if dist < self.distance_threshold:
                pid = self.lines[lane_id][idx]
                x, y, count = self.global_points[pid]
                self.global_points[pid] = (x, y, count + 1)
            else:
                # 创建新点
                self.global_points[self.point_counter] = (point[0], point[1], 1)
                self.lines[lane_id].append(self.point_counter)
                self.point_counter += 1
        
        # 重新排序点以保持连续性
        self._sort_line_points(lane_id)

    def _sort_line_points(self, lane_id):
        """确保车道线上的点按空间顺序排列"""
        points = [self.global_points[pid][:2] for pid in self.lines[lane_id]]
        # 按x坐标排序（假设主方向是x）
        sorted_indices = np.argsort([p[0] for p in points])
        self.lines[lane_id] = [self.lines[lane_id][i] for i in sorted_indices]

    def get_static_map(self):
        """
        获取静态地图表示
        
        返回:
        reliable_lines: 可靠车道线列表，每个元素是Nx2数组表示点坐标
        point_counts: 每个点的观测次数
        """
        reliable_lines = []
        
        for lane_id, point_ids in self.lines.items():
            # 跳过观测次数不足的车道线
            counts = [self.global_points[pid][2] for pid in point_ids]
            if max(counts) < self.accumulation_threshold:
                continue
                
            # 获取点坐标
            points = np.array([self.global_points[pid][:2] for pid in point_ids])
            reliable_lines.append(points)
        
        return reliable_lines

    def vis_static_map(self):
        import matplotlib.pyplot as plt
        import numpy as np

        # 提取所有可靠车道线
        reliable_lines = self.get_static_map()
        
        # 创建一个图形
        plt.figure(figsize=(10, 10))
        
        # 绘制所有车道线
        for line in reliable_lines:
            plt.plot(line[:, 0], line[:, 1], 'b-')
        
        # 显示图形
        plt.show()


    def optimize_map(self):
        """后处理优化地图（可选步骤）"""
        # 连接相邻车道线
        self._connect_lines()
        # 平滑处理等...
        
    def _connect_lines(self):
        """连接相距较近的车道线端点"""
        endpoints = {}
        for lane_id, point_ids in self.lines.items():
            if not point_ids:
                continue
            start = self.global_points[point_ids[0]][:2]
            end = self.global_points[point_ids[-1]][:2]
            endpoints[lane_id] = (start, end)
        
        # 构建KDTree用于快速查询
        all_points = np.vstack([p for p in endpoints.values()])
        kdtree = KDTree(all_points)
        
        # 尝试连接端点
        connections = set()
        for lane_id, (start, end) in endpoints.items():
            for pt in [start, end]:
                dist, idx = kdtree.query(pt, k=2, distance_upper_bound=self.max_merge_distance)
                if dist[1] < self.max_merge_distance:  # [0]是自己
                    neighbor_idx = idx[1]
                    if neighbor_idx != lane_id * 2 and neighbor_idx != lane_id * 2 + 1:  # 排除自身
                        neighbor_lane_id = neighbor_idx // 2
                        connections.add((lane_id, neighbor_lane_id))
        
        # 连接车道线
        for lane_a, lane_b in connections:
            self._merge_lanes(lane_a, lane_b)

    def _merge_lanes(self, lane_a, lane_b):
        """合并两条车道线"""
        if lane_a not in self.lines or lane_b not in self.lines:
            return
        
        # 将lane_b合并到lane_a
        self.lines[lane_a].extend(self.lines[lane_b])
        del self.lines[lane_b]
        self._sort_line_points(lane_a)


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene_dir', type=str, required=True)
    parser.add_argument('--out_dir', type=str, required=True)
    args = parser.parse_args()
    return args


def main():
    args = arg_parser()
    # 创建融合器
    fusion = LaneFusion(accumulation_threshold=3, 
                    distance_threshold=0.2, 
                    max_merge_distance=0.5)

    lane_dir = os.path.join(args.scene_dir, "trunk_label_ld")
    lane_files = sorted([os.path.join(lane_dir, f) for f in os.listdir(lane_dir) if f.endswith(".json")])

    if os.path.exists(os.path.join(args.scene_dir, "reconstruction/posedb")):   
        pose_db = PoseDB(os.path.join(args.scene_dir, "reconstruction/posedb"))  # todo 修正为arg传参
    else:
        pose_db = None
        print(f"PoseDB not found in {args.scene_dir}/reconstruction/posedb")
        return 

    lane_files = lane_files[:200:10]

    # 模拟检测到的车道线 (每帧包含1-2条车道线)
    for i in range(len(lane_files)):
        with open(lane_files[i], "r") as f:
            frame_lanes = json.load(f)
            frame_lanes = [LaneLine.from_dict(lane) for lane in frame_lanes]
        ts = int(lane_files[i].split("/")[-1].split(".")[0])
        pose = pose_db.get(ts)

        if not pose.status:
            print(f"Pose {ts} not found")
            continue
        
        fusion.filter_range(frame_lanes)

        # 添加当前帧到融合器
        fusion.add_frame(frame_lanes, pose.data)
        
    static_map = fusion.get_static_map()
    print(f"Final static map contains {len(static_map)} lanes")

    fusion.vis_static_map()
    
if __name__ == "__main__":
    main()