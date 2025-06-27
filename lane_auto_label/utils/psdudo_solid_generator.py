import os 
import json
import copy
from tqdm import tqdm
import cv2
import numpy as np
import random

from img3d import IMG3D
from trunk_lane_devkit.data_type import LaneLine, LaneLineType
from trunk_lane_devkit.visualizer import LaneVisualizer


class PSDudoSolidGenerator:
    def __init__(self, min_area=5, ratio=0.5):
        self.min_area = min_area
        self.ratio = ratio

    def run(self, img, tk_lanes, img3d_inst: IMG3D, lane_visualizer: LaneVisualizer):
        img = img3d_inst.img_remap(img)
        solid_lane_img, changed_lanes = self.generate_solid_lanes(copy.deepcopy(img), tk_lanes, img3d_inst)
        return solid_lane_img, changed_lanes
    
        # # vis_res = lane_visualizer.visualize_tk_lanes_multiimg([img], tk_lanes, [img3d_inst])
        
        
        # # Resize solid_lane_img to match vis_res height while maintaining aspect ratio
        # vis_height = vis_res.shape[0]
        # scale_factor = vis_height / solid_lane_img.shape[0]
        # new_width = int(solid_lane_img.shape[1] * scale_factor)
        # solid_lane_img = cv2.resize(solid_lane_img, (new_width, vis_height))
        # res_img = np.hstack((vis_res, solid_lane_img))

        # cv2.imshow("res_img", res_img)
        # cv2.waitKey(0)
    
    def generate_solid_lanes(self, img, tk_lanes, img3d_inst):
        img_h, img_w = img.shape[:2]
        vis_img = img.copy()
        for idx, lane in enumerate(tk_lanes):
            if lane._line_type == LaneLineType.SINGLE_SOLID:
                continue

            pts = np.array(lane.get_pts()).T

            # proj 2d pts and get corresponding roi 
            offsets = np.zeros_like(pts)
            offsets[:, 1] = 0.3
            pts_left_bound = pts + offsets
            pts_right_bound = pts - offsets

            pts2d_all = []
            for idx, pts in enumerate([pts_left_bound, pts_right_bound]):
                pts2d = []
                pc_cam = img3d_inst.car2cam(pts)
                img_arr, valid_mask = img3d_inst.cam2img(pc_cam)
                for pt, mask in zip(img_arr, valid_mask):
                    if mask and pt[0] > 0 and pt[0] < img_w and pt[1] > 0 and pt[1] < img_h:
                        pts2d.append([pt[0], pt[1]])
                if idx==1:
                    pts2d.reverse()
                pts2d_all.extend(pts2d)

            pts2d_all = np.array(pts2d_all).astype(np.int32)
            # if len(pts2d_all) > 0:
            #     cv2.fillPoly(img, [pts2d_all], (0, 0, 255))

            # get dashed line regions            
            _, bright_regions = self.roi_analysis(img, [pts2d_all])
            for region in bright_regions:
                cv2.fillPoly(vis_img, [region["polygon"]], (0, 0, 255))

            # get solid line regions
            if random.random() < self.ratio:
                # do dashed line to solid line transform
                valid, img = self.transform_dashed_to_solid(img, bright_regions)  # change img
                if valid:
                    tk_lanes[idx]._line_type = LaneLineType.SINGLE_SOLID  # change gt 
        return img, tk_lanes

    def roi_analysis(self, img, pts2d_all):
        """
        分析车道线区域内的亮块（白色车道标记）并提取多边形轮廓
        Args:
            img: 原始图像 (BGR格式)
            pts2d_all: 车道线多边形点集列表
        Returns:
            vis_img: 可视化结果图像 (高亮显示亮块轮廓)
            bright_polygons: 检测到的亮块多边形轮廓列表
        """
        # 创建原始图像的灰度版本
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 为可视化创建原始图像的副本
        vis_img = img.copy()
        
        # 存储检测到的亮块多边形轮廓
        bright_polygons = []
        
        # 遍历每个车道线多边形
        for i, polygon in enumerate(pts2d_all):
            if len(polygon) < 3:
                continue
                
            # 创建当前车道的遮罩
            mask = np.zeros(gray_img.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 255)
            
            # 提取当前车道区域内的灰度值
            lane_gray = cv2.bitwise_and(gray_img, gray_img, mask=mask)
            
            # 计算亮块阈值 (mean + std)
            mean_val = np.mean(lane_gray[mask > 0])
            std_val = np.std(lane_gray[mask > 0])
            bright_threshold = mean_val + std_val
            
            # 创建亮块遮罩
            bright_mask = (lane_gray > bright_threshold) & (mask > 0)
            bright_mask = bright_mask.astype(np.uint8) * 255
            
            # 形态学操作增强连通性
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
            
            # 查找亮块轮廓
            contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 处理每个亮块轮廓
            for j, contour in enumerate(contours):
                # 简化多边形轮廓 (保留足够的细节)
                epsilon = 0.01 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                # 确保多边形至少是三角形
                if len(approx) < 3:
                    continue
                    
                # 绘制亮块多边形轮廓
                cv2.drawContours(vis_img, [approx], -1, (0, 255, 0), 2)
                
                # 在轮廓中心标记编号
                M = cv2.moments(approx)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.putText(vis_img, f"{i}-{j}", (cx, cy), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                if cv2.contourArea(approx) < self.min_area:
                    continue
                # 存储多边形轮廓
                bright_polygons.append({
                    "lane_id": i,
                    "region_id": j,
                    "polygon": approx,
                    "area": cv2.contourArea(approx),
                    "mean_intensity": mean_val,
                    "threshold": bright_threshold
                })
        
        return vis_img, bright_polygons

    def transform_dashed_to_solid(self, img, bright_polygons):
        """
        将虚线车道线转换为实线，保持边缘连贯性
        Args:
            img: 原始图像 (BGR格式)
            bright_polygons: 检测到的亮块多边形信息列表
        Returns:
            solid_img: 转换后的实线图像 (虚线变为实线)
        """
        # 创建空白掩码用于构建实线车道线
        height, width = img.shape[:2]
        solid_mask = np.zeros((height, width), dtype=np.uint8)
        
        # 按车道ID分组亮块
        lane_polygons = {}
        for poly_info in bright_polygons:
            lane_id = poly_info["lane_id"]
            if lane_id not in lane_polygons:
                lane_polygons[lane_id] = []
            lane_polygons[lane_id].append(poly_info["polygon"])
        
        # 为每个车道线构建实线区域
        for lane_id, polygons in lane_polygons.items():
            if len(polygons) < 2:
                # 如果只有一个亮块，直接使用它
                cv2.fillPoly(solid_mask, polygons, 255)
            else:
                # 对亮块多边形按Y坐标排序
                sorted_polys = sorted(polygons, key=lambda poly: np.mean(poly[:, 0, 1]) if poly.ndim == 3 else np.mean(poly[:, 1]))
                
                # 创建当前车道的掩码
                lane_mask = np.zeros((height, width), dtype=np.uint8)
                
                # 绘制所有亮块到车道掩码
                cv2.fillPoly(lane_mask, sorted_polys, 255)
                
                # 计算亮块之间的连接桥梁
                connected_mask = self._connect_dashed_regions(lane_mask, sorted_polys)
                
                # 将连接后的区域添加到实线掩码
                solid_mask = np.bitwise_or(solid_mask, connected_mask)
        

        # 检查最靠近图像下边缘的mask位置
        img_h = img.shape[0]
        lowest_y = 0
        
        # 遍历solid_mask找到最低的非零点
        nonzero_y = np.nonzero(solid_mask)[0]
        if len(nonzero_y) > 0:
            lowest_y = np.max(nonzero_y)
            
        # 如果最低点距离底部超过100像素，返回False
        if lowest_y < img_h - 50:
            return False, img

        # 创建实线图像
        solid_img = img.copy()
        # 先用每个亮块的均值填充原有亮块区域
        for poly_info in bright_polygons:
            poly = poly_info["polygon"]
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [poly], 255)
            mean_color = cv2.mean(img, mask=mask)[:3]  # BGR
            mean_color = tuple(map(int, mean_color))
            solid_img[mask > 0] = mean_color
        
        # 再用全局均值或白色填充连接桥梁部分（即 solid_mask > 0 但不在任何亮块区域）
        all_bright_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        for poly_info in bright_polygons:
            cv2.fillPoly(all_bright_mask, [poly_info["polygon"]], 255)
        bridge_mask = (solid_mask > 0) & (all_bright_mask == 0)
        if np.any(bridge_mask):
            # 这里用所有亮块的均值，也可以用白色或绿色
            all_mean_color = np.mean([cv2.mean(img, mask=cv2.fillPoly(np.zeros(img.shape[:2], dtype=np.uint8), [poly_info["polygon"]], 255))[:3] for poly_info in bright_polygons], axis=0)
            all_mean_color = tuple(map(int, all_mean_color))
            solid_img[bridge_mask] = all_mean_color

        return True, solid_img

    def _connect_dashed_regions(self, lane_mask, polygons):
        """
        连接虚线区域，形成连续的车道线
        Args:
            lane_mask: 当前车道的掩码
            polygons: 排序后的亮块多边形列表
        Returns:
            connected_mask: 连接后的车道掩码
        """
        height, width = lane_mask.shape[:2]
        connected_mask = np.copy(lane_mask)
        
        # 形态学操作增强连通性
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
        connected_mask = cv2.morphologyEx(connected_mask, cv2.MORPH_CLOSE, kernel)
        
        # 提取中心线引导点
        center_points = []
        for poly in polygons:
            M = cv2.moments(poly)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                center_points.append((cx, cy))
        
        # 如果中心点足够形成连接线
        if len(center_points) >= 2:
            # 按Y坐标排序中心点
            center_points = sorted(center_points, key=lambda pt: pt[1])
            
            # 在点之间绘制样条曲线
            points_np = np.array(center_points, dtype=np.int32)
            curve = cv2.approxPolyDP(points_np, epsilon=1.5, closed=False)
            
            # 创建平滑的中心线
            for i in range(len(curve) - 1):
                pt1 = tuple(curve[i][0])
                pt2 = tuple(curve[i+1][0])
                cv2.line(connected_mask, pt1, pt2, 255, thickness=5)
        
        return connected_mask


def dataloader(data_dir: str):
    img_dir = os.path.join(data_dir, "img/camera11_0_compressed")
    gt_dir = os.path.join(data_dir, "lane_autolabel/trunk_label_ld_3d_refine2d")
    calib_path = os.path.join(data_dir, "calibs/camera11_0_compressed.json")
    if not os.path.exists(calib_path):
        raise FileNotFoundError(f"Calibration file not found: {calib_path}")

    for img_name in tqdm(sorted(os.listdir(img_dir))):
        img_path = os.path.join(img_dir, img_name)
        gt_path = os.path.join(gt_dir, img_name.replace(".jpg", ".json"))
        if not os.path.exists(gt_path):
            print(f"GT file not found: {gt_path}")
            continue
        yield img_path, gt_path, calib_path


if __name__ == "__main__":
    data_dir = "/mnt/nas316/temp/jira-19861/bags/19861/TAD_front_lidar_2025-06-14-16-25-30_176_all.bag"

    solid_generator = PSDudoSolidGenerator(min_area=10, ratio=0.5)

    _, _, calib_path = next(dataloader(data_dir))
    img3d_inst = IMG3D(json.load(open(calib_path, "r")))
    lane_visualizer = LaneVisualizer()

    for img_path, gt_path, _ in dataloader(data_dir):
        img = cv2.imread(img_path)
        gt = json.load(open(gt_path, "r"))
        tk_lanes = [LaneLine.from_dict(lane) for lane in gt]

        solid_lane_img, changed_lanes = solid_generator.run(img, tk_lanes, img3d_inst, lane_visualizer)

        # show bev and changed lanes
        res = lane_visualizer.visualize_tk_lanes_multiimg([solid_lane_img], changed_lanes, [img3d_inst])
        cv2.imshow("res", res)
        cv2.waitKey(0)
