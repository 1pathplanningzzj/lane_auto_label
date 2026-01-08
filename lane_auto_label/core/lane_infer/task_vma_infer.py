#!/usr/bin/env python3
import sys
import os
import logging
import shutil
import json
import yaml
import gc
import requests
import cv2
import io
import numpy as np
from shapely import LineString
from PIL import Image
import base64
from typing import Dict, List, Any, Optional
from tqdm import tqdm
from taskflow import task

from lane_auto_label.utils.utils import NumpyEncoder

from lane_autolabel_vma.generator import VMAAutoGenerator
from trunk_lane_devkit.data_type import *
from img3d import IMG3D
from trunk_lane_devkit.visualizer import LaneVisualizer

from lane_auto_label.utils.utils import percent_chamfer_distance, interpolate_line_shapely
from lane_auto_label.utils.tk_line_utils import assemble_frameinfo_from_insts, collet_insts_from_frameinfo
from lane_auto_label.utils.img3d_utils import transform_pts_global2ego

def save_lanes(frameinfo: FrameInfo, out_path: str):
    """保存车道线结果到JSON文件"""
    res = frameinfo.to_dict()
    if out_path.endswith(".json"):
        with open(out_path, "w") as f:
            json.dump(res, f, indent=4, cls=NumpyEncoder)
            
class VMAClient:
    """
    Client for VMA inference flask service
    """
    def __init__(self, server_url):
        self.server_url = server_url
        
    # 读取图像并转换为二进制流
    def _img_to_bytes(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # OpenCV默认BGR，转换为RGB
        buf = io.BytesIO()
        Image.fromarray(img_rgb).save(buf, format='JPEG')
        return buf.getvalue()
    
    def _prepare_data(self, data_info):
        # prepare img data
        img = self._img_to_bytes(data_info["bev_map"])
        files = {'image': ('image.jpg', img, 'image/jpeg')}
        if data_info.get("view_map") is not None:
            view_img = self._img_to_bytes(data_info["view_map"])
            files['view_image'] = ('view_image.jpg', view_img, 'image/jpeg')
        
        # if data_info.get("z_map") is not None:
        #     z_img = self._img_to_bytes(data_info["z_map"])
        #     files['z_image'] = ('z_image.jpg', view_img, 'image/jpeg')
        
        # 准备JSON数据（包含矩阵和姿态参数）
        data = {}
        data['M_patch2bev'] = json.dumps(data_info["M_cropped_reverse"])
        data['M_bev2world'] = json.dumps(data_info["M_bev2world"])
        data['pose'] = json.dumps(data_info["pose"])
        
        return files, data
    
    def ping(self):
        """
        Check if the server is reachable.
        """
        try:
            response = requests.get(f"{self.server_url}/infer", timeout=3)
            return response
        except requests.exceptions.RequestException:
            return None

    def infer(self, data_info):
        """调用VMA推理服务，返回结果"""
        url = f"{self.server_url}/infer"
        
        files, data = self._prepare_data(data_info)

        try:
            # 使用multipart/form-data格式上传
            response = requests.post(url, files=files, data=data)
            response.raise_for_status()  # 抛出HTTP错误
            '''return jsonify(  { "status": "success",
                "classes": model.CLASSES,
                "pred_instances": {data: [N,50,2],
                                    "attr": { type: [N, 1], #(1,2,3)
                                            class: [N, 1] #(0,1,2)}
                } }
            })'''
            return response.json()
        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"Failed to connect to server: {e}") from e

class VMADetectionTask(task.Task):
    """
    BEV车道线检测任务
    基于VMA进行3D车道线推理
    """
    
    def __init__(self, server_url: str, config_path: str, img_topic: str = "camera11_0_compressed", **kwargs):
        super(VMADetectionTask, self).__init__()
        
        # todo(rui): add vma detector config
        self.server_url = server_url
        self.config_path = config_path
        self.img_topic = img_topic 
        self.postprocess_interp_interval = kwargs.get("postprocess_interp_interval", 0.2)
        self.postprocess_outlier_k_mad = kwargs.get("postprocess_outlier_k_mad", 3)
        
        # # 加载配置
        # with open(self.config_path, 'r') as f:
        #     self.configs = yaml.safe_load(f)
        
        self.non_overlap_ratio = 0.2
        self.bev_res = 0.05
        # todo(rui): replace by config passing
        self.data_generator = VMAAutoGenerator(
            bev_res=self.bev_res, # unit: meter/pixel
            crop_size=(1000, 1000),
            max_intensity_thresh=255,
        )
        
        
        # 初始化检测器
        self.detector = None
        self._initialize_detector()
    
    def requires(self):
        """定义任务输入"""
        return ['dataset_dir']
    
    def provides(self):
        """定义任务输出"""
        return ['bev_lane_inference_result']
    
    def _initialize_detector(self):
        self.detector = VMAClient(self.server_url)
        
        try:
            response = self.detector.ping()
            if response is not None and response.status_code == 200:
                print(f"Server of {self.server_url} is reachable!")
            else:
                print(f"Server of {self.server_url} ping")
        except Exception as e:
            print(f"Server of {self.server_url} ping fails!")
    
    def preprocess(self, dataset_dir):
        
        sample_trajectory_interval = \
        self.non_overlap_ratio * self.data_generator.crop_size[0] * self.data_generator.bev_res
        processed_data = self.data_generator.generate_per_image(
                                      bag_path=dataset_dir,
                                      sample_trajectory_interval=sample_trajectory_interval,
                                      ) 
        '''
        processed_data:[{
                "timestamp": int
                "img_name": ".jpg"
                "img_path"
                "bev_map": 
                "z_map": 
                "view_map": 
                'M_world2bev':
                'M_bev2world':
                'M_cropped':
                'M_cropped_reverse':
                'M_global2ego':
                'M_ego2global': 
                'M_cropped2ego':
                "pose": pose,
            }]
        '''
        return processed_data
    
    def deduplicate_lines(self, lines, dist_thresh, pt_percent=1):
        """
        Deduplicate lines using Chamfer Distance (no resampling).
        Args:
            lines:  [n,2] / [n, 3]
        """
        unique_lines = []
        ids = []

        for idx, line in enumerate(lines):
            is_duplicate = False
            for uline in unique_lines:
                dist = percent_chamfer_distance(line, uline, pt_percent)
                if dist < dist_thresh:
                    is_duplicate = True
                    logging.warning(
                        f"Remove the duplicate line with chamfer distance {dist} m!")
                    break
            if not is_duplicate:
                unique_lines.append(line)
                ids.append(idx)
        
        return unique_lines, ids
    
    def _remove_outliers_2d(self, line, degree=2, k_mad=2):
        x = line[:, 0]
        y = line[:, 1]
        
        var_x = np.var(x)
        var_y = np.var(y)

        if var_x >= var_y:
            # horizontal
            coeffs = np.polyfit(x, y, deg=degree)
            y_hat = np.polyval(coeffs, x)
            resid = np.abs(y - y_hat)

        else:
            # vertical
            coeffs = np.polyfit(y, x, deg=degree)
            x_hat = np.polyval(coeffs, y)
            resid = np.abs(x - x_hat)

        med = np.median(resid)
        mad = np.median(np.abs(resid - med)) + 1e-12
        thr = med + k_mad * 1.4826 * mad

        keep = resid <= thr
        return line[keep], keep
    
    def postprocess(self, line):
        """ postprocess infer result: 
            interpolate line, reorder direction if against proceeding direction
        """
        line = np.array(line)
        line_shapely = LineString(line)
        line_length = line_shapely.length
        ## reorder
        diff_sum = np.sum(line[:, 0][1:] - line[:, 0][:-1]) # calculate x-direction differ
        # inverse to proceeding direction
        if diff_sum / line_length < -0.1: # consider some nearly horizontal line
            line = line[::-1]
            
        ## remove outlier
        line, _ = self._remove_outliers_2d(
            line, k_mad=self.postprocess_outlier_k_mad)
        
        ## interpolate
        line = interpolate_line_shapely(line, self.postprocess_interp_interval)
        
        return line.tolist()
        
    def transform_line_2d_patch2ego(self, line, data_info):
        # calculate patch2ego trans matrix
        # ! [old methed]
        # # np.set_printoptions(linewidth=1000, suppress=True)
        # M_patch2bev = np.eye(4)
        # M_patch2bev[:3, :3] = data_info["M_cropped_reverse"] 
        # M_bev2global = np.eye(4)
        # M_bev2global[:3, :3] = data_info["M_bev2world"]
        # M_global2ego = np.array(data_info["M_global2ego"])
        # # M_patch2ego = M_global2ego @ M_bev2global @ M_patch2bev
        # # import pdb; pdb.set_trace()
        # # tansform line
        # line = np.array(line)
        # x, y = line[:, 0], line[:, 1]
        # # 2d trans: pts[2] = 1 (homogeneous coordinate)
        # pts = np.vstack([x, y, np.ones_like(x), np.ones_like(x)]) 
        
        # # # !: [vis] draw on bev
        # # draw_pts = M_patch2bev @ pts
        # # draw_pts = draw_pts[:2].T.astype(np.int32)
        # # draw_pts = draw_pts.reshape((-1, 1, 2))  # 转换成 (N,1,2) 形状
        # # cv2.polylines(self.bev_map, [draw_pts], isClosed=True, color=(0, 255, 0), thickness=5)
        
        # pts = M_bev2global @ M_patch2bev @ pts
        # # # !: [vis] draw on global
        # # self.lines_global.append(np.vstack([pts[:2], np.zeros_like(x), 250*np.ones_like(x)]).T)
        
        # # 3d trans: pts[2] = 0 (z value)
        # pts[2] = 0
        # pts_trans = M_global2ego @ pts
        # pts_trans[2] = 0 # !: assign z = 0, would be modified once getting z info
        # pts_trans = pts_trans[:-1].T
        # # print(pts_trans[::10])
        # # import pdb; pdb.set_trace()
        
        # ![new method]
        line = np.array(line)
        x, y = line[:, 0], line[:, 1]
        pts = np.vstack([x, y, np.ones_like(x)])
        M_cropped2ego = data_info["M_cropped2ego"]
        pts_trans = M_cropped2ego @ pts
        pts_trans[-1] = 0 # !: assign z = 0
        pts_trans = pts_trans.T
        
        # predict z by z plane fitting in global coord
        x, y = pts_trans[:, 0], pts_trans[:, 1]
        a, b, c = data_info["z_plane_params"]
        z = a * x  + b * y + c
        pts_trans = np.vstack([x, y, z]).T
        
        return pts_trans
    
    def save_vis_res(self, img_base64, save_path):
        img_bytes = base64.b64decode(img_base64)
        img_array = np.frombuffer(img_bytes, np.uint8)
        img_cv = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        cv2.imwrite(save_path, img_cv)
        
    def save_vis_proj2img_res(self, img_path, calib_path, lines_tk, output_dir):
        calib_img3d = IMG3D(json.load(open(calib_path, "r")))
        img = cv2.imread(img_path)
        img = calib_img3d.img_remap(img)

        visualizer = LaneVisualizer()
        lane_res = visualizer.visualize_tk_lanes_multiimg(
            [img], lines_tk, [calib_img3d],
            x_range=[-10, 100], y_range=[-20, 20], z_range=[-3, 3]
            )
        cv2.imwrite(os.path.join(output_dir, os.path.basename(img_path)), lane_res)
    
    def execute(self, dataset_dir: str, **kwargs):
        """执行vma车道线检测"""
        # try:
            
        # if not os.path.exists(self.config_path):
        #     raise ValueError(f"配置文件不存在: {self.config_path}")
        
        result_vis_path = os.path.join(dataset_dir, kwargs.get("vis_dir", "lane_autolabel/vma_infer_vis"))
        result_json_path = os.path.join(dataset_dir, kwargs.get("output_dir", "lane_autolabel/vma_infer"))
        if os.path.exists(result_vis_path):
            shutil.rmtree(result_vis_path)
        os.makedirs(result_vis_path)
        if os.path.exists(result_json_path):
            shutil.rmtree(result_json_path)
        os.makedirs(result_json_path)
            
        proj2img = kwargs.get("proj2img", False)
        if proj2img:
            result_vis_proj2img_path = os.path.join(
                dataset_dir, kwargs.get("vis_proj2img_dir", "lane_autolabel/vma_infer_vis_proj2img"))
            if os.path.exists(result_vis_proj2img_path):
                shutil.rmtree(result_vis_proj2img_path)
            os.makedirs(result_vis_proj2img_path)
        
        processed_data = self.preprocess(dataset_dir)
        # self.lines_global = []
        # self.bev_map = cv2.imread("/ssd2T/zhurui/lane-toolkit/lane_autolabel_vma/pcd_overall.jpg")
        # # import pdb; pdb.set_trace()
        
        success_count = 0
        total_images = len(processed_data)
        print(f"开始处理 {total_images} 张图片...")
        
        for data_info in tqdm(processed_data, desc="VMA车道线检测进度"):
            img_name = data_info["img_name"]
            
            try:
                result = self.detector.infer(data_info)
            except Exception as e:
                import pdb; pdb.set_trace()
                print(f"处理图片 {img_name} 时出错: {str(e)}")
                continue 
            
            preds = result["pred_instances"]["data"] # [N, 50, 2] refered ego frame
            preds_class = result["pred_instances"]["attr"]["class"] # [N]: ['lane_line', 'curb', 'stop_line'] :[0, 1, 2]
            # [N]: lane_line: [1, 2, 3] (solid, dashed, unknown); 
            #      curb: [1, 3] (road_boundary, other)
            preds_type = result["pred_instances"]["attr"]["type"]
            
            # # ! [temp]: filter out lane_line beyond nearest boundary
            # kept_ids = self.filter_lanes_beyond_curb(preds, preds_class, data_info)
            # preds = [preds[idx] for idx in kept_ids]
            # preds_class = [preds_class[idx] for idx in kept_ids]
            # preds_type = [preds_type[idx] for idx in kept_ids]
            
            collects = []
            for i, (pred, pred_class, pred_type) in \
                enumerate(zip(preds, preds_class, preds_type)):
                # if pred_class != 0: # !: currently only use lane_line info
                #     continue
                if pred_class == 0:
                    LineCat = LaneLine
                elif pred_class == 1:
                    LineCat = Curb
                else:
                    continue
                
                if pred_type == 3: # unknown/other
                    pred_type = 1 # default: solid/road_edge
                
                pred_ego = self.transform_line_2d_patch2ego(pred, data_info)
                pred_interp = self.postprocess(pred_ego)
                
                pts = [Pt(*pt) for pt in pred_interp]
                line_tk = LineCat(pts=pts, line_type=pred_type)
                
                collects.append(line_tk)
                
            ## deduplicate
            lines_np = [np.array(line_tk.get_pts()).T for line_tk in collects] 
            _, kept_ids = self.deduplicate_lines(
                lines=lines_np,
                dist_thresh=2*self.postprocess_interp_interval,
                pt_percent=0.9
            )
            collects = [collects[id] for id in kept_ids]
            
            # save infer result
            frameinfo = assemble_frameinfo_from_insts(collects)
            json_save_path = os.path.join(result_json_path, 
                                            img_name.replace(".jpg", ".json"))
            save_lanes(frameinfo, json_save_path)
                
            # save vis result
            self.save_vis_res(result["vis_result"], 
                                os.path.join(result_vis_path, img_name)) 
            
            if proj2img:
                self.save_vis_proj2img_res(
                    data_info["img_path"],
                    os.path.join(dataset_dir, "calibs/camera11_0_compressed.json"),
                    collects,
                    result_vis_proj2img_path,
                )
            
            success_count += 1
            
        # # !: [vis]  
        # cv2.imwrite("/ssd2T/zhurui/lane-toolkit/lane_autolabel_vma/pcd_overall_det.jpg", self.bev_map)
        # raw_pcd = self.data_generator.load_pcd(dataset_dir + "/annotation_raw_data/merged.pcd")
        # raw_pcd = raw_pcd[raw_pcd[:, 0] > 2000]
        # import pdb; pdb.set_trace()
        
        # raw_pcd = np.vstack([raw_pcd, np.array(self.lines_global).reshape(-1, 4)])
        # bev_map, z_map, view_map = self.data_generator.proj_pcd_to_bev(raw_pcd, dataset_dir)
        # cv2.imwrite("/ssd2T/zhurui/lane-toolkit/lane_autolabel_vma/global_det.jpg", bev_map)
        # # import pdb; pdb.set_trace()
        
        print(f"VMA车道线检测完成！")
        print(f"成功处理: {success_count}/{total_images} 张图片")
        print(f"可视化结果保存在: {result_vis_path}")
        print(f"JSON结果保存在: {result_json_path}")
        
        return {
            "status": "success",
            "processed_images": success_count,
            "total_images": total_images,
            "success_rate": success_count / total_images if total_images > 0 else 0,
            "vis_path": result_vis_path,
            "json_path": result_json_path
        }
            
        # except Exception as e:
        #     raise Exception(f"BEV车道线检测失败: {e}")
        
    def filter_lanes_beyond_curb(self, preds, preds_class, data_info):
        preds_y_mean = []
        for pred in preds:
            pred_ego = self.transform_line_2d_patch2ego(pred, data_info)
            pred_y_mean = np.mean(pred_ego[1])
            preds_y_mean.append(pred_y_mean)
        
        curb_y_mean = [y for y, c in zip(preds_y_mean, preds_class) if c == 1]
        if len(curb_y_mean) == 0:
            curb_l, curb_r = -1e8, 1e8
        else:
            curb_l = np.min(curb_y_mean)
            curb_r = np.max(curb_y_mean)
            if curb_l >= 3/2:
                curb_l = -1e8
            if curb_r <= -3/2:
                curb_r = 1e8
        
        kept_ids = [i for i, y in enumerate(preds_y_mean) if curb_l-0.2 < y < curb_r+0.2]
        
        return kept_ids

if __name__ == "__main__":
    
    pipeline_config_path = "lane_auto_label/config/autolabeler_pipeline_vma.yaml"
    # dataset_dir = "/home/zhurui/nas317_103/data_extraction/0656/0701/data/ramps/manual/TAD_front_lidar_2025-07-01-16-09-00_80_all.bag"
    # dataset_dir = "/home/zhurui/nas316/temp/TAD_front_lidar_2025-07-28-10-23-37_49_all_0.bag"
    # dataset_dir = "/home/zhurui/nas317_69/data_extraction/lane/12w2/to_supplier/TAD_front_lidar_2025-12-15-17-42-53_27_all.bag"
    dataset_dir = "/home/zhurui/nas317_69/data_extraction/lane/12w2/data/TAD_front_lidar_2025-12-15-17-23-53_8_all.bag"
    
    with open(pipeline_config_path, 'r') as f:
        pipeline_configs = yaml.safe_load(f)
    params = pipeline_configs["tasks"]["lane_inference_3d"]["params"]
    
    vma_detection_task = VMADetectionTask(
        # config_path=None,
        # img_topic="camera11_0_compressed",
        **params,
    )
    
    result = vma_detection_task.execute(dataset_dir=dataset_dir, **params)
    print(f"任务执行结果: {result}") 
    
