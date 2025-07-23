import os 
import cv2
from tqdm import tqdm
import sys
import json
from typing import Dict

from img3d import IMG3D
from trunk_lane_devkit.data_type import LaneLine, LinePt, LaneLineType
from lane_auto_label.core.data_type import BaseFrame, LaneAutoLabelFrame

sys.path.append("/home/cjs/trunk_ws/tools/model_tools/tk_lane_infer")
from tk_lane_infer.infer.condalanenet import condalanenet, condalanenet_v2, process_video

from lane_auto_label.core.lane_infer.base_infer import BaseModelInfer

int2type = {
    0: 1,  # single solid
    1: 2,  # single dashed
    2: 3,  # other
}

def save_result(result_path, xs, ys, lane_types, num):
    res = []
    for x, y, lane_type in zip(xs, ys, lane_types):
        lane_type = int2type[lane_type]
        pts = []
        for i in range(len(x)):
            pts.append(LinePt(x[i], y[i], 0))
        res.append(LaneLine(pts, line_type=LaneLineType(lane_type)).to_dict())

    with open(result_path, "w") as f:
        f.write(json.dumps(res, indent=4))

def infer_scenes(data_dirs, model_path):
    for data_dir in data_dirs:
        img_dir = os.path.join(data_dir, "img/camera11_0_compressed")
        cam_info_path = os.path.join(data_dir, "calibs/camera11_0_compressed.json")
        img3d_inst = IMG3D(json.load(open(cam_info_path, "r")))
        result_vis_path = os.path.join(data_dir, "lane_autolabel/lane_infer_vis_2d/")
        os.makedirs(result_vis_path, exist_ok=True)
        result_json_path = os.path.join(data_dir, "lane_autolabel/lane_infer_2d/")
        os.makedirs(result_json_path, exist_ok=True)
        for img_name in tqdm(sorted(os.listdir(img_dir))):
            abs_img_path = os.path.join(img_dir, img_name)
            img = cv2.imread(abs_img_path)
            img = img3d_inst.img_remap(img)
            x_s, y_s, lane_types, num, img_show = condalanenet_v2(img,
                                                               onnx_path=model_path,
                                                               vis_flag=True)

            cv2.imwrite(f"{result_vis_path}{img_name}", img_show)
            save_path = os.path.join(result_json_path, img_name.replace(".jpg", ".json"))
            save_result(save_path, x_s, y_s, lane_types, num)


class CondLanenetInfer(BaseModelInfer):
    def __init__(self, config: Dict):
        super().__init__(config)
        self.model_path = config['model_path']
        self.img_topic = config['img_topic']
        

    def infer(self, data: BaseFrame) -> BaseFrame:
        img_info = None 
        for image_info in data.image_info:
            if image_info.topic == self.img_topic:
                img_info = image_info
                break
        if img_info is None:
            raise ValueError(f"img_info not found in data: {self.img_topic}")
        
        img = cv2.imread(img_info.image_path)
        img = img_info['calib'].img_remap(img)
        x_s, y_s, lane_types, num, img_show = condalanenet_v2(img,
                                                               onnx_path=self.model_path,
                                                               vis_flag=True)
        tk_lines = []
        res = []
        for x, y, lane_type in zip(x_s, y_s, lane_types):
            lane_type = int2type[lane_type]
            pts = []
            for i in range(len(x)):
                pts.append(LinePt(x[i], y[i], 0))
            res.append(LaneLine(pts, line_type=LaneLineType(lane_type)).to_dict())
        
        data.metadata['lines3d'] = tk_lines
        return data

    def output(self, data: Dict) -> json:
        pass


if __name__ == "__main__":
    model_path = "/home/cjs/trunk_ws/tools/model_tools/tk_lane_infer/tk_lane_infer/models/condalanenet_baseline.onnx"
    # 图片推理
    data_dirs = [
        "/mnt/disk2T/process/auto_label/0722/TAD_front_lidar_2025-07-01-10-04-26_18_all.bag",
    ]
    infer_scenes(data_dirs, model_path)

    # # 视频推理
    # video_path = "/home/chenjiansong/projects/basement/data_tools/tk_lane_infer/data/videos/TAD_front_vision_2025-05-14-16-02-27_57_camera11_0_compressed.mp4"  # 修改为你的视频路径
    # model_path = "tk_lane_infer/models/condalanenet_baseline.onnx"
    # cam_info_path = "./data/calib/camera11_0_compressed.json"
    # output_path = "/home/chenjiansong/projects/basement/data_tools/tk_lane_infer/data/result_videos/TAD_front_vision_2025-05-14-16-02-27_57_camera11_0_compressed.mp4"
    
    # process_video(
    #     video_path=video_path,
    #     onnx_path=model_path,
    #     cam_info_path=cam_info_path,
    #     output_path=output_path,
    #     vis_flag=True
    # )