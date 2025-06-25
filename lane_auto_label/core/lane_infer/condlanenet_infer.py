import os 
import cv2
from tqdm import tqdm
import sys
import json
from img3d import IMG3D

sys.path.append("/home/cjs/trunk_ws/tools/model_tools/tk_lane_infer")
from tk_lane_infer.infer.condalanenet import condalanenet, condalanenet_v2, process_video


int2type = {
    0: "solid",
    1: "dashed",
    2: "other",
}

def save_result(result_path, xs, ys, lane_types, num):
    with open(result_path, "w") as f:
        json_content = {
            "xs": xs,
            "ys": ys,
            "lane_types": lane_types,
            "num": num,
        }
        f.write(json.dumps(json_content))

if __name__ == "__main__":
    # 图片推理
    if True:  # 设置为True可以运行图片推理
        img_dir = "/mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/img/camera11_0_compressed"
        model_path = "/home/cjs/trunk_ws/tools/model_tools/tk_lane_infer/tk_lane_infer/models/condalanenet_baseline.onnx"
        cam_info_path = "/mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/calibs/camera11_0_compressed.json"
        img3d_inst = IMG3D(json.load(open(cam_info_path, "r")))
        result_vis_path = "/mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/map_vis_2d/"
        os.makedirs(result_vis_path, exist_ok=True)
        result_json_path = "/mnt/disk2T/process/auto_label/TAD_front_lidar_2025-02-05-15-02-04_59_0to60.bag/trunk_label_ld_2d/"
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