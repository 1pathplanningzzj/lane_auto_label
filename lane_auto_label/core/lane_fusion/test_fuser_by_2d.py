import argparse
import os 
from lane_auto_label.core.lane_fusion.lane_fuser_by2d import LaneFusion,trans2d_to_3d
import os 
import argparse
import json
from tqdm import tqdm

from trajdb import PoseDB
from ppdb import PPDB
from img3d import IMG3D
from trunk_lane_devkit.data_type import LaneLine


def arg_parser():
    parser = argparse.ArgumentParser(description='Lane Fusion for Static Map Generation')
    parser.add_argument('--scene_dir', type=str, required=True, help='Directory containing pose data and lane detections')
    parser.add_argument('--out_dir', type=str, required=True, help='Output directory for results')
    parser.add_argument('--optimize', action='store_true', help='Enable outlier filtering and parameterization')
    parser.add_argument('--vis', action='store_true', help='Visualize results')
    parser.add_argument('--accumulate', type=int, default=10, help='Accumulation threshold')
    parser.add_argument('--distance', type=float, default=0.3, help='Distance threshold for point matching')
    parser.add_argument('--z_weight', type=float, default=1.0, help='Weight factor for Z coordinate in distance calculation')
    args = parser.parse_args()
    return args


def test_fusion():
    args = arg_parser()
    # 确保输出目录存在
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 创建融合器
    fusion = LaneFusion(
        accumulation_threshold=args.accumulate, 
        distance_threshold=args.distance, 
        max_merge_distance=1.0,
        poly_order=3,
        segment_length=20,
        resample_step=0.5,
        merge_threshold=1.0,
        outlier_std_threshold=0.5,
        min_points_per_segment=5,
        z_weight=args.z_weight
    )

    lane_dir = os.path.join(args.scene_dir, "lane_autolabel/lane_infer_2d")
    if not os.path.exists(lane_dir):
        print(f"Error: Lane directory not found: {lane_dir}")
        return
        
    lane_files = sorted([os.path.join(lane_dir, f) for f in os.listdir(lane_dir) if f.endswith(".json")])
    
    pose_db_path = os.path.join(args.scene_dir, "reconstruction/posedb")
    if not os.path.exists(pose_db_path):
        print(f"Error: PoseDB not found: {pose_db_path}")
        return
        
    pose_db = PoseDB(pose_db_path)

    pc_db_path = os.path.join(args.scene_dir, "reconstruction/")
    if not os.path.exists(pc_db_path):
        print(f"Error: PCDB not found: {pc_db_path}")
        return
    pp_db = PPDB(pc_db_path)
    
    # 处理帧数限制
    frame_step = 2  # todo cjs 
    
    print(f"Processing {len(lane_files)} frames with step {frame_step}...")
    
    # img3d inst 
    img3d_inst = IMG3D(json.load(open(os.path.join(args.scene_dir, "calibs/camera11_0_compressed.json"), "r")))

    # 处理每帧数据
    processed_frames = 0
    for i in tqdm(range(0, len(lane_files), frame_step)):
        lane_file = lane_files[i]
        try:
            with open(lane_file, "r") as f:
                frame_lanes = json.load(f)
                frame_lanes = [LaneLine.from_dict(lane) for lane in frame_lanes]
            
            # 提取时间戳 (假设文件名是时间戳)
            ts = int(os.path.splitext(os.path.basename(lane_file))[0])
            
            # 获取位姿
            pose = pose_db.get(ts)
            
            if not pose.status:
                print(f"Pose {ts} not found")
                continue
            
            # pcd = pp_db.query_front_pc(ts)
            pcd = pp_db.query_pc(ts,left=30,right=30,front=30,back=0,up=51,down=2,time_range=600)
            pcd = pcd[pcd[:, 0] < 30]
            # pcd = pcd[pcd[:, 0] > 10]
            # pcd = pcd[pcd[:, 2] > -0.5]
            # pcd = pcd[pcd[:, 2] < 0.5]
            pcd = pcd[:, :4]
            
            # # 过滤范围内的车道线
            # frame_lanes = fusion.filter_range(frame_lanes,
            #                                   x_min=10,
            #                                   x_max=40,
            #                                   y_min=-10,
            #                                   y_max=10,
            #                                   z_min=-5,
            #                                   z_max=5)
            frame_lanes = trans2d_to_3d(frame_lanes, pcd, img3d_inst)

            # 添加当前帧到融合器
            fusion.add_frame(frame_lanes, pose.data)
            processed_frames += 1
            
            if processed_frames % 100 == 0:
                print(f"Processed {processed_frames} frames...")
                
        except Exception as e:
            print(f"Error processing frame {lane_file}: {e}")
    
    print(f"Successfully processed {processed_frames} frames")
    
    # 可视化和保存结果
    if args.vis:
        fusion.vis_static_map(optimized=False)
        
        if args.optimize:
            fusion.vis_static_map(optimized=True)
            fusion.vis_static_map_on_img(scene_dir=args.scene_dir, optimized=True)
    
    # 保存地图
    output_file = os.path.join(args.out_dir, "static_lane_map.json")
    
    if args.optimize:
        # 获取优化后的地图
        optimized_lines, point_counts = fusion.optimize_map()
        map_data = {
            "lines": [line.tolist() for line in optimized_lines],
            "counts": point_counts
        }
    else:
        # 获取原始地图
        lines, counts = fusion.get_static_map()
        map_data = {
            "lines": [line.tolist() for line in lines],
            "counts": counts
        }
    
    with open(output_file, 'w') as f:
        json.dump(map_data, f, indent=2)
    print(f"Saved map to {output_file}")

    print("Processing complete.")


if __name__ == "__main__":
    test_fusion()