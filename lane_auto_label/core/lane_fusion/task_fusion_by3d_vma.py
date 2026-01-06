import os
import json
from tqdm import tqdm
import yaml
import numpy as np
from taskflow import task
from taskflow.types import failure
import logging
logging.basicConfig(level=logging.INFO)
from trajdb import PoseDB
from trunk_lane_devkit.visualizer import LaneVisualizer
from trunk_lane_devkit.data_type import *

from lane_auto_label.core.lane_fusion.utils import filter_range, trans3d_to_3d
from lane_auto_label.core.lane_fusion.fuser import LaneFusionVMA
from lane_auto_label.core.lane_fusion.base_fusion_task import BaseLaneFusionTask
from lane_auto_label.utils.utils import interpolate_line_shapely
from lane_auto_label.utils.tk_line_utils import (
    LineCat2ClassName, LineClassName2Cat,
    assemble_frameinfo_from_insts, collet_insts_from_frameinfo)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
    )

class LaneFusionTask3D_VMA(BaseLaneFusionTask):
    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)
        self.fix_z = kwargs.get("fix_z", True)
        self.trans3d_distance_threshold = kwargs.get("trans3d_distance_threshold", 0.2)
        self.trans3d_z_tolerance = kwargs.get("trans3d_z_tolerance", 0.1)
        self.infer_res_dir = kwargs.get("infer_res_dir")
        
        self.filter_range_x_min = kwargs.get("", 0)
        self.filter_range_x_max = kwargs.get("", 40)
        self.filter_range_y_min = kwargs.get("", -20)
        self.filter_range_y_max = kwargs.get("", 20)
        self.filter_range_z_min = kwargs.get("", -5)
        self.filter_range_z_max = kwargs.get("", 5)

        self.front = kwargs.get("", 40)
        self.back = kwargs.get("", 0)
        self.left = kwargs.get("", 20)
        self.right = kwargs.get("", 20)
        self.up = kwargs.get("", 5)
        self.down = kwargs.get("", 0)
        
    def initialize_fuser(self, **kwargs):
        self.fuser = LaneFusionVMA(**kwargs)

    def get_lane_directory(self, scene_dir):
        return os.path.join(scene_dir, self.infer_res_dir)

    def preprocess_lanes(self, lanes):
        """ crop to roi range """
        # clip range 
        res_lanes=filter_range(lanes, 
                                x_min=self.filter_range_x_min, x_max=self.filter_range_x_max, 
                                y_min=self.filter_range_y_min, y_max=self.filter_range_y_max, 
                                z_min=self.filter_range_z_min, z_max=self.filter_range_z_max)

        return res_lanes
    
    def execute(self, *args, **kwargs):
        """
            Execute lane fusion task following these steps:
            1. Execute line fusion for each line_type
            2. Optimize global fused lines
                ** remove outlier points
            3. Refine intersecting lines
                ** determine connected lines
                ** add center point as new intersection point for connected line group
                ** refine parts of lines near center point
                ** connect lines with the same attributes (line_type)
                ** assign ids
            4. Visualize on overall pcd map
            5. Generate pseudo labels
        """
        # ============== initialize ===============
        optimize = kwargs.get('optimize')
        vis = kwargs.get('vis')
        
        scene_dir = kwargs.get('scene_dir')
        if not scene_dir:
            raise ValueError("scene_dir is required")
        # out_dir = kwargs.get('out_dir')
        # # if not out_dir:
        # #     raise ValueError("out_dir is required")
        
        vis_dir = kwargs.get("vis_dir")
        vis_dir = os.path.join(scene_dir, vis_dir)
        os.makedirs(vis_dir, exist_ok=True)
        
        infer_res_dir = self.get_lane_directory(scene_dir)
        if not os.path.exists(infer_res_dir):
            raise FileNotFoundError(f"Lane directory not found: {infer_res_dir}")
        infer_res_files = sorted([os.path.join(infer_res_dir, f) \
            for f in os.listdir(infer_res_dir) if f.endswith(".json")])
        
        pose_db_path = os.path.join(scene_dir, "reconstruction/posedb")
        if not os.path.exists(pose_db_path):
            raise FileNotFoundError(f"PoseDB not found: {pose_db_path}")
        pose_db = PoseDB(pose_db_path)
        
        pcd_path = os.path.join(scene_dir, "annotation_raw_data/merged.pcd")
        
        # ============= 0. Select Category ============
        # determine Line Categories that need to be processed
        LineCats = [LaneLine, Curb] # todo(rui): add to task config
        line_type_enum_items_all = []
        for LineCat in LineCats:
            line_type_enum_items_all += [x for x in LineCat.get_attr_enum("line_type")]
        
        # ============== 1. Fuse ===============
        ## group inst info by linetype over total frames,  
        ##  which will be fuse seperately in fusion
        frames_info_all_linetypes = {x: {} for x in line_type_enum_items_all}
        
        for infer_res_file in infer_res_files:
            # obtain pose info
            ts = int(os.path.splitext(os.path.basename(infer_res_file))[0])
            try:
                pose = pose_db.get(ts + kwargs.get("timeshift", 0))
            except Exception as e:
                print(f"Error getting pose for {ts}: {e}")
                continue
            # if not pose.status: # ?
            #     continue
            
            with open(infer_res_file, "r") as f:
                frame_json_info = json.load(f)
            frame_info = FrameInfo.from_dict(frame_json_info)
            
            # obtain inst info for each linetype
            frame_info_all_linetypes = {x: [] for x in line_type_enum_items_all}
            for LineCat in LineCats:
                insts = frame_info.get(LineClassName2Cat[LineCat])
                for inst in insts:
                    frame_info_all_linetypes[inst._line_type].append(inst)
            # update total frames info
            for line_type in line_type_enum_items_all:
                insts = frame_info_all_linetypes[line_type]
                if len(insts) == 0:
                    continue
                frames_info_all_linetypes[line_type].update({
                    ts: {"pose": pose, "insts": insts}
                })
        
        ## fuse processing
        insts_all = []
        for LineCat in LineCats:
            linetypes = [x for x in LineCat.get_attr_enum("line_type")]
            for linetype in linetypes:
                logging.info(f"Start fusing instances of {linetype}.")
                frames_info_per_linetype = frames_info_all_linetypes[linetype]
                
                if len(frames_info_per_linetype) == 0:
                    logging.warning(f"Empty instances of {linetype}. Skip!")
                    continue
                
                self.fuser.reset()
                frames_info_per_linetype = dict(sorted(frames_info_per_linetype.items(), 
                                                key=lambda x: x[0])) # sort by ts
                for ts, frame_info_per_linetype in tqdm(frames_info_per_linetype.items(),
                                            desc=f"Excuting line fusion on {str(linetype)}"):
                    
                    pose = frame_info_per_linetype["pose"]
                    lanes = frame_info_per_linetype["insts"]
                    
                    lanes = self.preprocess_lanes(lanes)
                    # !: [fuse] add points to the end of line without reordering
                    self.fuser.add_frame(lanes, pose.data)
                
                # save gloabal lines  
                lines_per_linetype, _ = self.fuser.get_static_map() # List[np.ndarray], shape [N, ..., 3]
                for line in lines_per_linetype:
                    # interpolate
                    line = interpolate_line_shapely(
                        line, spacing=kwargs.get("interp_interval"))
                    # convert to LaneLine
                    pts = [Pt(*pt) for pt in line]
                    line_tk = LineCat(pts=pts, line_type=linetype)
                    insts_all.append(line_tk)
                
        # import pdb; pdb.set_trace()
        
        # ============== 2. Optimize ===============
        if optimize:
            overlap_dist_thresh = kwargs.get("overlap_dist_thresh")
            insts_all = self.fuser.remove_overlapped_lines(insts_all, overlap_dist_thresh)
        
        # ====== 3. Refine intersecting lines ======
        # todo(rui): implement merge
        intersect_thresh = kwargs.get("intersect_thresh")
        refine_cosine_thresh = kwargs.get("refine_cosine_thresh")
        refine_overlap_thresh = kwargs.get("refine_overlap_thresh")
        
        insts_all = self.fuser.refine_intersecting_lines(
            insts_all, intersect_thresh, refine_cosine_thresh, refine_overlap_thresh
        )
        # ============== 4. Sparsification ==========
        sparsificate_thresh = kwargs.get("sparsificate_thresh")
        sparsificate_weights = kwargs.get("sparsificate_weights")
        insts_all = self.fuser.sparsificate_lines(
            insts_all, sparsificate_thresh, sparsificate_weights
        )
        
        # ============== 5. Visualize ===============
        if vis:
            # self.fuser.vis_static_map_on_pcd(lines_all, pcd_path, vis_dir) # !: pcd map's too large to open
            # import pdb; pdb.set_trace()
            self.fuser.vis_static_map_plain(insts_all, vis_dir)
        
        # ======== 6. Generate pseudo labels ========
        generate_frame_step = kwargs.get("generate_frame_step", 1)
        generate_roi_range = kwargs.get("generate_roi_range", [0, 150, -20, 20, -10, 10])
        matched_csv_path = kwargs.get("matched_csv_path", None)
        self.fuser.vis_static_map_on_img(insts_all, 
                                         scene_dir, 
                                         matched_csv_path, 
                                         generate_frame_step, 
                                         generate_roi_range)
        
        return


if __name__ == "__main__":
    # scene_dir="/home/zhurui/nas317_103/data_extraction/0656/0701/data/ramps/manual/TAD_front_lidar_2025-07-01-16-09-00_80_all.bag"
    scene_dir="/home/zhurui/nas317_69/data_extraction/lane/12w2/data/TAD_front_lidar_2025-12-10-10-37-36_4_20to40.bag"
    
    pipeline_config_path = "lane_auto_label/config/autolabeler_pipeline_vma.yaml"
    with open(pipeline_config_path, 'r') as f:
        pipeline_configs = yaml.safe_load(f)
    params = pipeline_configs["tasks"]["lane_fusion"]["params"]
    
    
    fusion_task = LaneFusionTask3D_VMA(
        name="lane_fusion_3d",
        **params
    )
    
    result = fusion_task.execute(
        scene_dir=scene_dir,
        **params
    )
    print(result)