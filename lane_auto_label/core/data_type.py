# define the data type for lane auto label

from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
from enum import Enum, auto
import json

from img3d import IMG3D
from trunk_lane_devkit.data_type import LaneLine


@dataclass
class ImageInfo:
    """Image information"""
    name: str
    image_path: str
    calib: IMG3D

    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'image_path': self.image_path,
            'calib': json.dumps(self.calib.cam_info, indent=4)
        }

@dataclass
class BaseFrame:
    image_info: List[ImageInfo]
    lidar_path: str
    odom: IMG3D
    metadata: Dict
    
    def to_dict(self) -> Dict:
        """Convert to dictionary format"""
        return {
            'image_info': self.image_info.to_dict(),
            'lidar_path': self.lidar_path,
            'odom': self.odom.to_dict(),
            'metadata': self.metadata
        }


@dataclass
class LaneAutoLabelFrame(BaseFrame):
    """Lane auto label frame"""
    lane_lines: List[LaneLine]

    def to_dict(self) -> Dict:
        data = super().to_dict()
        data['lane_lines'] = [line.to_dict() for line in self.lane_lines]
        return data
