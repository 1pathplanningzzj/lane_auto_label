import json
import numpy as np
from scipy.spatial.distance import cdist
from shapely.geometry import LineString

class NumpyEncoder(json.JSONEncoder):
    """用于处理numpy数据类型的JSON编码器"""
    def default(self, obj):
        if isinstance(obj, np.float32):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)
    
def chamfer_distance(line1: np.ndarray, line2: np.ndarray, method="mean"):
    """
    Compute Chamfer Distance between two polylines.
    line1: [N, 2] / [N, 3]
    line2: [M, 2] / [M, 3]
    """
    dists = cdist(line1, line2)  # [N, M]
    cd1 = np.mean(np.min(dists, axis=1))
    cd2 = np.mean(np.min(dists, axis=0))
    if method == "mean":
        return (cd1 + cd2) / 2
    elif method == "single":
        return cd1
    else:
        raise ValueError

def percent_chamfer_distance(line1: np.ndarray, line2: np.ndarray, percent=1.0):
    """
    Compute percent-based Chamfer Distance between two polylines.

    Args:
        line1: [N, 2] / [N, 3]
        line2: [M, 2] / [M, 3]


    Returns:
        float: Chamfer Distance
    """
    dists = cdist(line1, line2)
    
    min_d1 = np.min(dists, axis=1)
    k1 = max(1, int(len(min_d1) * percent))
    cd1 = np.mean(np.partition(min_d1, k1-1)[:k1])
    
    min_d2 = np.min(dists, axis=0)
    k2 = max(1, int(len(min_d2) * percent))
    cd2 = np.mean(np.partition(min_d2, k2-1)[:k2])

    return (cd1 + cd2) / 2

def interpolate_line_shapely(points, spacing):
    """
    interpolate by equal spacing
    points: [N, 2] / [N, 3]
    """
    pts = np.asarray(points)
    pt_num = pts.shape[1]
    line_shapely = LineString(pts)
    line_length = line_shapely.length
    
    sample_num = int(line_length // spacing) + 1
    distances = np.linspace(0, line_length, sample_num)
    sampled_points = np.array(
        [list(line_shapely.interpolate(distance).coords[0]) for distance in distances]
    ).reshape(-1, pt_num)
    
    return sampled_points