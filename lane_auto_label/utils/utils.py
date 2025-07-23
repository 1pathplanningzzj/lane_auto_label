import json
import numpy as np


class NumpyEncoder(json.JSONEncoder):
    """用于处理numpy数据类型的JSON编码器"""
    def default(self, obj):
        if isinstance(obj, np.float32):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

