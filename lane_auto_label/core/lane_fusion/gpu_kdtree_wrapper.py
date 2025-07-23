import numpy as np
import cupy as cp
from typing import Tuple, Optional, Union
import warnings

try:
    from cupyx.scipy.spatial import cKDTree as CuPyKDTree
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    warnings.warn("CuPy not available, falling back to CPU KDTree")

class GPU_KDTree:
    """
    GPU加速的KDTree包装器，提供与scipy.spatial.KDTree兼容的接口
    """
    
    def __init__(self, data: np.ndarray, use_gpu: bool = True):
        """
        初始化GPU KDTree
        
        Args:
            data: 输入数据，形状为(N, D)
            use_gpu: 是否使用GPU加速
        """
        self.data = data
        self.use_gpu = use_gpu and CUPY_AVAILABLE
        
        if self.use_gpu:
            # 将数据转移到GPU
            self.gpu_data = cp.asarray(data)
            self.tree = CuPyKDTree(self.gpu_data)
        else:
            # 回退到CPU版本
            from scipy.spatial import KDTree
            self.tree = KDTree(data)
    
    def query(self, 
              x: Union[np.ndarray, cp.ndarray], 
              k: int = 1, 
              distance_upper_bound: Optional[float] = None) -> Tuple[Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray]]:
        """
        查询最近邻
        
        Args:
            x: 查询点，形状为(M, D)或(D,)
            k: 返回的最近邻数量
            distance_upper_bound: 距离上界
            
        Returns:
            distances: 距离数组
            indices: 索引数组
        """
        if self.use_gpu:
            # 确保查询点在GPU上
            if isinstance(x, np.ndarray):
                x_gpu = cp.asarray(x)
            else:
                x_gpu = x
                
            # 处理单个查询点的情况
            if x_gpu.ndim == 1:
                x_gpu = x_gpu.reshape(1, -1)
                
            distances, indices = self.tree.query(x_gpu, k=k, distance_upper_bound=distance_upper_bound)
            
            # 将结果转移到CPU
            if isinstance(distances, cp.ndarray):
                distances = cp.asnumpy(distances)
            if isinstance(indices, cp.ndarray):
                indices = cp.asnumpy(indices)
            
            # 如果是单个查询点，返回标量结果
            if x.ndim == 1:
                return distances[0], indices[0]
            else:
                return distances, indices
        else:
            return self.tree.query(x, k=k, distance_upper_bound=distance_upper_bound)
    
    def query_ball_point(self, 
                        x: Union[np.ndarray, cp.ndarray], 
                        r: float) -> list:
        """
        查询半径范围内的所有点
        
        Args:
            x: 查询点
            r: 搜索半径
            
        Returns:
            每个查询点的邻居索引列表
        """
        if self.use_gpu:
            if isinstance(x, np.ndarray):
                x_gpu = cp.asarray(x)
            else:
                x_gpu = x
                
            result = self.tree.query_ball_point(x_gpu, r)
            
            # 将结果转移到CPU
            if isinstance(result, list):
                result = [cp.asnumpy(r) if isinstance(r, cp.ndarray) else r for r in result]
                
            return result
        else:
            return self.tree.query_ball_point(x, r)

# 为了保持兼容性，提供一个别名
KDTree = GPU_KDTree 