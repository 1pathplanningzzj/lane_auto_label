from lane_auto_label.core.lane_fusion.task_fusion_by2d import LaneFusionTask2D
from lane_auto_label.core.lane_fusion.task_fusion_by3d import LaneFusionTask3D


class LaneFusionTaskFactory:
    """车道线融合任务工厂类"""
    
    @staticmethod
    def create_task(task_type, name, **kwargs):
        """
        创建车道线融合任务
        
        Args:
            task_type (str): 任务类型，'2d' 或 '3d'
            name (str): 任务名称
            **kwargs: 其他参数
            
        Returns:
            BaseLaneFusionTask: 对应的融合任务实例
            
        Raises:
            ValueError: 当任务类型不支持时抛出异常
        """
        if task_type.lower() == '2d':
            return LaneFusionTask2D(name, **kwargs)
        elif task_type.lower() == '3d':
            return LaneFusionTask3D(name, **kwargs)
        else:
            raise ValueError(f"Unsupported task type: {task_type}. Supported types: '2d', '3d'")
    
    @staticmethod
    def get_supported_types():
        """获取支持的任务类型列表"""
        return ['2d', '3d']
    
    @staticmethod
    def get_task_description(task_type):
        """获取任务类型描述"""
        descriptions = {
            '2d': '2D车道线融合任务，从2D检测结果转换为3D进行融合',
            '3d': '3D车道线融合任务，直接使用3D检测结果进行融合'
        }
        return descriptions.get(task_type.lower(), '未知任务类型')


if __name__ == "__main__":
    # 使用示例
    scene_dir = "/path/to/scene"
    out_dir = "/path/to/output"
    
    # 创建2D融合任务
    task_2d = LaneFusionTaskFactory.create_task(
        '2d', 
        'lane_fusion_2d',
        optimize=True,
        vis=True
    )
    
    # 创建3D融合任务
    task_3d = LaneFusionTaskFactory.create_task(
        '3d', 
        'lane_fusion_3d',
        optimize=True,
        vis=True
    )
    
    print("支持的任务类型:", LaneFusionTaskFactory.get_supported_types())
    print("2D任务描述:", LaneFusionTaskFactory.get_task_description('2d'))
    print("3D任务描述:", LaneFusionTaskFactory.get_task_description('3d')) 