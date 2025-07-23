import os
import sys
from pathlib import Path
import argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from lane_autolabeler import AutoLabeler

def arg_parser():
    parser = argparse.ArgumentParser(description="车道线自动标注器")
    parser.add_argument("--config_path", type=str, default="lane_auto_label/config/autolabeler_pipeline.yaml", help="配置文件路径")
    parser.add_argument("--dataset_dir", type=str, default="/mnt/nas317_103/data_extraction/0656/0701/data", help="数据集目录")
    return parser.parse_args()

def main():
    args = arg_parser()
    config_path = args.config_path
    base_dataset_dir = args.dataset_dir

    sub_dirs = sorted([one for one in os.listdir(base_dataset_dir) if os.path.isdir(os.path.join(base_dataset_dir, one))])
    for sub_dir in sub_dirs:
        dataset_dir = os.path.join(base_dataset_dir, sub_dir)
        # 检查数据集目录是否存在
        if not os.path.exists(dataset_dir):
            print(f"错误: 数据集目录不存在: {dataset_dir}")
            print("请修改 dataset_dir 变量为正确的数据集路径")
            return
        
        try:
            # 创建自动标注器
            print("正在初始化自动标注器...")
            autolabeler = AutoLabeler(config_path=config_path)
            
            # 显示任务状态
            status = autolabeler.get_task_status()
            print(f"\n任务配置:")
            print(f"  配置文件: {status['config_path']}")
            print(f"  管道名称: {status['pipeline_name']}")
            print(f"  总任务数: {status['total_tasks']}")
            print(f"  启用任务: {', '.join(status['enabled_tasks'])}")
            
            # 运行自动标注管道
            print(f"\n开始运行自动标注管道...")
            print(f"数据集目录: {dataset_dir}")
            
            result = autolabeler.run(dataset_dir)
            
            # 显示结果
            print(f"\n执行结果:")
            if result['status'] == 'success':
                print(f"  ✅ 成功完成")
                print(f"  执行任务数: {result['tasks_executed']}")
                print(f"  数据集目录: {result['dataset_dir']}")
            else:
                print(f"  ❌ 执行失败")
                print(f"  错误信息: {result['error']}")
                
        except Exception as e:
            print(f"程序执行出错: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main() 