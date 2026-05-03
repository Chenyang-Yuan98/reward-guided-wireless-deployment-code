#!/usr/bin/env python3
"""
检查部署方案是否有重复的脚本

用于验证 datasets/<Nap>/<building>/deployments_index.csv 中是否存在重复的部署方案
"""

import os
import sys
import pandas as pd
from typing import Set, List, Tuple

def _aps_key_from_pixels(pixels_list):
    """生成不区分顺序的N个AP像素点唯一键。pixels_list=[(y1,x1), (y2,x2), ...]"""
    normalized = sorted([(int(p[0]), int(p[1])) for p in pixels_list])
    return "|".join([f"{p[0]},{p[1]}" for p in normalized])


def check_duplicates_in_deployments_index(dataset_dir: str, aps_per_deploy: int) -> Tuple[bool, List[dict]]:
    """
    检查 deployments_index.csv 中是否存在重复的部署方案
    
    Returns:
        (has_duplicates, duplicate_info_list)
    """
    index_csv = os.path.join(dataset_dir, 'deployments_index.csv')
    
    if not os.path.exists(index_csv):
        print(f"文件不存在: {index_csv}")
        return False, []
    
    try:
        df = pd.read_csv(index_csv)
        print(f"读取到 {len(df)} 条部署记录")
        
        # 为每条记录生成键
        key_to_indices = {}  # key -> [deploy_index列表]
        
        for idx, row in df.iterrows():
            pixels_list = []
            for i in range(1, aps_per_deploy + 1):
                if f'ap{i}_pixel_y' in row and f'ap{i}_pixel_x' in row:
                    pixels_list.append((int(row[f'ap{i}_pixel_y']), int(row[f'ap{i}_pixel_x'])))
            
            if len(pixels_list) == aps_per_deploy:
                key = _aps_key_from_pixels(pixels_list)
                deploy_index = int(row['deploy_index'])
                
                if key not in key_to_indices:
                    key_to_indices[key] = []
                key_to_indices[key].append({
                    'deploy_index': deploy_index,
                    'pixels': pixels_list,
                    'coverage_rate': float(row.get('coverage_rate', 0.0))
                })
        
        # 查找重复
        duplicates = []
        for key, indices_list in key_to_indices.items():
            if len(indices_list) > 1:
                duplicates.append({
                    'key': key,
                    'pixels': indices_list[0]['pixels'],
                    'deploy_indices': [d['deploy_index'] for d in indices_list],
                    'coverage_rates': [d['coverage_rate'] for d in indices_list]
                })
        
        has_duplicates = len(duplicates) > 0
        
        if has_duplicates:
            print(f"\n⚠️  发现 {len(duplicates)} 个重复的部署方案！")
            for dup in duplicates:
                print(f"\n重复键: {dup['key']}")
                print(f"  像素坐标: {dup['pixels']}")
                print(f"  部署索引: {dup['deploy_indices']}")
                print(f"  覆盖率: {dup['coverage_rates']}")
        else:
            print(f"\n✓ 未发现重复的部署方案")
        
        return has_duplicates, duplicates
        
    except Exception as e:
        print(f"检查失败: {e}")
        import traceback
        traceback.print_exc()
        return False, []


def main():
    """主函数"""
    if len(sys.argv) < 3:
        print("用法: python check_deployment_duplicates.py <building_name> <aps_per_deploy>")
        print("示例: python check_deployment_duplicates.py B2 3")
        sys.exit(1)
    
    building_name = sys.argv[1]
    aps_per_deploy = int(sys.argv[2])
    
    # 构建数据集目录
    dataset_dir = os.path.join('datasets', f'{aps_per_deploy}ap', building_name)
    
    print(f"检查部署重复: {building_name}, {aps_per_deploy}AP/部署")
    print(f"数据集目录: {dataset_dir}")
    print("=" * 60)
    
    has_duplicates, duplicates = check_duplicates_in_deployments_index(dataset_dir, aps_per_deploy)
    
    if has_duplicates:
        print(f"\n总结: 发现 {len(duplicates)} 个重复的部署方案")
        print("建议: 检查代码的去重逻辑，确保每次部署前都正确检查了历史键")
        sys.exit(1)
    else:
        print(f"\n总结: 未发现重复，去重机制工作正常")
        sys.exit(0)


if __name__ == '__main__':
    main()

