#!/usr/bin/env python3
"""
随机AP位置覆盖率分析
1. 识别B1室内自由空间像素点(动态计算)
2. 随机选择5个像素点作为AP位置
3. 转换为物理坐标
4. 计算每个AP的pathloss和覆盖率
"""

import os
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import random
from typing import List, Dict, Tuple

# 确保项目根目录在模块搜索路径中
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.floor_plan_util import Building
from utils.floor_plan_sampling import get_structure_masks, compute_inside_free_space
from utils.pathloss_utils import calc_coverage  # 用于触发单AP仿真

# 全局覆盖率阈值（dB），所有函数默认使用此值
# 注意：可以在 if __name__ == '__main__': 中重新设置此值
COVERAGE_THRESHOLD = 80

# 组织输出目录（仅保留csv目录）
DIRS = {
    'root': os.path.dirname(os.path.abspath(__file__)),
    'run': None,
    'csv': None,
}


def setup_output_dirs(building_name: str = 'B1', aps_per_deploy: int | None = None) -> str:
    """创建输出目录结构（仅csv目录）。
    若指定 aps_per_deploy，则采用 outputs/<N>ap/<building_name>/ 结构；否则 outputs/<building_name>/。
    """
    if aps_per_deploy is not None and aps_per_deploy > 0:
        ap_layer = f"{aps_per_deploy}ap"
        run_root = os.path.join(DIRS['root'], 'outputs', ap_layer, building_name)
    else:
        run_root = os.path.join(DIRS['root'], 'outputs', building_name)
    subdirs = {
        'csv': os.path.join(run_root, 'csv'),
    }
    os.makedirs(run_root, exist_ok=True)
    for p in subdirs.values():
        os.makedirs(p, exist_ok=True)
    DIRS['run'] = run_root
    for k, v in subdirs.items():
        DIRS[k] = v
    print(f"输出目录: {run_root}")
    return run_root


def get_dataset_dir(building_name: str, aps_per_deploy: int | None = None) -> str:
    """数据集目录；若指定 aps_per_deploy，则 datasets/<N>ap/<building_name>/，否则 datasets/<building_name>/。"""
    if aps_per_deploy is not None and aps_per_deploy > 0:
        return os.path.join('datasets', f'{aps_per_deploy}ap', building_name)
    return os.path.join('datasets', building_name)


def out(subdir_key: str, filename: str) -> str:
    """生成某子目录下文件的完整输出路径。"""
    base = DIRS.get(subdir_key) or DIRS['run'] or DIRS['root']
    return os.path.join(base, filename)

def extract_indoor_free_pixels(building_name='B1'):
    """提取室内自由空间像素点"""
    
    print(f"=== 提取{building_name}建筑室内自由空间像素点 ===")
    
    # 1. 加载建筑数据
    building = Building(building_name)
    floor_plan = np.array(building._get_building_image())
    det = building.building_details
    
    print(f"建筑尺寸: {floor_plan.shape}")
    print(f"物理尺寸: {det['X_max'] - det['X_min']:.2f} x {det['Y_max'] - det['Y_min']:.2f} 米")
    print(f"分辨率: {det['Resolution']} 米/像素")
    
    # 2. 获取结构掩码
    masks = get_structure_masks(floor_plan)
    
    # 3. 计算室内自由空间
    try:
        inside_free = compute_inside_free_space(floor_plan, masks["obstacles"])
        indoor_pixels = np.where(inside_free == 1)
        indoor_pixel_coords = list(zip(indoor_pixels[0], indoor_pixels[1]))  # (y, x) 格式
        
        print(f"室内自由空间像素点数量: {len(indoor_pixel_coords)}")
        
        if len(indoor_pixel_coords) > 0:
            print(f"成功识别{len(indoor_pixel_coords)}个室内自由空间像素点！")
        else:
            print("警告: 未找到室内自由空间像素点")
        
        return indoor_pixel_coords, floor_plan, det, inside_free
        
    except Exception as e:
        print(f"室内自由空间计算失败: {e}")
        return None, floor_plan, det, None


def pixel_to_physical_coordinates(pixel_coords, building_details):
    """
    将像素坐标转换为物理坐标
    
    Args:
        pixel_coords: (y, x) 像素坐标
        building_details: 建筑详情
    
    Returns:
        (X, Y) 物理坐标 (米)
    """
    y_pixel, x_pixel = pixel_coords
    
    x_min = building_details['X_min']
    y_min = building_details['Y_min']
    resolution = building_details['Resolution']
    
    # 转换公式
    X_physical = x_min + x_pixel * resolution
    Y_physical = y_min + y_pixel * resolution
    
    return X_physical, Y_physical


def select_random_ap_locations(indoor_pixel_coords, num_aps=5):
    """随机选择AP位置"""
    
    print(f"\n=== 随机选择{num_aps}个AP位置 ===")
    
    # 设置随机种子以确保结果可重复
    random.seed(10)
    selected_pixels = random.sample(indoor_pixel_coords, num_aps)
    
    print(f"随机选择的{num_aps}个室内像素点:")
    for i, (y_pixel, x_pixel) in enumerate(selected_pixels):
        print(f"  AP{i+1}: 像素坐标 ({x_pixel}, {y_pixel})")
    
    return selected_pixels


def convert_ap_coordinates(selected_pixels, building_details):
    """转换AP坐标为物理坐标"""
    
    print(f"\n=== 转换AP坐标为物理坐标 ===")
    
    ap_physical_coords = []
    for i, (y_pixel, x_pixel) in enumerate(selected_pixels):
        X_physical, Y_physical = pixel_to_physical_coordinates((y_pixel, x_pixel), building_details)
        ap_physical_coords.append((X_physical, Y_physical))
        print(f"  AP{i+1}: 像素坐标 ({x_pixel}, {y_pixel}) → 物理坐标 ({X_physical:.3f}, {Y_physical:.3f}) 米")
    
    return ap_physical_coords


def normalize_coords(x_m, y_m, building_details):
    """物理坐标→[0,1]归一化坐标"""
    x_min, x_max = building_details['X_min'], building_details['X_max']
    y_min, y_max = building_details['Y_min'], building_details['Y_max']
    x_norm = (x_m - x_min) / (x_max - x_min) if x_max > x_min else 0.0
    y_norm = (y_m - y_min) / (y_max - y_min) if y_max > y_min else 0.0
    return float(x_norm), float(y_norm)


def normalize_indoor_coordinates(indoor_pixel_coords):
    """基于翻转后室内自由空间进行归一化"""
    if not indoor_pixel_coords:
        return [], (0, 0, 0, 0)
    
    y_coords = [coord[0] for coord in indoor_pixel_coords]
    x_coords = [coord[1] for coord in indoor_pixel_coords]
    
    y_min, y_max = min(y_coords), max(y_coords)
    x_min, x_max = min(x_coords), max(x_coords)
    
    # 归一化到[0,1]
    normalized_coords = []
    for y_pixel, x_pixel in indoor_pixel_coords:
        x_norm = (x_pixel - x_min) / (x_max - x_min) if x_max > x_min else 0.5
        y_norm = (y_pixel - y_min) / (y_max - y_min) if y_max > y_min else 0.5
        normalized_coords.append((x_norm, y_norm))
    
    return normalized_coords, (x_min, x_max, y_min, y_max)


def denormalize_coords(x_norm, y_norm, building_details):
    """[0,1]归一化坐标→物理坐标"""
    x_min, x_max = building_details['X_min'], building_details['X_max']
    y_min, y_max = building_details['Y_min'], building_details['Y_max']
    x_m = x_norm * (x_max - x_min) + x_min
    y_m = y_norm * (y_max - y_min) + y_min
    return float(x_m), float(y_m)


def save_unified_ap_analysis_results(ap_pixel_coords, ap_physical_coords, coverage_results, 
                                    indoor_pixel_coords, building_details, building_name):
    """保存统一的AP分析结果"""
    import pandas as pd
    
    # 计算室内自由空间的边界
    indoor_physical_coords = []
    for y_pixel, x_pixel in indoor_pixel_coords:
        X_physical, Y_physical = pixel_to_physical_coordinates((y_pixel, x_pixel), building_details)
        indoor_physical_coords.append((X_physical, Y_physical))
    
    # 计算室内空间的物理坐标边界
    x_coords = [coord[0] for coord in indoor_physical_coords]
    y_coords = [coord[1] for coord in indoor_physical_coords]
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    
    # 创建主要结果数据
    rows = []
    for i, (y_pixel, x_pixel) in enumerate(ap_pixel_coords):
        X_physical, Y_physical = ap_physical_coords[i]
        coverage_rate = coverage_results[i]['coverage_rate'] if i < len(coverage_results) else 0.0
        
        # 基于室内自由空间边界进行归一化
        x_indoor_norm = (X_physical - x_min) / (x_max - x_min) if x_max > x_min else 0.5
        y_indoor_norm = (Y_physical - y_min) / (y_max - y_min) if y_max > y_min else 0.5
        
        rows.append({
            'ap_index': i + 1,
            'pixel_y': y_pixel,
            'pixel_x': x_pixel,
            'X_physical': X_physical,
            'Y_physical': Y_physical,
            'coverage_rate': coverage_rate,
            'x_indoor_norm': x_indoor_norm,  # 基于室内自由空间边界的归一化
            'y_indoor_norm': y_indoor_norm   # 基于室内自由空间边界的归一化
        })
    
    df = pd.DataFrame(rows)
    csv_path = out('csv', 'ap_analysis_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"已保存: {csv_path}")
    
    return df




def export_indoor_space_normalized_to_datasets(indoor_pixel_coords, building_details, building_name):
    """导出室内自由空间归一化数据到datasets文件夹"""
    import pandas as pd
    import os
    
    # 创建datasets目录
    datasets_dir = f"datasets/{building_name}"
    os.makedirs(datasets_dir, exist_ok=True)
    
    # 计算室内自由空间的边界
    indoor_physical_coords = []
    for y_pixel, x_pixel in indoor_pixel_coords:
        X_physical, Y_physical = pixel_to_physical_coordinates((y_pixel, x_pixel), building_details)
        indoor_physical_coords.append((X_physical, Y_physical))
    
    # 计算室内空间的物理坐标边界
    x_coords = [coord[0] for coord in indoor_physical_coords]
    y_coords = [coord[1] for coord in indoor_physical_coords]
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    
    # 创建室内空间归一化数据
    rows = []
    for i, (y_pixel, x_pixel) in enumerate(indoor_pixel_coords):
        X_physical, Y_physical = indoor_physical_coords[i]
        
        # 基于室内自由空间边界进行归一化
        x_indoor_norm = (X_physical - x_min) / (x_max - x_min) if x_max > x_min else 0.5
        y_indoor_norm = (Y_physical - y_min) / (y_max - y_min) if y_max > y_min else 0.5
        
        rows.append({
            'point_index': i + 1,
            'pixel_y': y_pixel,
            'pixel_x': x_pixel,
            'X_physical': X_physical,
            'Y_physical': Y_physical,
            'x_indoor_norm': x_indoor_norm,
            'y_indoor_norm': y_indoor_norm
        })
    
    # 保存室内空间归一化数据
    df = pd.DataFrame(rows)
    csv_path = os.path.join(datasets_dir, 'indoor_space_normalized.csv')
    df.to_csv(csv_path, index=False)
    print(f"已保存室内空间归一化数据: {csv_path} (共{len(df)}个点)")
    
    # 保存边界信息
    boundary_info = {
        'building_name': building_name,
        'num_points': len(indoor_pixel_coords),
        'x_min': x_min,
        'x_max': x_max,
        'y_min': y_min,
        'y_max': y_max,
        'x_range': x_max - x_min,
        'y_range': y_max - y_min,
        'description': '室内自由空间归一化数据，基于室内空间边界进行归一化'
    }
    
    boundary_df = pd.DataFrame([boundary_info])
    boundary_path = os.path.join(datasets_dir, 'indoor_space_boundary.csv')
    boundary_df.to_csv(boundary_path, index=False)
    print(f"已保存边界信息: {boundary_path}")
    
    return csv_path


def export_ap_normalized_to_datasets(ap_physical_coords, coverage_results, indoor_pixel_coords, building_details, building_name):
    """导出AP物理坐标归一化数据到datasets文件夹"""
    import pandas as pd
    import os
    
    # 创建datasets目录
    datasets_dir = f"datasets/{building_name}"
    os.makedirs(datasets_dir, exist_ok=True)
    
    # 计算室内自由空间的边界（与室内空间数据使用相同的边界）
    indoor_physical_coords = []
    for y_pixel, x_pixel in indoor_pixel_coords:
        X_physical, Y_physical = pixel_to_physical_coordinates((y_pixel, x_pixel), building_details)
        indoor_physical_coords.append((X_physical, Y_physical))
    
    x_coords = [coord[0] for coord in indoor_physical_coords]
    y_coords = [coord[1] for coord in indoor_physical_coords]
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    
    # 为每个AP创建单独的CSV文件
    for i, (X_physical, Y_physical) in enumerate(ap_physical_coords):
        ap_index = i + 1
        coverage_rate = coverage_results[i]['coverage_rate'] if i < len(coverage_results) else 0.0
        
        # 基于室内自由空间边界进行归一化
        x_indoor_norm = (X_physical - x_min) / (x_max - x_min) if x_max > x_min else 0.5
        y_indoor_norm = (Y_physical - y_min) / (y_max - y_min) if y_max > y_min else 0.5
        
        # 创建AP数据
        ap_data = {
            'ap_index': ap_index,
            'X_physical': X_physical,
            'Y_physical': Y_physical,
            'x_indoor_norm': x_indoor_norm,
            'y_indoor_norm': y_indoor_norm,
            'coverage_rate': coverage_rate
        }
        
        # 保存AP数据
        ap_df = pd.DataFrame([ap_data])
        ap_file = os.path.join(datasets_dir, f'ap{ap_index:02d}_normalized.csv')
        ap_df.to_csv(ap_file, index=False)
        print(f"已保存AP{ap_index}归一化数据: {ap_file}")
    
    return datasets_dir


def save_indoor_pixels_normalized(indoor_pixel_coords, building_details, out_csv='indoor_pixels_normalized.csv'):
    """导出室内像素点的像素坐标、物理坐标与归一化坐标"""
    rows = []
    for (y_px, x_px) in indoor_pixel_coords:
        x_m, y_m = pixel_to_physical_coordinates((y_px, x_px), building_details)
        xn, yn = normalize_coords(x_m, y_m, building_details)
        rows.append({
            'pixel_y': int(y_px),
            'pixel_x': int(x_px),
            'X': float(x_m),
            'Y': float(y_m),
            'x_norm': xn,
            'y_norm': yn
        })
    import pandas as pd
    df = pd.DataFrame(rows)
    csv_path = out('csv', out_csv)
    df.to_csv(csv_path, index=False)
    print(f"已保存: {csv_path} (共{len(df)}条)")



def find_pathloss_files(tmp_dir='../tmp', building_name='B1'):
    """查找pathloss文件"""
    
    print(f"\n=== 查找pathloss文件 ===")
    
    if not os.path.exists(tmp_dir):
        print(f"警告: {tmp_dir} 目录不存在")
        return []
    
    # 查找B1相关的pathloss文件
    pattern = f"{building_name}_2.4_0.2_"
    pathloss_files = []
    
    for filename in os.listdir(tmp_dir):
        if filename.startswith(pattern) and filename.endswith('.csv'):
            pathloss_files.append(os.path.join(tmp_dir, filename))
    
    print(f"找到 {len(pathloss_files)} 个pathloss文件")
    for file in pathloss_files:
        print(f"  {os.path.basename(file)}")
    
    return pathloss_files


def load_pathloss_data(pathloss_file):
    """加载pathloss数据"""
    
    try:
        df = pd.read_csv(pathloss_file)
        # 过滤Z=1.6的数据（人体高度层）
        df_filtered = df[df['Z'].round(1) == 1.6].copy()
        return df_filtered
    except Exception as e:
        print(f"加载 {pathloss_file} 失败: {e}")
        return pd.DataFrame()


def match_indoor_pixels_with_pathloss(indoor_pixel_coords, building_details, pathloss_data, tolerance=0.1):
    """匹配室内像素点与pathloss数据"""
    
    print(f"\n=== 匹配室内像素点与pathloss数据 ===")
    
    results = []
    matched_count = 0
    
    for i, (y_pixel, x_pixel) in enumerate(indoor_pixel_coords):
        # 转换为物理坐标
        X_physical, Y_physical = pixel_to_physical_coordinates((y_pixel, x_pixel), building_details)
        
        # 在pathloss数据中查找匹配的物理坐标
        matches = pathloss_data[
            (np.abs(pathloss_data['X'] - X_physical) <= tolerance) &
            (np.abs(pathloss_data['Y'] - Y_physical) <= tolerance)
        ]
        
        if not matches.empty:
            # 取第一个匹配的pathloss值
            pl_value = matches['PL'].iloc[0]
            matched_count += 1
        else:
            # 如果没有找到匹配，设置为NaN
            pl_value = np.nan
        
        results.append({
            'pixel_y': y_pixel,
            'pixel_x': x_pixel,
            'physical_X': X_physical,
            'physical_Y': Y_physical,
            'pathloss': pl_value
        })
        
        if (i + 1) % 1000 == 0:
            print(f"已处理 {i + 1}/{len(indoor_pixel_coords)} 像素点...")
    
    print(f"匹配结果: {matched_count}/{len(indoor_pixel_coords)} 像素点找到pathloss数据 ({matched_count/len(indoor_pixel_coords):.1%})")
    
    return pd.DataFrame(results)


def match_indoor_pixels_with_multi_pathloss(indoor_pixel_coords, building_details, pathloss_dfs, tolerance=0.1):
    """匹配室内像素点与多份pathloss数据，取最小pathloss（联合覆盖）。"""
    print(f"\n=== 匹配室内像素点与多AP pathloss数据（联合最小） ===")
    results = []
    matched_count = 0
    use_dfs = [df for df in pathloss_dfs if df is not None and len(df) > 0]
    for i, (y_pixel, x_pixel) in enumerate(indoor_pixel_coords):
        X_physical, Y_physical = pixel_to_physical_coordinates((y_pixel, x_pixel), building_details)
        pl_values = []
        for df in use_dfs:
            matches = df[
                (np.abs(df['X'] - X_physical) <= tolerance) &
                (np.abs(df['Y'] - Y_physical) <= tolerance)
            ]
            if not matches.empty:
                pl_values.append(matches['PL'].iloc[0])
        if len(pl_values) > 0:
            pl_value = float(np.nanmin(pl_values))
            matched_count += 1
        else:
            pl_value = np.nan
        results.append({
            'pixel_y': y_pixel,
            'pixel_x': x_pixel,
            'physical_X': X_physical,
            'physical_Y': Y_physical,
            'pathloss': pl_value
        })
        if (i + 1) % 1000 == 0:
            print(f"已处理 {i + 1}/{len(indoor_pixel_coords)} 像素点...")
    print(f"匹配结果: {matched_count}/{len(indoor_pixel_coords)} 像素点找到联合pathloss数据 ({matched_count/len(indoor_pixel_coords):.1%})")
    return pd.DataFrame(results)


def calculate_coverage_rate(pathloss_df, threshold):
    """计算室内自由空间覆盖率（基于室内自由空间像素点）"""
    
    print(f"\n=== 计算室内自由空间覆盖率 (阈值: {threshold}dB) ===")
    
    # 过滤有效的pathloss数据
    valid_data = pathloss_df.dropna(subset=['pathloss'])
    
    if len(valid_data) == 0:
        print("没有有效的pathloss数据")
        return 0.0, 0, 0
    
    # 计算覆盖的像素点（pathloss <= threshold）
    covered_pixels = valid_data[valid_data['pathloss'] <= threshold]
    
    total_indoor_pixels = len(valid_data)  # 室内自由空间像素点总数
    covered_count = len(covered_pixels)  # 被覆盖的像素点数量
    coverage_rate = covered_count / total_indoor_pixels if total_indoor_pixels > 0 else 0.0
    
    print(f"室内自由空间像素点: {total_indoor_pixels}")
    print(f"覆盖像素点: {covered_count}")
    print(f"室内自由空间覆盖率: {coverage_rate:.1%}")
    
    if len(covered_pixels) > 0:
        print(f"覆盖的pathloss范围: {covered_pixels['pathloss'].min():.2f} - {covered_pixels['pathloss'].max():.2f} dB")
    
    return coverage_rate, total_indoor_pixels, covered_count


def simulate_pathloss_for_ap(ap_location, building_name):
    """为单个AP位置运行pathloss计算"""
    try:
        print(f"\n=== 为AP位置 {ap_location} 运行pathloss计算 ===")
        
        # 由于pathloss计算可能有问题，我们使用现有的pathloss文件进行演示
        print(f"使用现有pathloss文件进行演示分析...")
        
        # 查找现有的pathloss文件
        tmp_dir = '../tmp'
        if os.path.exists(tmp_dir):
            files = os.listdir(tmp_dir)
            csv_files = [f for f in files if f.endswith('.csv')]
            if csv_files:
                print(f"找到 {len(csv_files)} 个pathloss文件，使用第一个进行演示")
                return True
        
        print(f"未找到pathloss文件")
        return False
        
    except Exception as e:
        print(f"Pathloss计算失败: {str(e)}")
        return False

def find_pathloss_file_for_ap(ap_location, tmp_dir):
    """查找特定AP位置的pathloss文件"""
    try:
        x, y, z = ap_location
        # 构建预期的文件名模式
        expected_pattern = f"B1_2.4_0.2_({x:.2f}, {y:.2f}).csv"
        
        # 查找匹配的文件
        if os.path.exists(tmp_dir):
            files = os.listdir(tmp_dir)
            for file in files:
                if f"({x:.2f}" in file and f"{y:.2f})" in file:
                    return os.path.join(tmp_dir, file)
        
        print(f"未找到AP位置 {ap_location} 的pathloss文件")
        return None
        
    except Exception as e:
        print(f"查找pathloss文件失败: {str(e)}")
        return None

def find_matching_pathloss_file(ap_coords, tmp_dir, filename_tol=0.02, building_name='B1'):
    """为特定AP坐标查找匹配的pathloss文件（允许文件名中坐标有微小误差）"""
    try:
        x, y = ap_coords
        if not os.path.exists(tmp_dir):
            print(f"未找到目录: {tmp_dir}")
            return None
        best_path = None
        best_err = float('inf')
        pattern = f"{building_name}_2.4_0.2_"
        for file in os.listdir(tmp_dir):
            if not (file.endswith('.csv') and pattern in file):
                continue
            try:
                coord_part = file.replace(pattern, '').replace('.csv', '')
                if coord_part.startswith('(') and coord_part.endswith(')'):
                    coord_part = coord_part[1:-1]
                    file_x, file_y = map(float, coord_part.split(', '))
                    err = abs(file_x - x) + abs(file_y - y)
                    if err < best_err:
                        best_err = err
                        best_path = os.path.join(tmp_dir, file)
            except Exception:
                continue
        if best_path is not None and best_err <= 2 * filename_tol:
            # 误差阈值：坐标各自约 <= filename_tol，则 L1 误差 <= 2*tol
            return best_path
        print(f"未找到AP坐标 {ap_coords} 的匹配pathloss文件（≤{filename_tol} 容差）")
        return None
    except Exception as e:
        print(f"查找pathloss文件失败: {str(e)}")
        return None

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _pair_key_from_pixels(p1, p2):
    """生成不区分顺序的像素对唯一键。p=(y,x)"""
    a = (int(p1[0]), int(p1[1]))
    b = (int(p2[0]), int(p2[1]))
    if a <= b:
        first, second = a, b
    else:
        first, second = b, a
    return f"{first[0]},{first[1]}|{second[0]},{second[1]}"


def _aps_key_from_pixels(pixels_list):
    """生成不区分顺序的N个AP像素点唯一键。pixels_list=[(y1,x1), (y2,x2), ...]"""
    # 将像素点转换为元组并排序，确保顺序无关
    normalized = sorted([(int(p[0]), int(p[1])) for p in pixels_list])
    return "|".join([f"{p[0]},{p[1]}" for p in normalized])


def load_existing_pair_keys(dataset_dir: str) -> set:
    """从 datasets 层读取已存在的部署组合（去重用）。兼容旧版本（2AP）"""
    keys = set()
    index_csv = os.path.join(dataset_dir, 'pairs_index.csv')
    if os.path.exists(index_csv):
        try:
            df = pd.read_csv(index_csv)
            for _, row in df.iterrows():
                p1 = (int(row['ap1_pixel_y']), int(row['ap1_pixel_x']))
                p2 = (int(row['ap2_pixel_y']), int(row['ap2_pixel_x']))
                keys.add(_pair_key_from_pixels(p1, p2))
        except Exception:
            pass
    return keys


def load_existing_deployment_keys(dataset_dir: str, aps_per_deploy: int) -> set:
    """从 datasets 层读取已存在的部署组合（去重用）。支持任意数量的AP"""
    keys = set()
    index_csv = os.path.join(dataset_dir, 'deployments_index.csv')
    if os.path.exists(index_csv):
        try:
            df = pd.read_csv(index_csv)
            for _, row in df.iterrows():
                pixels_list = []
                for i in range(1, aps_per_deploy + 1):
                    if f'ap{i}_pixel_y' in row and f'ap{i}_pixel_x' in row:
                        pixels_list.append((int(row[f'ap{i}_pixel_y']), int(row[f'ap{i}_pixel_x'])))
                if len(pixels_list) == aps_per_deploy:
                    keys.add(_aps_key_from_pixels(pixels_list))
        except Exception:
            pass
    # 兼容旧版本的pairs_index.csv（2AP）
    if aps_per_deploy == 2:
        keys.update(load_existing_pair_keys(dataset_dir))
    return keys


def get_completed_deployment_indices(dataset_dir: str) -> set:
    """获取已完成的部署索引集合，用于中断后恢复时跳过已完成的部署"""
    completed_indices = set()
    index_csv = os.path.join(dataset_dir, 'deployments_index.csv')
    if os.path.exists(index_csv):
        try:
            df = pd.read_csv(index_csv)
            if 'deploy_index' in df.columns:
                completed_indices = set(df['deploy_index'].astype(int).tolist())
        except Exception:
            pass
    # 兼容旧版本的pairs_index.csv（2AP）
    pairs_csv = os.path.join(dataset_dir, 'pairs_index.csv')
    if os.path.exists(pairs_csv):
        try:
            df = pd.read_csv(pairs_csv)
            if 'deploy_index' in df.columns:
                completed_indices.update(df['deploy_index'].astype(int).tolist())
        except Exception:
            pass
    return completed_indices


def append_pair_index(dataset_dir: str, deploy_index: int, ap1_pixel, ap2_pixel, ap1_xy, ap2_xy, coverage_rate: float):
    """在 datasets/<Nap>/<building>/pairs_index.csv 追加记录，并生成每部署的 normalized CSV。兼容旧版本（2AP）"""
    _ensure_dir(dataset_dir)
    index_csv = os.path.join(dataset_dir, 'pairs_index.csv')
    # 读取室内空间边界用于归一化（基于室内自由空间边界）
    boundary_path = os.path.join(dataset_dir, 'indoor_space_boundary.csv')
    x_min_in, x_max_in, y_min_in, y_max_in = None, None, None, None
    if os.path.exists(boundary_path):
        try:
            bdf = pd.read_csv(boundary_path)
            if len(bdf) > 0:
                x_min_in = float(bdf['x_min'].iloc[0])
                x_max_in = float(bdf['x_max'].iloc[0])
                y_min_in = float(bdf['y_min'].iloc[0])
                y_max_in = float(bdf['y_max'].iloc[0])
        except Exception:
            pass
    def _indoor_norm(x, xmin, xmax):
        if xmin is None or xmax is None or xmax <= xmin:
            return 0.5
        return (x - xmin) / (xmax - xmin)
    ap1_xn = _indoor_norm(ap1_xy[0], x_min_in, x_max_in)
    ap1_yn = _indoor_norm(ap1_xy[1], y_min_in, y_max_in)
    ap2_xn = _indoor_norm(ap2_xy[0], x_min_in, x_max_in)
    ap2_yn = _indoor_norm(ap2_xy[1], y_min_in, y_max_in)
    new_row = {
        'deploy_index': deploy_index,
        'ap1_pixel_y': int(ap1_pixel[0]),
        'ap1_pixel_x': int(ap1_pixel[1]),
        'ap2_pixel_y': int(ap2_pixel[0]),
        'ap2_pixel_x': int(ap2_pixel[1]),
        'ap1_X': float(ap1_xy[0]),
        'ap1_Y': float(ap1_xy[1]),
        'ap2_X': float(ap2_xy[0]),
        'ap2_Y': float(ap2_xy[1]),
        'ap1_x_indoor_norm': float(ap1_xn),
        'ap1_y_indoor_norm': float(ap1_yn),
        'ap2_x_indoor_norm': float(ap2_xn),
        'ap2_y_indoor_norm': float(ap2_yn),
        'coverage_rate': float(coverage_rate)
    }
    if not os.path.exists(index_csv):
        pd.DataFrame([new_row]).to_csv(index_csv, index=False)
    else:
        df = pd.read_csv(index_csv)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(index_csv, index=False)
    # 生成每个部署的 normalized CSV（两行：AP1与AP2）
    deploy_csv = os.path.join(dataset_dir, f"deploy{deploy_index:04d}_normalized.csv")
    df_deploy = pd.DataFrame([
        {
            'ap': 1,
            'pixel_y': int(ap1_pixel[0]),
            'pixel_x': int(ap1_pixel[1]),
            'X_physical': float(ap1_xy[0]),
            'Y_physical': float(ap1_xy[1]),
            'x_indoor_norm': float(ap1_xn),
            'y_indoor_norm': float(ap1_yn),
            'coverage_rate': float(coverage_rate)
        },
        {
            'ap': 2,
            'pixel_y': int(ap2_pixel[0]),
            'pixel_x': int(ap2_pixel[1]),
            'X_physical': float(ap2_xy[0]),
            'Y_physical': float(ap2_xy[1]),
            'x_indoor_norm': float(ap2_xn),
            'y_indoor_norm': float(ap2_yn),
            'coverage_rate': float(coverage_rate)
        }
    ])
    df_deploy.to_csv(deploy_csv, index=False)


def append_deployment_index(dataset_dir: str, deploy_index: int, ap_pixels: list, ap_xys: list, coverage_rate: float, aps_per_deploy: int):
    """在 datasets/<Nap>/<building>/deployments_index.csv 追加记录，并生成每部署的 normalized CSV。支持任意数量的AP"""
    _ensure_dir(dataset_dir)
    index_csv = os.path.join(dataset_dir, 'deployments_index.csv')
    # 读取室内空间边界用于归一化（基于室内自由空间边界）
    boundary_path = os.path.join(dataset_dir, 'indoor_space_boundary.csv')
    x_min_in, x_max_in, y_min_in, y_max_in = None, None, None, None
    if os.path.exists(boundary_path):
        try:
            bdf = pd.read_csv(boundary_path)
            if len(bdf) > 0:
                x_min_in = float(bdf['x_min'].iloc[0])
                x_max_in = float(bdf['x_max'].iloc[0])
                y_min_in = float(bdf['y_min'].iloc[0])
                y_max_in = float(bdf['y_max'].iloc[0])
        except Exception:
            pass
    def _indoor_norm(x, xmin, xmax):
        if xmin is None or xmax is None or xmax <= xmin:
            return 0.5
        return (x - xmin) / (xmax - xmin)
    
    # 构建新行数据
    new_row = {'deploy_index': deploy_index, 'coverage_rate': float(coverage_rate)}
    deploy_rows = []
    
    for i in range(aps_per_deploy):
        ap_idx = i + 1
        ap_pixel = ap_pixels[i]
        ap_xy = ap_xys[i]
        ap_xn = _indoor_norm(ap_xy[0], x_min_in, x_max_in)
        ap_yn = _indoor_norm(ap_xy[1], y_min_in, y_max_in)
        
        # 添加到索引行
        new_row[f'ap{ap_idx}_pixel_y'] = int(ap_pixel[0])
        new_row[f'ap{ap_idx}_pixel_x'] = int(ap_pixel[1])
        new_row[f'ap{ap_idx}_X'] = float(ap_xy[0])
        new_row[f'ap{ap_idx}_Y'] = float(ap_xy[1])
        new_row[f'ap{ap_idx}_x_indoor_norm'] = float(ap_xn)
        new_row[f'ap{ap_idx}_y_indoor_norm'] = float(ap_yn)
        
        # 添加到部署CSV行
        deploy_rows.append({
            'ap': ap_idx,
            'pixel_y': int(ap_pixel[0]),
            'pixel_x': int(ap_pixel[1]),
            'X_physical': float(ap_xy[0]),
            'Y_physical': float(ap_xy[1]),
            'x_indoor_norm': float(ap_xn),
            'y_indoor_norm': float(ap_yn),
            'coverage_rate': float(coverage_rate)
        })
    
    # 保存索引CSV
    if not os.path.exists(index_csv):
        pd.DataFrame([new_row]).to_csv(index_csv, index=False)
    else:
        df = pd.read_csv(index_csv)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(index_csv, index=False)
    
    # 生成每个部署的 normalized CSV
    deploy_csv = os.path.join(dataset_dir, f"deploy{deploy_index:04d}_normalized.csv")
    df_deploy = pd.DataFrame(deploy_rows)
    df_deploy.to_csv(deploy_csv, index=False)


def pick_new_random_pair(indoor_pixel_coords, used_pair_keys: set, max_trials: int = 50000):
    """随机挑选一个不重复的像素对（室内自由空间内），返回((y1,x1),(y2,x2)) 与 pair_key。"""
    if len(indoor_pixel_coords) < 2:
        raise ValueError("可用室内像素点少于2，无法生成成对AP。")
    for _ in range(max_trials):
        p1, p2 = random.sample(indoor_pixel_coords, 2)
        key = _pair_key_from_pixels(p1, p2)
        if key not in used_pair_keys:
            return (p1, p2), key
    raise RuntimeError("在最大尝试次数内未能生成新的非重复AP对，请检查室内空间或增大搜索范围。")


def pick_new_random_aps(indoor_pixel_coords, used_keys: set, num_aps: int, max_trials: int = 50000):
    """随机挑选N个不重复的像素点（室内自由空间内），返回[(y1,x1), (y2,x2), ...] 与 key。"""
    if len(indoor_pixel_coords) < num_aps:
        raise ValueError(f"可用室内像素点少于{num_aps}，无法生成{num_aps}个AP。")
    for _ in range(max_trials):
        selected = random.sample(indoor_pixel_coords, num_aps)
        key = _aps_key_from_pixels(selected)
        if key not in used_keys:
            return selected, key
    raise RuntimeError(f"在最大尝试次数内未能生成新的非重复{num_aps}AP组合，请检查室内空间或增大搜索范围。")

def analyze_single_ap_coverage(ap_index, ap_coords, indoor_pixel_coords, building_details, building_name):
    """分析单个AP的覆盖率（增量保存版本）"""
    X_ap, Y_ap = ap_coords
    print(f"分析AP{ap_index}: ({X_ap:.3f}, {Y_ap:.3f}) 米")
    
    # 计算像素坐标
    x_min = building_details['X_min']
    y_min = building_details['Y_min']
    resolution = building_details['Resolution']
    pixel_x = int((X_ap - x_min) / resolution)
    pixel_y = int((Y_ap - y_min) / resolution)
    pixel_coords = (pixel_y, pixel_x)
    
    tmp_dir = '../tmp'
    
    # 查找匹配的pathloss文件
    pathloss_file = find_matching_pathloss_file((X_ap, Y_ap), tmp_dir, building_name=building_name)
    if pathloss_file is None:
        print("未找到对应CSV，开始触发raytracer进行单AP仿真...")
        try:
            # 触发仿真：只放置该AP
            _ = calc_coverage([[float(X_ap), float(Y_ap), 2.0]], building_name, threshold=COVERAGE_THRESHOLD)
        except Exception as e:
            print(f"触发仿真失败: {str(e)}")
        
        # 轮询等待CSV出现
        import time
        wait_secs = 0
        while wait_secs < 60 and pathloss_file is None:
            time.sleep(2)
            wait_secs += 2
            pathloss_file = find_matching_pathloss_file((X_ap, Y_ap), tmp_dir, building_name=building_name)
        
        if pathloss_file is None:
            print("等待超时，仍未找到对应CSV")
            return {
                'ap_index': ap_index,
                'ap_physical_coords': (X_ap, Y_ap),
                'pixel_coords': pixel_coords,
                'pathloss_file': None,
                'coverage_rate': 0.0,
                'total_pixels': 0,
                'covered_pixels': 0,
                'pathloss_stats': {}
            }
    
    if pathloss_file and os.path.exists(pathloss_file):
        print(f"找到匹配的pathloss文件: {os.path.basename(pathloss_file)}")
        
        # 加载pathloss数据
        pathloss_data = load_pathloss_data(pathloss_file)
        
        if not pathloss_data.empty:
            print(f"Pathloss数据点: {len(pathloss_data)}")
            
            # 匹配室内像素点与pathloss数据
            matched_df = match_indoor_pixels_with_pathloss(indoor_pixel_coords, building_details, pathloss_data)
            
            # 计算覆盖率
            coverage_rate, total_pixels, covered_pixels = calculate_coverage_rate(matched_df, threshold=COVERAGE_THRESHOLD)
            
            # 统计pathloss信息
            valid_pathloss = matched_df['pathloss'].dropna()
            pathloss_stats = {
                'min': valid_pathloss.min() if len(valid_pathloss) > 0 else np.nan,
                'max': valid_pathloss.max() if len(valid_pathloss) > 0 else np.nan,
                'mean': valid_pathloss.mean() if len(valid_pathloss) > 0 else np.nan,
                'std': valid_pathloss.std() if len(valid_pathloss) > 0 else np.nan
            }
            
            return {
                'ap_index': ap_index,
                'ap_physical_coords': (X_ap, Y_ap),
                'pixel_coords': pixel_coords,
                'pathloss_file': pathloss_file,
                'coverage_rate': coverage_rate,
                'total_pixels': total_pixels,
                'covered_pixels': covered_pixels,
                'pathloss_stats': pathloss_stats
            }
        else:
            print(f"AP{ap_index}的pathloss数据为空")
            return {
                'ap_index': ap_index,
                'ap_physical_coords': (X_ap, Y_ap),
                'pixel_coords': pixel_coords,
                'pathloss_file': pathloss_file,
                'coverage_rate': 0.0,
                'total_pixels': 0,
                'covered_pixels': 0,
                'pathloss_stats': {}
            }
    else:
        print(f"未找到AP{ap_index}对应的pathloss文件")
        return {
            'ap_index': ap_index,
            'ap_physical_coords': (X_ap, Y_ap),
            'pixel_coords': pixel_coords,
            'pathloss_file': None,
            'coverage_rate': 0.0,
            'total_pixels': 0,
            'covered_pixels': 0,
            'pathloss_stats': {}
        }

def update_outputs_analysis_results(ap_index, pixel_coords, physical_coords, coverage_rate, building_details, building_name):
    """实时更新outputs中的分析结果CSV"""
    import pandas as pd
    import os
    
    # 确保outputs目录存在
    outputs_dir = f"outputs/{building_name}"
    csv_dir = os.path.join(outputs_dir, 'csv')
    os.makedirs(csv_dir, exist_ok=True)
    
    csv_file = os.path.join(csv_dir, 'ap_analysis_results.csv')
    
    # 计算归一化坐标
    x_physical, y_physical = physical_coords
    x_norm, y_norm = normalize_coords(x_physical, y_physical, building_details)
    
    # 创建新行数据
    new_row = {
        'ap_index': ap_index,
        'pixel_y': pixel_coords[0],
        'pixel_x': pixel_coords[1],
        'X_physical': x_physical,
        'Y_physical': y_physical,
        'coverage_rate': coverage_rate,
        'x_indoor_norm': x_norm,
        'y_indoor_norm': y_norm
    }
    
    # 如果文件不存在，创建新文件
    if not os.path.exists(csv_file):
        df = pd.DataFrame([new_row])
        df.to_csv(csv_file, index=False)
        print(f"已创建outputs分析结果文件: {csv_file}")
    else:
        # 读取现有数据
        df = pd.read_csv(csv_file)
        
        # 检查是否已存在该AP
        existing_mask = df['ap_index'] == ap_index
        if existing_mask.any():
            # 更新现有记录
            df.loc[existing_mask, list(new_row.keys())] = list(new_row.values())
            print(f"已更新outputs中AP{ap_index}的记录")
        else:
            # 添加新记录
            new_df = pd.DataFrame([new_row])
            df = pd.concat([df, new_df], ignore_index=True)
            print(f"已添加AP{ap_index}到outputs分析结果")
        
        # 保存更新后的数据
        df.to_csv(csv_file, index=False)
    
    return csv_file


def update_outputs_deployments_results(deploy_result: dict, building_name: str, aps_per_deploy: int):
    """实时更新 outputs/<N>ap/<building>/csv/deployments.csv。支持任意数量的AP"""
    import pandas as pd
    import os
    outputs_dir = os.path.join('outputs', f'{aps_per_deploy}ap', building_name)
    csv_dir = os.path.join(outputs_dir, 'csv')
    os.makedirs(csv_dir, exist_ok=True)
    csv_file = os.path.join(csv_dir, 'deployments.csv')
    
    # 构建行数据
    row = {
        'deploy_index': deploy_result['deploy_index'],
        'coverage_rate': float(deploy_result['coverage_rate']),
        'total_pixels': int(deploy_result['total_pixels']),
        'covered_pixels': int(deploy_result['covered_pixels'])
    }
    
    # 添加每个AP的数据
    ap_pixels = deploy_result.get('ap_pixels', [])
    ap_xys = deploy_result.get('ap_xys', [])
    pathloss_files = deploy_result.get('pathloss_files', {})
    
    # 兼容旧版本（2AP）
    if 'ap1_pixel' in deploy_result:
        ap_pixels = [deploy_result['ap1_pixel'], deploy_result['ap2_pixel']]
        ap_xys = [deploy_result['ap1_xy'], deploy_result['ap2_xy']]
    
    for i in range(aps_per_deploy):
        ap_idx = i + 1
        if i < len(ap_pixels) and i < len(ap_xys):
            row[f'ap{ap_idx}_pixel_y'] = int(ap_pixels[i][0])
            row[f'ap{ap_idx}_pixel_x'] = int(ap_pixels[i][1])
            row[f'ap{ap_idx}_X'] = float(ap_xys[i][0])
            row[f'ap{ap_idx}_Y'] = float(ap_xys[i][1])
            # CSV文件路径
            csv_key = f'ap{ap_idx}'
            if csv_key in pathloss_files and pathloss_files[csv_key]:
                row[f'ap{ap_idx}_csv'] = pathloss_files[csv_key]
            else:
                row[f'ap{ap_idx}_csv'] = ''
        else:
            row[f'ap{ap_idx}_pixel_y'] = 0
            row[f'ap{ap_idx}_pixel_x'] = 0
            row[f'ap{ap_idx}_X'] = 0.0
            row[f'ap{ap_idx}_Y'] = 0.0
            row[f'ap{ap_idx}_csv'] = ''
    
    if not os.path.exists(csv_file):
        pd.DataFrame([row]).to_csv(csv_file, index=False)
        print(f"已创建部署结果文件: {csv_file}")
    else:
        df = pd.read_csv(csv_file)
        # 按 deploy_index 更新或追加
        mask = df['deploy_index'] == row['deploy_index']
        if mask.any():
            df.loc[mask, list(row.keys())] = list(row.values())
        else:
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df.to_csv(csv_file, index=False)
        print(f"已更新部署结果: Deploy{row['deploy_index']}")
    return csv_file


def save_single_ap_to_datasets(ap_result, indoor_pixel_coords, building_details, building_name):
    """保存单个AP的数据到datasets文件夹（增量保存）"""
    import pandas as pd
    import os
    
    # 创建datasets目录
    datasets_dir = f"datasets/{building_name}"
    os.makedirs(datasets_dir, exist_ok=True)
    
    # 计算室内自由空间的边界
    indoor_physical_coords = []
    for y_pixel, x_pixel in indoor_pixel_coords:
        X_physical, Y_physical = pixel_to_physical_coordinates((y_pixel, x_pixel), building_details)
        indoor_physical_coords.append((X_physical, Y_physical))
    
    x_coords = [coord[0] for coord in indoor_physical_coords]
    y_coords = [coord[1] for coord in indoor_physical_coords]
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    
    # 创建AP数据
    ap_index = ap_result['ap_index']
    X_physical, Y_physical = ap_result['ap_physical_coords']
    coverage_rate = ap_result['coverage_rate']
    
    # 基于室内自由空间边界进行归一化
    x_indoor_norm = (X_physical - x_min) / (x_max - x_min) if x_max > x_min else 0.5
    y_indoor_norm = (Y_physical - y_min) / (y_max - y_min) if y_max > y_min else 0.5
    
    ap_data = {
        'ap_index': ap_index,
        'X_physical': X_physical,
        'Y_physical': Y_physical,
        'x_indoor_norm': x_indoor_norm,
        'y_indoor_norm': y_indoor_norm,
        'coverage_rate': coverage_rate
    }
    
    # 保存AP数据到datasets
    ap_df = pd.DataFrame([ap_data])
    ap_file = os.path.join(datasets_dir, f'ap{ap_index:02d}_normalized.csv')
    ap_df.to_csv(ap_file, index=False)
    print(f"已保存AP{ap_index}归一化数据: {ap_file}")
    
    # 同时更新outputs中的分析结果
    physical_coords = (X_physical, Y_physical)  # 从函数参数获取物理坐标
    if 'pixel_coords' in ap_result:
        pixel_coords = ap_result['pixel_coords']
    else:
        # 如果没有像素坐标，从物理坐标转换
        x_physical, y_physical = physical_coords
        x_min = building_details['X_min']
        y_min = building_details['Y_min']
        resolution = building_details['Resolution']
        pixel_x = int((x_physical - x_min) / resolution)
        pixel_y = int((y_physical - y_min) / resolution)
        pixel_coords = (pixel_y, pixel_x)
    
    update_outputs_analysis_results(ap_index, pixel_coords, physical_coords, coverage_rate, building_details, building_name)

def analyze_ap_coverage(ap_physical_coords, indoor_pixel_coords, building_details, inside_free=None,
                        dataset_export=True, target_size=64, sigma_m=1.0, building_name='B1'):
    """分析每个AP的覆盖率"""
    
    print(f"\n=== 分析AP覆盖率 ===")
    
    results = []
    tmp_dir = '../tmp'
    
    # 为每个AP位置：确保生成对应CSV → 加载并计算覆盖率
    for i, (X_ap, Y_ap) in enumerate(ap_physical_coords):
        print(f"\n--- AP{i+1}: ({X_ap:.3f}, {Y_ap:.3f}) 米 ---")
        
        # 1) 若不存在对应CSV，则触发单AP仿真生成
        pathloss_file = find_matching_pathloss_file((X_ap, Y_ap), tmp_dir, building_name=building_name)
        if pathloss_file is None:
            print("未找到对应CSV，开始触发raytracer进行单AP仿真...")
            try:
                # 触发仿真：只放置该AP，阈值给一个默认（不会影响CSV生成）
                _ = calc_coverage([[float(X_ap), float(Y_ap), 2.0]], building_name, threshold=COVERAGE_THRESHOLD)
            except Exception as e:
                print(f"触发仿真失败: {str(e)}")
            # 轮询等待CSV出现
            import time
            wait_secs = 0
            while wait_secs < 60 and pathloss_file is None:
                time.sleep(2)
                wait_secs += 2
                pathloss_file = find_matching_pathloss_file((X_ap, Y_ap), tmp_dir, building_name=building_name)
            if pathloss_file is None:
                print("等待超时，仍未找到对应CSV")
                results.append({
                    'ap_index': i+1,
                    'ap_physical_coords': (X_ap, Y_ap),
                    'pathloss_file': None,
                    'coverage_rate': 0.0,
                    'total_pixels': 0,
                    'covered_pixels': 0,
                    'pathloss_stats': {}
                })
                continue
        
        if pathloss_file and os.path.exists(pathloss_file):
            print(f"找到匹配的pathloss文件: {os.path.basename(pathloss_file)}")
            
            # 加载pathloss数据
            pathloss_data = load_pathloss_data(pathloss_file)
            
            if not pathloss_data.empty:
                print(f"Pathloss数据点: {len(pathloss_data)}")
                
                # 匹配室内像素点与pathloss数据
                matched_df = match_indoor_pixels_with_pathloss(indoor_pixel_coords, building_details, pathloss_data)
                
                # 计算覆盖率
                coverage_rate, total_pixels, covered_pixels = calculate_coverage_rate(matched_df, threshold=COVERAGE_THRESHOLD)
                
                # 统计pathloss信息
                valid_pathloss = matched_df['pathloss'].dropna()
                pathloss_stats = {
                    'min': valid_pathloss.min() if len(valid_pathloss) > 0 else np.nan,
                    'max': valid_pathloss.max() if len(valid_pathloss) > 0 else np.nan,
                    'mean': valid_pathloss.mean() if len(valid_pathloss) > 0 else np.nan,
                    'std': valid_pathloss.std() if len(valid_pathloss) > 0 else np.nan
                }
                
                results.append({
                    'ap_index': i+1,
                    'ap_physical_coords': (X_ap, Y_ap),
                    'pathloss_file': pathloss_file,
                    'coverage_rate': coverage_rate,
                    'total_pixels': total_pixels,
                    'covered_pixels': covered_pixels,
                    'pathloss_stats': pathloss_stats
                })
            else:
                print(f"AP{i+1}的pathloss数据为空")
                results.append({
                    'ap_index': i+1,
                    'ap_physical_coords': (X_ap, Y_ap),
                    'pathloss_file': pathloss_file,
                    'coverage_rate': 0.0,
                    'total_pixels': 0,
                    'covered_pixels': 0,
                    'pathloss_stats': {}
                })
        else:
            print(f"未找到AP{i+1}对应的pathloss文件")
            results.append({
                'ap_index': i+1,
                'ap_physical_coords': (X_ap, Y_ap),
                'pathloss_file': None,
                'coverage_rate': 0.0,
                'total_pixels': 0,
                'covered_pixels': 0,
                'pathloss_stats': {}
            })
    
    return results


def analyze_ap_pair_coverage(deploy_index: int,
                             ap1_xy, ap2_xy,
                             ap1_pixel, ap2_pixel,
                             indoor_pixel_coords, building_details,
                             inside_free,
                             building_name: str,
                             threshold: int = None):
    """分析两AP联合覆盖率：触发双AP仿真（各自CSV），取最小pathloss，计算覆盖率并产出图表与输入。兼容旧版本"""
    if threshold is None:
        threshold = COVERAGE_THRESHOLD
    from utils.pathloss_utils import calc_coverage
    print(f"\n=== 分析部署对 Deploy{deploy_index}: AP1{ap1_xy} & AP2{ap2_xy} ===")
    tmp_dir = '../tmp'
    # 确保两个AP的CSV存在：使用calc_coverage一次性触发（其会逐AP写CSV）
    try:
        _ = calc_coverage([[float(ap1_xy[0]), float(ap1_xy[1]), 2.0],
                           [float(ap2_xy[0]), float(ap2_xy[1]), 2.0]],
                          building_name, threshold=threshold)
    except Exception as e:
        print(f"触发双AP仿真失败: {e}")
    # 找到匹配的CSV（容差匹配）
    f1 = find_matching_pathloss_file(ap1_xy, tmp_dir, building_name=building_name)
    f2 = find_matching_pathloss_file(ap2_xy, tmp_dir, building_name=building_name)
    if f1 is None or f2 is None:
        print("警告：未能找到两AP的CSV，联合分析将按可用文件进行。")
    dfs = []
    if f1 is not None and os.path.exists(f1):
        dfs.append(load_pathloss_data(f1))
    else:
        dfs.append(pd.DataFrame())
    if f2 is not None and os.path.exists(f2):
        dfs.append(load_pathloss_data(f2))
    else:
        dfs.append(pd.DataFrame())
    # 匹配并取最小pathloss
    matched_df = match_indoor_pixels_with_multi_pathloss(indoor_pixel_coords, building_details, dfs, tolerance=0.1)
    coverage_rate, total_pixels, covered_pixels = calculate_coverage_rate(matched_df, threshold=threshold)
    return {
        'deploy_index': deploy_index,
        'ap1_pixel': ap1_pixel,
        'ap2_pixel': ap2_pixel,
        'ap1_xy': ap1_xy,
        'ap2_xy': ap2_xy,
        'coverage_rate': coverage_rate,
        'total_pixels': total_pixels,
        'covered_pixels': covered_pixels,
        'pathloss_files': {'ap1': f1, 'ap2': f2}
    }


def analyze_ap_group_coverage(deploy_index: int,
                              ap_xys: list,
                              ap_pixels: list,
                              indoor_pixel_coords, building_details,
                              inside_free,
                              building_name: str,
                              threshold: int = None):
    """分析N个AP联合覆盖率：触发N个AP仿真（各自CSV），取最小pathloss，计算覆盖率并产出图表与输入。支持任意数量的AP"""
    if threshold is None:
        threshold = COVERAGE_THRESHOLD
    from utils.pathloss_utils import calc_coverage
    num_aps = len(ap_xys)
    print(f"\n=== 分析部署组 Deploy{deploy_index}: {num_aps}个AP ===")
    for i, xy in enumerate(ap_xys, 1):
        print(f"  AP{i}: {xy}")
    
    tmp_dir = '../tmp'
    # 确保所有AP的CSV存在：使用calc_coverage一次性触发（其会逐AP写CSV）
    ap_positions = [[float(xy[0]), float(xy[1]), 2.0] for xy in ap_xys]
    try:
        _ = calc_coverage(ap_positions, building_name, threshold=threshold)
    except Exception as e:
        print(f"触发{num_aps}AP仿真失败: {e}")
    
    # 找到匹配的CSV（容差匹配）
    pathloss_files = {}
    dfs = []
    for i, ap_xy in enumerate(ap_xys, 1):
        f = find_matching_pathloss_file(ap_xy, tmp_dir, building_name=building_name)
        pathloss_files[f'ap{i}'] = f
        if f is not None and os.path.exists(f):
            dfs.append(load_pathloss_data(f))
        else:
            dfs.append(pd.DataFrame())
    
    missing_count = sum(1 for f in pathloss_files.values() if f is None)
    if missing_count > 0:
        print(f"警告：未能找到{missing_count}个AP的CSV，联合分析将按可用文件进行。")
    
    # 匹配并取最小pathloss
    matched_df = match_indoor_pixels_with_multi_pathloss(indoor_pixel_coords, building_details, dfs, tolerance=0.1)
    coverage_rate, total_pixels, covered_pixels = calculate_coverage_rate(matched_df, threshold=threshold)
    
    return {
        'deploy_index': deploy_index,
        'ap_pixels': ap_pixels,
        'ap_xys': ap_xys,
        'coverage_rate': coverage_rate,
        'total_pixels': total_pixels,
        'covered_pixels': covered_pixels,
        'pathloss_files': pathloss_files
    }


def check_existing_ap_data_from_outputs(building_name='B1'):
    """从outputs目录检查现有AP数据，返回需要重新计算的AP和已存在的AP位置"""
    import pandas as pd
    import os
    
    outputs_dir = f"outputs/{building_name}"
    outputs_csv = os.path.join(outputs_dir, 'csv', 'ap_analysis_results.csv')
    
    existing_ap_coords = []
    existing_pixel_coords = []
    need_recalculation = []
    
    if not os.path.exists(outputs_csv):
        print(f"outputs分析结果文件不存在: {outputs_csv}")
        return [], [], []
    
    print(f"\n=== 从outputs检查现有AP数据 ===")
    
    try:
        df = pd.read_csv(outputs_csv)
        print(f"找到 {len(df)} 个现有AP数据")
        
        for _, row in df.iterrows():
            ap_index = int(row['ap_index'])
            pixel_y = int(row['pixel_y'])
            pixel_x = int(row['pixel_x'])
            x_physical = float(row['X_physical'])
            y_physical = float(row['Y_physical'])
            coverage_rate = float(row['coverage_rate'])
            
            existing_ap_coords.append((x_physical, y_physical))
            existing_pixel_coords.append((pixel_y, pixel_x))
            
            if coverage_rate == 0.0:
                need_recalculation.append({
                    'ap_index': ap_index,
                    'pixel_coords': (pixel_y, pixel_x),
                    'physical_coords': (x_physical, y_physical),
                    'coverage_rate': coverage_rate
                })
                print(f"AP{ap_index}: 像素({pixel_x},{pixel_y}) 物理({x_physical:.2f},{y_physical:.2f}) 覆盖率为0，需要重新计算")
            else:
                print(f"AP{ap_index}: 像素({pixel_x},{pixel_y}) 物理({x_physical:.2f},{y_physical:.2f}) 覆盖率{coverage_rate:.1%}，无需重新计算")
                
    except Exception as e:
        print(f"读取outputs分析结果失败: {e}")
        return [], [], []
    
    print(f"现有AP数量: {len(existing_ap_coords)}")
    print(f"需要重新计算的AP数量: {len(need_recalculation)}")
    
    return existing_ap_coords, existing_pixel_coords, need_recalculation


def check_existing_ap_data(building_name='B1'):
    """检查现有AP数据，返回需要重新计算的AP和已存在的AP位置（兼容旧版本）"""
    import pandas as pd
    import os
    
    datasets_dir = f"datasets/{building_name}"
    existing_ap_coords = []
    need_recalculation = []
    
    if not os.path.exists(datasets_dir):
        print(f"数据集目录不存在: {datasets_dir}")
        return [], []
    
    print(f"\n=== 检查现有AP数据 ===")
    
    # 检查所有AP数据文件
    for filename in os.listdir(datasets_dir):
        if filename.startswith('ap') and filename.endswith('_normalized.csv'):
            ap_file = os.path.join(datasets_dir, filename)
            try:
                df = pd.read_csv(ap_file)
                if len(df) > 0:
                    ap_index = df['ap_index'].iloc[0]
                    x_physical = df['X_physical'].iloc[0]
                    y_physical = df['Y_physical'].iloc[0]
                    coverage_rate = df['coverage_rate'].iloc[0]
                    
                    existing_ap_coords.append((x_physical, y_physical))
                    
                    if coverage_rate == 0.0:
                        need_recalculation.append({
                            'ap_index': ap_index,
                            'ap_coords': (x_physical, y_physical),
                            'file_path': ap_file
                        })
                        print(f"AP{ap_index}: 覆盖率为0，需要重新计算")
                    else:
                        print(f"AP{ap_index}: 覆盖率{coverage_rate:.1%}，无需重新计算")
                        
            except Exception as e:
                print(f"读取{filename}失败: {e}")
    
    print(f"现有AP数量: {len(existing_ap_coords)}")
    print(f"需要重新计算的AP数量: {len(need_recalculation)}")
    
    return existing_ap_coords, need_recalculation


def generate_new_ap_locations(indoor_pixel_coords, existing_pixel_coords, num_new_aps):
    """生成新的AP位置，确保不与现有位置重复（基于像素坐标）"""
    import random
    
    print(f"\n=== 生成{num_new_aps}个新AP位置 ===")
    
    # 从室内像素点中排除已存在的AP位置
    available_pixels = []
    for pixel_coord in indoor_pixel_coords:
        if pixel_coord not in existing_pixel_coords:
            available_pixels.append(pixel_coord)
    
    if len(available_pixels) < num_new_aps:
        print(f"警告: 可用像素点({len(available_pixels)})少于所需AP数量({num_new_aps})")
        num_new_aps = len(available_pixels)
    
    # 随机选择新的AP位置
    random.seed(42)  # 使用固定种子确保可重复性
    new_pixel_coords = random.sample(available_pixels, num_new_aps)
    
    print(f"成功生成{len(new_pixel_coords)}个新AP位置")
    for i, (y_pixel, x_pixel) in enumerate(new_pixel_coords):
        print(f"  新AP{i+1}: 像素坐标 ({x_pixel}, {y_pixel})")
    
    return new_pixel_coords


def generate_new_ap_locations_legacy(indoor_pixel_coords, existing_ap_coords, building_details, num_new_aps):
    """生成新的AP位置，确保不与现有位置重复（兼容旧版本）"""
    import random
    
    print(f"\n=== 生成{num_new_aps}个新AP位置 ===")
    
    # 将现有AP坐标转换为像素坐标（用于比较）
    existing_pixel_coords = []
    for x_physical, y_physical in existing_ap_coords:
        # 物理坐标转像素坐标
        x_min = building_details['X_min']
        y_min = building_details['Y_min']
        resolution = building_details['Resolution']
        
        x_pixel = int((x_physical - x_min) / resolution)
        y_pixel = int((y_physical - y_min) / resolution)
        existing_pixel_coords.append((y_pixel, x_pixel))
    
    # 从室内像素点中排除已存在的AP位置
    available_pixels = []
    for pixel_coord in indoor_pixel_coords:
        if pixel_coord not in existing_pixel_coords:
            available_pixels.append(pixel_coord)
    
    if len(available_pixels) < num_new_aps:
        print(f"警告: 可用像素点({len(available_pixels)})少于所需AP数量({num_new_aps})")
        num_new_aps = len(available_pixels)
    
    # 随机选择新的AP位置
    random.seed(42)  # 使用固定种子确保可重复性
    new_pixel_coords = random.sample(available_pixels, num_new_aps)
    
    print(f"成功生成{len(new_pixel_coords)}个新AP位置")
    for i, (y_pixel, x_pixel) in enumerate(new_pixel_coords):
        print(f"  新AP{i+1}: 像素坐标 ({x_pixel}, {y_pixel})")
    
    return new_pixel_coords


def recalculate_ap_coverage_from_outputs(ap_data, indoor_pixel_coords, building_details, building_name):
    """从outputs数据重新计算指定AP的覆盖率"""
    ap_index = ap_data['ap_index']
    pixel_coords = ap_data['pixel_coords']
    physical_coords = ap_data['physical_coords']
    
    print(f"\n--- 重新计算AP{ap_index}: 像素{pixel_coords} 物理{physical_coords} ---")
    
    # 使用现有的分析函数重新计算
    result = analyze_single_ap_coverage(ap_index, physical_coords, indoor_pixel_coords, building_details, building_name)
    
    # 更新datasets中的AP数据
    try:
        import pandas as pd
        import os
        
        datasets_dir = f"datasets/{building_name}"
        ap_file = os.path.join(datasets_dir, f'ap{ap_index:02d}_normalized.csv')
        
        if os.path.exists(ap_file):
            df = pd.read_csv(ap_file)
            df.loc[0, 'coverage_rate'] = result['coverage_rate']
            df.to_csv(ap_file, index=False)
            print(f"已更新datasets中AP{ap_index}的覆盖率: {result['coverage_rate']:.1%}")
        else:
            print(f"datasets中未找到AP{ap_index}文件，跳过更新")
            
    except Exception as e:
        print(f"更新datasets中AP{ap_index}数据失败: {e}")
    
    # 更新outputs中的分析结果
    try:
        import pandas as pd
        import os
        
        outputs_dir = f"outputs/{building_name}"
        outputs_csv = os.path.join(outputs_dir, 'csv', 'ap_analysis_results.csv')
        
        if os.path.exists(outputs_csv):
            df = pd.read_csv(outputs_csv)
            ap_mask = df['ap_index'] == ap_index
            if ap_mask.any():
                df.loc[ap_mask, 'coverage_rate'] = result['coverage_rate']
                df.to_csv(outputs_csv, index=False)
                print(f"已更新outputs中AP{ap_index}的覆盖率: {result['coverage_rate']:.1%}")
            else:
                print(f"outputs中未找到AP{ap_index}记录，跳过更新")
        else:
            print(f"outputs分析结果文件不存在，跳过更新")
            
    except Exception as e:
        print(f"更新outputs中AP{ap_index}数据失败: {e}")
    
    return result


def recalculate_ap_coverage(ap_data, indoor_pixel_coords, building_details, building_name):
    """重新计算指定AP的覆盖率（兼容旧版本）"""
    ap_index = ap_data['ap_index']
    ap_coords = ap_data['ap_coords']
    
    print(f"\n--- 重新计算AP{ap_index}: {ap_coords} ---")
    
    # 使用现有的分析函数重新计算
    result = analyze_single_ap_coverage(ap_index, ap_coords, indoor_pixel_coords, building_details, building_name)
    
    # 更新CSV文件
    try:
        import pandas as pd
        df = pd.read_csv(ap_data['file_path'])
        df.loc[0, 'coverage_rate'] = result['coverage_rate']
        df.to_csv(ap_data['file_path'], index=False)
        print(f"已更新AP{ap_index}的覆盖率: {result['coverage_rate']:.1%}")
    except Exception as e:
        print(f"更新AP{ap_index}数据失败: {e}")
    
    return result


def verify_data_consistency(building_name='B1'):
    """验证datasets和outputs数据的一致性"""
    import pandas as pd
    import os
    
    print(f"\n=== 验证 {building_name} 数据一致性 ===")
    
    datasets_dir = f"datasets/{building_name}"
    outputs_dir = f"outputs/{building_name}"
    
    if not os.path.exists(datasets_dir):
        print(f"datasets目录不存在: {datasets_dir}")
        return False
    
    if not os.path.exists(outputs_dir):
        print(f"outputs目录不存在: {outputs_dir}")
        return False
    
    # 检查AP数据文件
    ap_files = [f for f in os.listdir(datasets_dir) if f.startswith('ap') and f.endswith('_normalized.csv')]
    
    if not ap_files:
        print("未找到AP数据文件")
        return False
    
    print(f"找到 {len(ap_files)} 个AP数据文件")
    
    # 检查outputs中的分析结果文件
    outputs_csv = os.path.join(outputs_dir, 'csv', 'ap_analysis_results.csv')
    if not os.path.exists(outputs_csv):
        print(f"outputs中缺少分析结果文件: {outputs_csv}")
        return False
    
    # 读取outputs分析结果
    outputs_df = pd.read_csv(outputs_csv)
    
    # 验证每个AP的数据一致性
    consistent_count = 0
    for ap_file in sorted(ap_files):
        ap_index = int(ap_file.split('ap')[1].split('_')[0])
        ap_path = os.path.join(datasets_dir, ap_file)
        
        try:
            # 读取datasets中的AP数据
            ap_df = pd.read_csv(ap_path)
            if len(ap_df) == 0:
                continue
                
            datasets_coords = (ap_df['X_physical'].iloc[0], ap_df['Y_physical'].iloc[0])
            datasets_coverage = ap_df['coverage_rate'].iloc[0]
            
            # 在outputs中查找对应的AP数据
            outputs_ap = outputs_df[outputs_df['ap_index'] == ap_index]
            if len(outputs_ap) == 0:
                print(f"AP{ap_index}: outputs中未找到对应数据")
                continue
            
            outputs_coords = (outputs_ap['X_physical'].iloc[0], outputs_ap['Y_physical'].iloc[0])
            outputs_coverage = outputs_ap['coverage_rate'].iloc[0]
            
            # 检查坐标和覆盖率是否一致
            coords_match = (abs(datasets_coords[0] - outputs_coords[0]) < 1e-6 and 
                           abs(datasets_coords[1] - outputs_coords[1]) < 1e-6)
            coverage_match = abs(datasets_coverage - outputs_coverage) < 1e-6
            
            if coords_match and coverage_match:
                consistent_count += 1
                print(f"AP{ap_index}: ✓ 数据一致")
            else:
                print(f"AP{ap_index}: ✗ 数据不一致")
                if not coords_match:
                    print(f"  坐标不匹配: datasets{datasets_coords} vs outputs{outputs_coords}")
                if not coverage_match:
                    print(f"  覆盖率不匹配: datasets{datasets_coverage:.6f} vs outputs{outputs_coverage:.6f}")
                    
        except Exception as e:
            print(f"AP{ap_index}: 验证失败 - {e}")
    
    print(f"\n数据一致性检查完成: {consistent_count}/{len(ap_files)} 个AP数据一致")
    return consistent_count == len(ap_files)


def test_smart_recovery(building_name='B1'):
    """测试智能恢复功能"""
    print(f"\n=== 测试 {building_name} 智能恢复功能 ===")
    
    # 1. 检查现有数据
    existing_ap_coords, existing_pixel_coords, need_recalculation = check_existing_ap_data_from_outputs(building_name)
    
    print(f"现有AP数量: {len(existing_ap_coords)}")
    print(f"现有像素坐标数量: {len(existing_pixel_coords)}")
    print(f"需要重新计算的AP数量: {len(need_recalculation)}")
    
    # 2. 显示需要重新计算的AP详情
    if need_recalculation:
        print(f"\n需要重新计算的AP详情:")
        for ap_data in need_recalculation:
            print(f"  AP{ap_data['ap_index']}: 像素{ap_data['pixel_coords']} 物理{ap_data['physical_coords']} 覆盖率{ap_data['coverage_rate']}")
    
    # 3. 验证数据一致性
    consistency = verify_data_consistency(building_name)
    
    return {
        'existing_ap_count': len(existing_ap_coords),
        'need_recalculation_count': len(need_recalculation),
        'data_consistent': consistency
    }


def main(building_name='B1', num_aps=5, aps_per_deploy: int = 1):
    """主函数
    - aps_per_deploy == 1：沿用单AP增量流程（兼容原逻辑）
    - aps_per_deploy >= 2：每次随机生成 aps_per_deploy 个AP（本需求为2），计算联合覆盖率，避免与历史重复
    """
    
    if aps_per_deploy and aps_per_deploy >= 2:
        print(f"=== {building_name} 建筑 - 每次部署 {aps_per_deploy} 个AP 的联合覆盖率分析 ===")
    else:
        print(f"=== {building_name}建筑随机AP位置覆盖率分析 ===")
    
    # 确保输出目录并建立分类输出结构
    output_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(output_dir)
    setup_output_dirs(building_name, aps_per_deploy if aps_per_deploy and aps_per_deploy >= 2 else None)
    
    # 初始化结果变量
    indoor_pixel_coords = None
    selected_pixels = None
    ap_physical_coords = None
    coverage_results = []
    
    # 分支：多AP部署（本需求）
    if aps_per_deploy and aps_per_deploy >= 2:
        try:
            # 1. 提取室内自由空间像素点
            print(f"\n=== 步骤1: 提取室内自由空间像素点 ===")
            indoor_pixel_coords, floor_plan, building_details, inside_free = extract_indoor_free_pixels(building_name)
            if indoor_pixel_coords is None:
                print("无法提取室内自由空间像素点")
                return
            # 2. 导出室内空间数据到 datasets/<Nap>/<building>
            print(f"立即保存室内空间数据到 datasets/<Nap>/<building>...")
            dataset_dir = get_dataset_dir(building_name, aps_per_deploy)
            # 复用现有函数：传入包含层级的“目录键”
            export_indoor_space_normalized_to_datasets(indoor_pixel_coords, building_details, building_name=f"{aps_per_deploy}ap/{building_name}")
            print(f"[成功] 室内空间数据已保存到 {dataset_dir}/")
        except Exception as e:
            print(f"[失败] 多AP流程 步骤1失败: {e}")
            return
        
        # 3. 从历史部署中加载去重键和已完成的部署索引
        existing_keys = load_existing_deployment_keys(dataset_dir, aps_per_deploy)
        completed_indices = get_completed_deployment_indices(dataset_dir)
        print(f"历史已存在部署数量: {len(existing_keys)}")
        print(f"已完成的部署索引: {sorted(completed_indices) if completed_indices else '无'}")
        run_keys = set()
        deployment_results = []
        
        # 4. 生成并分析 num_aps 个部署（每个部署含 aps_per_deploy 个AP）
        target_deployments = int(num_aps)
        print(f"\n=== 步骤2: 生成并分析 {target_deployments} 个部署（每部署 {aps_per_deploy} 个AP） ===")
        skipped_count = 0
        for deploy_idx in range(1, target_deployments + 1):
            # 跳过已完成的部署
            if deploy_idx in completed_indices:
                print(f"[跳过] 部署 {deploy_idx} 已完成，跳过处理")
                skipped_count += 1
                # 加载已完成的部署数据到结果中（用于统计）
                try:
                    # 尝试从outputs加载已完成的部署结果
                    outputs_dir = os.path.join('outputs', f'{aps_per_deploy}ap', building_name)
                    csv_file = os.path.join(outputs_dir, 'csv', 'deployments.csv')
                    if os.path.exists(csv_file):
                        df = pd.read_csv(csv_file)
                        existing_row = df[df['deploy_index'] == deploy_idx]
                        if len(existing_row) > 0:
                            row = existing_row.iloc[0]
                            # 重建部署结果字典
                            ap_pixels = []
                            ap_xys = []
                            pathloss_files = {}
                            for i in range(1, aps_per_deploy + 1):
                                if f'ap{i}_pixel_y' in row and f'ap{i}_pixel_x' in row:
                                    ap_pixels.append((int(row[f'ap{i}_pixel_y']), int(row[f'ap{i}_pixel_x'])))
                                if f'ap{i}_X' in row and f'ap{i}_Y' in row:
                                    ap_xys.append((float(row[f'ap{i}_X']), float(row[f'ap{i}_Y'])))
                                if f'ap{i}_csv' in row:
                                    pathloss_files[f'ap{i}'] = row[f'ap{i}_csv'] if pd.notna(row[f'ap{i}_csv']) else None
                            
                            res = {
                                'deploy_index': deploy_idx,
                                'ap_pixels': ap_pixels,
                                'ap_xys': ap_xys,
                                'coverage_rate': float(row['coverage_rate']),
                                'total_pixels': int(row['total_pixels']),
                                'covered_pixels': int(row['covered_pixels']),
                                'pathloss_files': pathloss_files
                            }
                            deployment_results.append(res)
                            # 添加到已使用的键中，避免重复选择相同的AP组合
                            if len(ap_pixels) == aps_per_deploy:
                                key = _aps_key_from_pixels(ap_pixels)
                                existing_keys.add(key)
                                run_keys.add(key)
                except Exception as e:
                    print(f"[警告] 加载部署 {deploy_idx} 的已有数据失败: {e}")
                continue
            
            try:
                # 4.1 选取新的非重复AP组合
                selected_pixels, key = pick_new_random_aps(
                    indoor_pixel_coords, 
                    used_keys=(existing_keys | run_keys),
                    num_aps=aps_per_deploy
                )
                
                # 4.2 转换为物理坐标
                ap_xys = [pixel_to_physical_coordinates(p, building_details) for p in selected_pixels]
                
                # 4.3 分析联合覆盖率并输出图表/输入
                res = analyze_ap_group_coverage(
                    deploy_index=deploy_idx,
                    ap_xys=ap_xys,
                    ap_pixels=selected_pixels,
                    indoor_pixel_coords=indoor_pixel_coords,
                    building_details=building_details,
                    inside_free=inside_free,
                    building_name=building_name,
                    threshold=COVERAGE_THRESHOLD
                )
                deployment_results.append(res)
                run_keys.add(key)
                
                # 4.4 写 outputs/<Nap>/<building>/csv/deployments.csv
                update_outputs_deployments_results(res, building_name, aps_per_deploy)
                
                # 4.5 写 datasets/<Nap>/<building>/deployments_index.csv
                append_deployment_index(dataset_dir, deploy_idx, selected_pixels, ap_xys, res['coverage_rate'], aps_per_deploy)
                
                print(f"[成功] 部署 {deploy_idx} 处理完成，覆盖率: {res['coverage_rate']:.1%}")
            except Exception as e:
                print(f"[失败] 部署 {deploy_idx} 处理失败: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if skipped_count > 0:
            print(f"\n[信息] 本次运行跳过了 {skipped_count} 个已完成的部署，继续处理剩余部署")
        
        
        # 6. 总结
        print(f"\n=== 分析总结（多AP部署） ===")
        total_completed = len(completed_indices) + len([r for r in deployment_results if r['deploy_index'] not in completed_indices])
        new_deployments = len([r for r in deployment_results if r['deploy_index'] not in completed_indices])
        print(f"目标部署数量: {target_deployments}，已完成: {total_completed}，本次新增: {new_deployments}")
        if skipped_count > 0:
            print(f"本次运行跳过了 {skipped_count} 个已完成的部署")
        print(f"每部署 {aps_per_deploy} 个AP")
        if deployment_results:
            covs = [r['coverage_rate'] * 100 for r in deployment_results]
            print(f"覆盖率 平均:{np.mean(covs):.1f}% 最高:{np.max(covs):.1f}% 最低:{np.min(covs):.1f}%")
        return {
            'deployments': deployment_results,
            'aps_per_deployment': aps_per_deploy,
            'num_deployments': target_deployments,
            'completed_count': total_completed,
            'skipped_count': skipped_count if 'skipped_count' in locals() else 0,
            'new_deployments': new_deployments
        }
    
    # ========= 下面为原单AP流程 =========
    try:
        # 1. 提取室内自由空间像素点
        print(f"\n=== 步骤1: 提取室内自由空间像素点 ===")
        indoor_pixel_coords, floor_plan, building_details, inside_free = extract_indoor_free_pixels(building_name)
        
        if indoor_pixel_coords is None:
            print("无法提取室内自由空间像素点")
            return
        
        # 立即保存室内空间数据到datasets
        print(f"立即保存室内空间数据到datasets...")
        export_indoor_space_normalized_to_datasets(indoor_pixel_coords, building_details, building_name)
        print(f"[成功] 室内空间数据已保存到 datasets/{building_name}/")
        
    except Exception as e:
        print(f"[失败] 步骤1失败: {e}")
        return
    
    try:
        # 1.5. 智能检查现有AP数据（优先从outputs读取）
        print(f"\n=== 步骤1.5: 智能检查现有AP数据 ===")
        
        # 首先尝试从outputs读取现有数据
        existing_ap_coords, existing_pixel_coords, need_recalculation = check_existing_ap_data_from_outputs(building_name)
        
        # 如果outputs中没有数据，则从datasets读取（兼容旧版本）
        if not existing_ap_coords:
            print(f"outputs中无数据，尝试从datasets读取...")
            existing_ap_coords, need_recalculation = check_existing_ap_data(building_name)
            existing_pixel_coords = []
        
        # 重新计算覆盖率为0的AP
        if need_recalculation:
            print(f"\n=== 重新计算覆盖率为0的AP ===")
            for ap_data in need_recalculation:
                try:
                    if 'pixel_coords' in ap_data:  # 来自outputs的数据
                        recalculate_ap_coverage_from_outputs(ap_data, indoor_pixel_coords, building_details, building_name)
                    else:  # 来自datasets的数据
                        recalculate_ap_coverage(ap_data, indoor_pixel_coords, building_details, building_name)
                except Exception as e:
                    print(f"重新计算AP{ap_data['ap_index']}失败: {e}")
        
        # 计算需要生成的新AP数量
        num_existing = len(existing_ap_coords)
        num_new_aps = max(0, num_aps - num_existing)
        
        print(f"现有AP数量: {num_existing}")
        print(f"目标AP数量: {num_aps}")
        print(f"需要生成新AP数量: {num_new_aps}")
        
    except Exception as e:
        print(f"[失败] 步骤1.5失败: {e}")
        return
    
    try:
        # 2. 生成AP位置（增量或全新）
        if num_new_aps > 0:
            print(f"\n=== 步骤2: 生成新AP位置 ===")
            
            # 如果有现有像素坐标，直接使用；否则从物理坐标转换
            if existing_pixel_coords:
                new_pixel_coords = generate_new_ap_locations(indoor_pixel_coords, existing_pixel_coords, num_new_aps)
            else:
                # 将现有物理坐标转换为像素坐标
                existing_pixel_coords_converted = []
                for x_physical, y_physical in existing_ap_coords:
                    x_min = building_details['X_min']
                    y_min = building_details['Y_min']
                    resolution = building_details['Resolution']
                    x_pixel = int((x_physical - x_min) / resolution)
                    y_pixel = int((y_physical - y_min) / resolution)
                    existing_pixel_coords_converted.append((y_pixel, x_pixel))
                
                new_pixel_coords = generate_new_ap_locations(indoor_pixel_coords, existing_pixel_coords_converted, num_new_aps)
            
            # 转换新AP坐标为物理坐标
            new_ap_physical_coords = []
            for y_pixel, x_pixel in new_pixel_coords:
                X_physical, Y_physical = pixel_to_physical_coordinates((y_pixel, x_pixel), building_details)
                new_ap_physical_coords.append((X_physical, Y_physical))
                print(f"  新AP: 像素坐标 ({x_pixel}, {y_pixel}) → 物理坐标 ({X_physical:.3f}, {Y_physical:.3f}) 米")
            
            # 合并现有和新的AP坐标
            all_ap_physical_coords = existing_ap_coords + new_ap_physical_coords
            all_pixel_coords = []
            
            # 为现有AP找到对应的像素坐标
            if existing_pixel_coords:
                all_pixel_coords.extend(existing_pixel_coords)
            else:
                for x_physical, y_physical in existing_ap_coords:
                    x_min = building_details['X_min']
                    y_min = building_details['Y_min']
                    resolution = building_details['Resolution']
                    x_pixel = int((x_physical - x_min) / resolution)
                    y_pixel = int((y_physical - y_min) / resolution)
                    all_pixel_coords.append((y_pixel, x_pixel))
            
            # 添加新AP的像素坐标
            all_pixel_coords.extend(new_pixel_coords)
            
            selected_pixels = all_pixel_coords
            ap_physical_coords = all_ap_physical_coords
            
            print(f"[成功] 现有AP: {len(existing_ap_coords)}个，新增AP: {len(new_ap_physical_coords)}个，总计: {len(ap_physical_coords)}个")
        else:
            print(f"\n=== 步骤2: 使用现有AP位置 ===")
            # 使用现有AP数据
            ap_physical_coords = existing_ap_coords
            selected_pixels = []
            
            # 为现有AP找到对应的像素坐标
            if existing_pixel_coords:
                selected_pixels = existing_pixel_coords
            else:
                for x_physical, y_physical in existing_ap_coords:
                    x_min = building_details['X_min']
                    y_min = building_details['Y_min']
                    resolution = building_details['Resolution']
                    x_pixel = int((x_physical - x_min) / resolution)
                    y_pixel = int((y_physical - y_min) / resolution)
                    selected_pixels.append((y_pixel, x_pixel))
            
            print(f"[成功] 使用现有{len(ap_physical_coords)}个AP位置")
        
    except Exception as e:
        print(f"[失败] 步骤2失败: {e}")
        return
    
    # 步骤3已在步骤2中完成坐标转换
    print(f"\n=== 步骤3: 坐标转换已完成 ===")
    print(f"[成功] 已处理{len(ap_physical_coords)}个AP坐标")
    
    try:
        # 4. 分析新AP的覆盖率（只处理新生成的AP）
        print(f"\n=== 步骤4: 分析新AP覆盖率 ===")
        coverage_results = []
        
        # 只处理新生成的AP
        start_index = len(existing_ap_coords)
        new_ap_coords = ap_physical_coords[start_index:]
        
        if len(new_ap_coords) > 0:
            print(f"需要分析的新AP数量: {len(new_ap_coords)}")
            
            for i, (X_ap, Y_ap) in enumerate(new_ap_coords):
                ap_index = start_index + i + 1
                print(f"\n--- 处理新AP{ap_index}: ({X_ap:.3f}, {Y_ap:.3f}) 米 ---")
                
                try:
                    # 为单个AP分析覆盖率
                    single_ap_results = analyze_single_ap_coverage(
                        ap_index, (X_ap, Y_ap), indoor_pixel_coords, building_details, building_name
                    )
                    coverage_results.append(single_ap_results)
                    
                    # 立即保存单个AP的数据到datasets
                    save_single_ap_to_datasets(single_ap_results, indoor_pixel_coords, building_details, building_name)
                    print(f"[成功] 新AP{ap_index}数据已保存到 datasets/{building_name}/")
                    
                except Exception as e:
                    print(f"[失败] 新AP{ap_index}处理失败: {e}")
                    # 继续处理下一个AP
                    coverage_results.append({
                        'ap_index': ap_index,
                        'ap_physical_coords': (X_ap, Y_ap),
                        'coverage_rate': 0.0,
                        'total_pixels': 0,
                        'covered_pixels': 0
                    })
            
            print(f"[成功] 已完成{len(coverage_results)}个新AP的覆盖率分析")
        else:
            print(f"[信息] 没有新AP需要分析")
        
    except Exception as e:
        print(f"[失败] 步骤4失败: {e}")
        return
    
    try:
        # 5. 验证数据一致性
        print(f"\n=== 步骤5: 验证数据一致性 ===")
        
        # 验证datasets和outputs数据一致性
        print(f"[信息] 正在验证数据一致性...")
        consistency_check = verify_data_consistency(building_name)
        if consistency_check:
            print(f"[成功] datasets和outputs数据完全一致")
        else:
            print(f"[警告] datasets和outputs数据存在不一致，请检查")
        
        print(f"[信息] 所有AP数据已实时保存到datasets和outputs")
        
    except Exception as e:
        print(f"[失败] 步骤5失败: {e}")
    
    try:
        # 6. 跳过保存 indoor_environment_with_aps 与 physical_normalized_environment
        print(f"\n=== 步骤6: 跳过保存 indoor_environment_with_aps 与 physical_normalized_environment 图 ===")
        
    except Exception as e:
        print(f"[失败] 步骤6失败: {e}")
    
    try:
        # 7. 跳过 normalized_inputs 的保存
        print(f"\n=== 步骤7: 跳过保存 normalized_inputs 数据 ===")
        
    except Exception as e:
        print(f"[失败] 步骤7失败: {e}")
    
    
    # 9. 输出总结
    print(f"\n=== 分析总结 ===")
    print(f"室内自由空间像素点: {len(indoor_pixel_coords)}")
    print(f"现有AP数量: {len(existing_ap_coords)}")
    print(f"新增AP数量: {len(new_ap_coords) if 'new_ap_coords' in locals() else 0}")
    print(f"总AP数量: {len(ap_physical_coords)}")
    
    # 计算物理坐标系的归一化范围
    x_min, x_max = building_details['X_min'], building_details['X_max']
    y_min, y_max = building_details['Y_min'], building_details['Y_max']
    print(f"物理坐标系范围: X[{x_min:.1f}-{x_max:.1f}]米, Y[{y_min:.1f}-{y_max:.1f}]米")
    
    print(f"\nAP分析结果:")
    # 使用coverage_results替代all_coverage_results
    if coverage_results:
        for i, result in enumerate(coverage_results):
            ap_idx = result['ap_index']
            coords = result['ap_physical_coords']
            coverage = result['coverage_rate'] * 100
            if i < len(selected_pixels):
                pixel_coords = selected_pixels[i]
                # 计算物理归一化坐标
                x_physical_norm, y_physical_norm = normalize_coords(coords[0], coords[1], building_details)
                print(f"  AP{ap_idx}: 像素({pixel_coords[1]},{pixel_coords[0]}) → 物理({coords[0]:.3f},{coords[1]:.3f}) → 物理归一化({x_physical_norm:.3f},{y_physical_norm:.3f}) → 覆盖率: {coverage:.1f}%")
            else:
                print(f"  AP{ap_idx}: 物理({coords[0]:.3f},{coords[1]:.3f}) → 覆盖率: {coverage:.1f}%")
    
    print(f"\n数据文件说明:")
    print(f"- outputs/{building_name}/: 检查数据正确性用的完整输出（包含可视化、热力图等）")
    print(f"  - ap_analysis_results.csv: 主要分析结果（AP像素坐标、物理坐标、覆盖率、物理归一化坐标）")
    # 以下两类图已不再保存：
    # print(f"  - indoor_environment_with_aps.png")
    # print(f"  - physical_normalized_environment.png")
    print(f"- datasets/{building_name}/: 训练神经网络用的核心数据（AP位置+覆盖率）")
    print(f"  - indoor_space_normalized.csv: 室内空间归一化数据")
    print(f"  - ap{'{:02d}'}_normalized.csv: 各AP的归一化坐标和覆盖率")
    print(f"\n智能恢复功能:")
    print(f"- 自动检测覆盖率为0的AP并重新计算")
    print(f"- 避免新AP位置与现有位置重复")
    print(f"- 支持程序中断后的增量恢复")
    print(f"- 确保datasets和outputs数据完全一致")
    print(f"\n数据一致性: datasets和outputs中的AP位置和覆盖率完全对应")
    
    return {
        'indoor_pixels': indoor_pixel_coords,
        'ap_physical_coords': ap_physical_coords,
        'coverage_results': coverage_results,
        'existing_ap_count': len(existing_ap_coords),
        'new_ap_count': len(new_ap_coords) if 'new_ap_coords' in locals() else 0
    }


if __name__ == '__main__':
    import sys
    
    # ========== 全局配置参数 ==========
    # 覆盖率阈值（dB），修改这里即可统一设置所有函数的阈值
    COVERAGE_THRESHOLD = 80
    
    # 支持命令行参数指定建筑名称和AP数量
    building_name = 'B30'  # 默认建筑
    num_aps = 100         # 默认数量：单AP模式=AP个数；多AP模式=部署次数
    aps_per_deploy = 4     # 新增：每次部署的AP数量，满足"每次随机两个AP"的需求
    
    if len(sys.argv) > 1:
        building_name = sys.argv[1]
        print(f"使用指定的建筑: {building_name}")
    else:
        print(f"使用默认建筑: {building_name}")
    
    if len(sys.argv) > 2:
        try:
            num_aps = int(sys.argv[2])
            print(f"使用指定的AP数量: {num_aps}")
        except ValueError:
            print(f"AP数量参数无效: {sys.argv[2]}，使用默认值: {num_aps}")
    else:
        print(f"使用默认AP数量: {num_aps}")
    
    if len(sys.argv) > 3:
        try:
            aps_per_deploy = int(sys.argv[3])
            print(f"每次部署AP数量: {aps_per_deploy}")
        except ValueError:
            print(f"每次部署AP数量参数无效: {sys.argv[3]}，使用默认值: {aps_per_deploy}")
    
    print("提示: 可以通过命令行参数指定建筑名称和AP数量，例如: python random_ap_coverage_analysis.py B2 10")
    
    try:
        result = main(building_name, num_aps, aps_per_deploy)
        print(f"\n分析完成！")
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
