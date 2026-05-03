import time
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re
from PIL import Image

# 配置matplotlib支持中文显示，解决字体警告
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from utils.floor_plan_util import Building  # 用于处理建筑平面图
from utils.pathloss_utils import calc_coverage  # 用于计算当前AP布局的覆盖率和路径损耗
from utils.pathloss_to_llm_coverter import find_building_boundary, create_indoor_mask  # 用于建筑边界识别

class CustomAPCalculator:
    """自定义AP位置计算器"""
    
    def __init__(self, building_name):
        """
        初始化计算器
        
        Args:
            building_name: 建筑名称，如 'B20', 'B27' 等
        """
        self.building_name = building_name
        self.building = Building(building_name)
        self.floor_info = self.building._get_building_image()
        self.building_details = self.building.building_details
        
        print(f"✅ 成功加载建筑: {building_name}")
        print(f"📏 建筑尺寸: {self.building_details['Width']:.1f}m × {self.building_details['Height']:.1f}m")
        print(f"📍 坐标范围: X({self.building_details['X_min']:.1f}, {self.building_details['X_max']:.1f}), Y({self.building_details['Y_min']:.1f}, {self.building_details['Y_max']:.1f})")
    
    def calculate_coverage(self, ap_locations, threshold=60):
        """
        计算指定AP位置的覆盖率
        
        Args:
            ap_locations: AP位置列表，格式如 [[X1, Y1, Z1], [X2, Y2, Z2], ...]
            threshold: 信号强度阈值（dB），默认40dB
        
        Returns:
            dict: 包含覆盖率、边界信息、路径损耗图、覆盖图的字典
        """
        if not ap_locations or len(ap_locations) == 0:
            print(f"\n⚠️ 没有AP位置，将生成纯建筑平面图...")
            return self._generate_building_only_result()
        
        print(f"\n🔄 开始计算 {len(ap_locations)} 个AP位置的覆盖率...")
        start_time = time.time()
        
        try:
            # 计算覆盖率
            coverage, boundary_info, pathloss_map, coverage_map = calc_coverage(ap_locations, self.building_name, threshold)
            
            calculation_time = time.time() - start_time
            
            # 整理结果
            result = {
                'coverage': coverage,
                'boundary_info': boundary_info,
                'pathloss_map': pathloss_map,
                'coverage_map': coverage_map,
                'ap_locations': ap_locations,
                'calculation_time': calculation_time
            }
            
            # 打印结果
            self._print_results(result)
            
            return result
            
        except Exception as e:
            print(f"❌ 计算过程中出现错误: {str(e)}")
            return None
    
    def _generate_building_only_result(self):
        """生成只有建筑平面图的结果（没有AP）"""
        # 创建空的路径损耗图和覆盖图
        if self.floor_info is not None:
            floor_plan = np.array(self.floor_info)
            # 创建全为150的路径损耗图（表示无信号）
            pathloss_map = np.full_like(floor_plan, 150, dtype=float)
            # 创建全为0的覆盖图（表示无覆盖）
            coverage_map = np.zeros_like(floor_plan, dtype=int)
        else:
            # 如果没有建筑信息，创建默认尺寸的图
            pathloss_map = np.full((100, 100), 150, dtype=float)
            coverage_map = np.zeros((100, 100), dtype=int)
        
        result = {
            'coverage': 0.0,  # 无AP，覆盖率为0
            'boundary_info': self.building_details,
            'pathloss_map': pathloss_map,
            'coverage_map': coverage_map,
            'ap_locations': [],  # 空列表
            'calculation_time': 0.0
        }
        
        print(f"\n📊 建筑平面图结果:")
        print(f"   🏢 建筑: {self.building_name}")
        print(f"   📍 AP数量: 0")
        print(f"   📈 覆盖率: 0.0%")
        print(f"   ⏱️  计算时间: 0.0秒")
        print(f"   📐 边界信息: {self.building_details}")
        
        return result
    
    def _get_next_sequence_number(self):
        """获取下一个序号（在实际输出目录 original dataset/{building} 下扫描）"""
        # 使用与保存一致的输出目录
        building_dir = self._get_output_directory(None)
        if not os.path.exists(building_dir):
            return 1

        # 提取序号
        sequence_numbers = []

        # 1. 检查主目录中的数据文件夹
        data_dir = f"{building_dir}/{self.building_name}_data_files"
        if os.path.exists(data_dir):
            files = os.listdir(data_dir)
            try:
                print(f"   📂 扫描数据目录: {data_dir}")
                print(f"   📄 文件: {files}")
            except Exception:
                pass
            for file in files:
                # 匹配格式：{building_name}_custom_{序号}_xxx
                match = re.search(rf'{self.building_name}_custom_(\d{{3}})_', file)
                if match:
                    sequence_numbers.append(int(match.group(1)))
                else:
                    try:
                        print(f"   ❔ 未匹配: {file}")
                    except Exception:
                        pass
        
        # 2. 检查所有子目录中的文件
        subdirs = [d for d in os.listdir(building_dir) if os.path.isdir(os.path.join(building_dir, d))]
        try:
            print(f"   📁 子目录: {subdirs}")
        except Exception:
            pass
        for subdir in subdirs:
            if subdir.startswith(f"{self.building_name}_"):
                subdir_path = os.path.join(building_dir, subdir)
                if os.path.isdir(subdir_path):
                    # 检查子目录中的文件
                    files = os.listdir(subdir_path)
                    try:
                        print(f"   🔍 扫描子目录: {subdir_path}")
                        print(f"   📄 文件: {files}")
                    except Exception:
                        pass
                    for file in files:
                        # 匹配格式：{building_name}_custom_{序号}_xxx 或 {building_name}_heatmap_{序号}_xxx 或 {building_name}_interactive_{序号}_xxx
                        match = re.search(rf'{self.building_name}_(?:custom|heatmap|interactive|binary)_(\d{{3}})', file)
                        if match:
                            sequence_numbers.append(int(match.group(1)))
                        else:
                            try:
                                print(f"   ❔ 未匹配: {file}")
                            except Exception:
                                pass
        
        # 调试输出：查看扫描结果
        try:
            print(f"🗂️ 序号扫描目录: {building_dir}")
            print(f"🔎 已发现历史序号: {sorted(set(sequence_numbers)) if sequence_numbers else '[]'}")
        except Exception:
            pass

        # 返回下一个序号
        if sequence_numbers:
            return max(sequence_numbers) + 1
        else:
            return 1
    
    def _print_results(self, result):
        """打印计算结果"""
        print(f"\n📊 计算结果:")
        print(f"   🏢 建筑: {self.building_name}")
        print(f"   📍 AP数量: {len(result['ap_locations'])}")
        print(f"   📍 AP位置: {result['ap_locations']}")
        print(f"   📈 覆盖率: {result['coverage']:.2f}%")
        print(f"   ⏱️  计算时间: {result['calculation_time']:.2f}秒")
        print(f"   📐 边界信息: {result['boundary_info']}")
    
    def save_results(self, result, output_dir=None, sequence_num=None):
        """保存计算结果到文件"""
        # 获取输出目录
        output_dir = self._get_output_directory(output_dir)
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 创建数据文件夹
        data_dir = f"{output_dir}/{self.building_name}_data_files"
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        
        # 获取下一个序号（如果未提供）
        if sequence_num is None:
            sequence_num = self._get_next_sequence_number()
        filename = f"{self.building_name}_custom_{sequence_num:03d}"
        
        # 保存AP位置和覆盖率数据
        data_df = pd.DataFrame({
            'AP_Index': range(1, len(result['ap_locations']) + 1),
            'X': [loc[0] for loc in result['ap_locations']],
            'Y': [loc[1] for loc in result['ap_locations']],
            'Z': [loc[2] for loc in result['ap_locations']]
        })
        data_df.to_csv(f"{data_dir}/{filename}_ap_locations.csv", index=False)
        
        # 保存覆盖率数据
        coverage_data = {
            'building_name': self.building_name,
            'coverage_percentage': result['coverage'],
            'ap_count': len(result['ap_locations']),
            'calculation_time': result['calculation_time'],
            'sequence_number': sequence_num
        }
        pd.DataFrame([coverage_data]).to_csv(f"{data_dir}/{filename}_coverage_summary.csv", index=False)
        
        print(f"\n💾 结果已保存到:")
        print(f"   📁 AP位置: {data_dir}/{filename}_ap_locations.csv")
        print(f"   📁 覆盖率摘要: {data_dir}/{filename}_coverage_summary.csv")
        
        # 返回序号，供其他方法使用
        return sequence_num
    
    def generate_binary_map(self, result, save_plot=True, output_dir=None, sequence_num=None, threshold=100):
        """生成二值图 - 显示覆盖和未覆盖区域，明确显示AP位置"""
        # 获取输出目录
        output_dir = self._get_output_directory(output_dir)
        try:
            print(f"\n🎨 正在生成二值图（阈值: {threshold}dB）...")
            
            fig, ax = plt.subplots(1, 1, figsize=(12, 10))
            
            # 获取建筑的实际物理边界信息
            x_min, x_max = self.building_details['X_min'], self.building_details['X_max']
            y_min, y_max = self.building_details['Y_min'], self.building_details['Y_max']
            
            print(f"🔍 物理尺寸信息:")
            print(f"   物理边界: X({x_min:.1f}, {x_max:.1f}), Y({y_min:.1f}, {y_max:.1f})")
            print(f"   物理尺寸: {x_max-x_min:.1f}m × {y_max-y_min:.1f}m")
            
            # 识别建筑边界和室内区域
            print(f"🔍 正在识别建筑边界...")
            building_boundary, contour = find_building_boundary(self.floor_info)
            indoor_mask = None
            
            if building_boundary and contour is not None:
                # 创建室内掩码
                indoor_mask = create_indoor_mask(self.floor_info, contour)
                
                if indoor_mask is not None:
                    # 创建二值图：达到阈值为1（覆盖），未达到为0（未覆盖）
                    binary_map = (result['pathloss_map'] < threshold).astype(float)
                    # 将室外区域设为NaN，这样在图中会显示为透明
                    binary_map[~indoor_mask] = np.nan
                    
                    print(f"✅ 成功创建二值图，室外区域将显示为透明")
                    
                    # 使用明显的颜色：更浅的绿色表示覆盖，红色表示未覆盖
                    # 创建自定义颜色映射：0=红色(未覆盖), 1=更浅绿色(覆盖), NaN=透明
                    from matplotlib.colors import ListedColormap
                    colors = ['red', 'lightcyan']  # 红色=未覆盖，更浅的青色=覆盖
                    cmap = ListedColormap(colors)
                    
                    # 显示二值图
                    im = ax.imshow(binary_map, cmap=cmap, vmin=0, vmax=1,
                                  extent=[x_min, x_max, y_min, y_max], origin='lower', aspect='equal')
                else:
                    print("⚠️ 无法创建室内掩码，使用传统方法")
                    # 如果无法创建室内掩码，使用原来的方法
                    binary_map = (result['pathloss_map'] < threshold).astype(float)
                    from matplotlib.colors import ListedColormap
                    colors = ['red', 'lightcyan']
                    cmap = ListedColormap(colors)
                    im = ax.imshow(binary_map, cmap=cmap, vmin=0, vmax=1,
                                  extent=[x_min, x_max, y_min, y_max], origin='lower', aspect='equal')
            else:
                print("⚠️ 无法识别建筑边界，使用传统方法")
                # 如果无法识别建筑边界，使用原来的方法
                binary_map = (result['pathloss_map'] < threshold).astype(float)
                from matplotlib.colors import ListedColormap
                colors = ['red', 'lightcyan']
                cmap = ListedColormap(colors)
                im = ax.imshow(binary_map, cmap=cmap, vmin=0, vmax=1,
                              extent=[x_min, x_max, y_min, y_max], origin='lower', aspect='equal')
            
            # 叠加建筑平面图结构（按物理尺寸）
            if self.floor_info is not None:
                floor_plan = np.array(self.floor_info)
                colors = ['none', 'black', 'white', 'gray']  # 0: free, 1: wall, 2: window, 3: door
                
                # 计算每个像素对应的物理尺寸
                pixel_width = (x_max - x_min) / floor_plan.shape[1]
                pixel_height = (y_max - y_min) / floor_plan.shape[0]
                
                for i in range(floor_plan.shape[0]):
                    for j in range(floor_plan.shape[1]):
                        element_type = floor_plan[i, j]
                        if element_type > 0:
                            # 计算物理坐标
                            x_phys = x_min + j * pixel_width
                            y_phys = y_min + i * pixel_height
                            
                            rect = plt.Rectangle((x_phys, y_phys), pixel_width, pixel_height,
                                               facecolor=colors[element_type], 
                                               alpha=1.0,  # 完全不透明
                                               edgecolor='black' if element_type == 1 else 'none',
                                               linewidth=0.8)
                            ax.add_patch(rect)
            
            # 明确显示AP位置
            if result['ap_locations']:
                print(f"📍 正在标记 {len(result['ap_locations'])} 个AP位置...")
                for i, (x, y, z) in enumerate(result['ap_locations']):
                    # 使用星号符号标记AP位置，红色，白色边框确保可见性
                    ax.plot(x, y, '*', markersize=20, markeredgecolor='white', 
                           markeredgewidth=2, markerfacecolor='red', alpha=0.9, zorder=10)
            
            # 设置坐标轴范围为物理尺寸
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            
            # 不显示坐标轴刻度和网格线
            ax.set_xticks([])
            ax.set_yticks([])
            
            # 不显示图例
            # from matplotlib.patches import Patch
            # legend_elements = [
            #     Patch(facecolor='green', label='覆盖区域 (信号强度≥阈值)'),
            #     Patch(facecolor='red', label='未覆盖区域 (信号强度<阈值)'),
            #     Patch(facecolor='blue', label='AP位置')
            # ]
            # ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
            
            plt.tight_layout()
            
            if save_plot:
                # 获取下一个序号（如果未提供）
                if sequence_num is None:
                    sequence_num = self._get_next_sequence_number()
                
                # 确保输出目录存在
                if not os.path.exists(output_dir):
                    os.makedirs(output_dir)
                
                # 保存PNG格式（二值图）
                binary_path = os.path.join(output_dir, f"{self.building_name}_binary_{sequence_num:03d}.png")
                plt.savefig(binary_path, dpi=300, bbox_inches='tight')
                print(f"   📊 二值图PNG已保存: {binary_path}")
            
            plt.close()
            return True
            
        except Exception as e:
            print(f"❌ 生成二值图过程中出现错误: {str(e)}")
            return False

    def generate_heatmap(self, result, save_plot=True, output_dir=None, sequence_num=None):
        """生成热力图并保存 - 只显示室内区域，室外区域透明"""
        # 获取输出目录
        output_dir = self._get_output_directory(output_dir)
        try:
            print(f"\n🎨 正在生成热力图（仅显示室内区域）...")
            
            fig, ax = plt.subplots(1, 1, figsize=(12, 10))
            
            # 获取建筑的实际物理边界信息（使用缩小后的尺寸）
            x_min, x_max = self.building_details['X_min'], self.building_details['X_max']
            y_min, y_max = self.building_details['Y_min'], self.building_details['Y_max']
            
            print(f"🔍 物理尺寸信息:")
            print(f"   物理边界: X({x_min:.1f}, {x_max:.1f}), Y({y_min:.1f}, {y_max:.1f})")
            print(f"   物理尺寸: {x_max-x_min:.1f}m × {y_max-y_min:.1f}m")
            
            # 🆕 识别建筑边界和室内区域
            print(f"🔍 正在识别建筑边界...")
            building_boundary, contour = find_building_boundary(self.floor_info)
            indoor_mask = None  # 初始化变量
            
            if building_boundary and contour is not None:
                # 创建室内掩码
                indoor_mask = create_indoor_mask(self.floor_info, contour)
                
                if indoor_mask is not None:
                    # 🆕 创建只显示室内区域的路径损耗图
                    indoor_pathloss_map = result['pathloss_map'].copy()
                    # 将室外区域设为NaN，这样在热力图中会显示为透明
                    indoor_pathloss_map[~indoor_mask] = np.nan
                    
                    print(f"✅ 成功创建室内区域掩码，室外区域将显示为透明")
                    
                    # 按照物理尺寸显示路径损耗热力图（只显示室内区域）
                    im = ax.imshow(indoor_pathloss_map, cmap='jet', vmin=0, vmax=120,
                                  extent=[x_min, x_max, y_min, y_max], origin='lower', aspect='equal')
                else:
                    print("⚠️ 无法创建室内掩码，使用传统方法")
                    # 如果无法创建室内掩码，使用原来的方法
                    im = ax.imshow(result['pathloss_map'], cmap='jet', vmin=0, vmax=120,
                                  extent=[x_min, x_max, y_min, y_max], origin='lower', aspect='equal')
            else:
                print("⚠️ 无法识别建筑边界，使用传统方法")
                # 如果无法识别建筑边界，使用原来的方法
                im = ax.imshow(result['pathloss_map'], cmap='jet', vmin=0, vmax=120,
                              extent=[x_min, x_max, y_min, y_max], origin='lower', aspect='equal')
            
            # 不显示坐标轴标签和标题
            # ax.set_xlabel('X坐标 (米)', fontsize=12)
            # ax.set_ylabel('Y坐标 (米)', fontsize=12)
            # ax.set_title(f'Path Loss Map with Building Structure - {result["coverage"]:.1f}% Coverage', fontsize=14, pad=20)
            
            # 叠加建筑平面图结构（按物理尺寸）
            if self.floor_info is not None:
                floor_plan = np.array(self.floor_info)
                colors = ['none', 'black', 'white', 'gray']  # 0: free, 1: wall, 2: window, 3: door
                
                # 计算每个像素对应的物理尺寸
                pixel_width = (x_max - x_min) / floor_plan.shape[1]
                pixel_height = (y_max - y_min) / floor_plan.shape[0]
                
                for i in range(floor_plan.shape[0]):
                    for j in range(floor_plan.shape[1]):
                        element_type = floor_plan[i, j]
                        if element_type > 0:
                            # 计算物理坐标
                            x_phys = x_min + j * pixel_width
                            y_phys = y_min + i * pixel_height
                            
                            rect = plt.Rectangle((x_phys, y_phys), pixel_width, pixel_height,
                                               facecolor=colors[element_type], 
                                               alpha=1.0,  # 完全不透明
                                               edgecolor='black' if element_type == 1 else 'none',
                                               linewidth=0.8)
                            ax.add_patch(rect)
            
            # 明确显示AP位置
            if result['ap_locations']:
                print(f"📍 正在标记 {len(result['ap_locations'])} 个AP位置...")
                for i, (x, y, z) in enumerate(result['ap_locations']):
                    # 使用星号符号标记AP位置，红色，白色边框确保可见性
                    ax.plot(x, y, '*', markersize=20, markeredgecolor='white', 
                           markeredgewidth=2, markerfacecolor='red', alpha=0.9, zorder=10)
            
            # 不显示colorbar
            # cbar = plt.colorbar(im, ax=ax)
            # cbar.set_label('Path Loss (dB)', fontsize=12)
            
            # 设置坐标轴范围为物理尺寸
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            
            # 不显示坐标轴刻度和网格线
            ax.set_xticks([])  # 不显示X轴刻度
            ax.set_yticks([])  # 不显示Y轴刻度
            # ax.grid(True, alpha=0.3)  # 不显示网格线
            
            plt.tight_layout()
            
            if save_plot:
                # 获取下一个序号（如果未提供）
                if sequence_num is None:
                    sequence_num = self._get_next_sequence_number()
                
                # 确保输出目录存在
                if not os.path.exists(output_dir):
                    os.makedirs(output_dir)
                
                # 保存PNG格式（热力图）
                heatmap_path = os.path.join(output_dir, f"{self.building_name}_heatmap_{sequence_num:03d}.png")
                plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
                print(f"   📊 热力图PNG已保存: {heatmap_path}")
            
            # plt.show()  # 注释掉，避免弹出图片窗口
            return True
            
        except Exception as e:
            print(f"❌ 生成热力图过程中出现错误: {str(e)}")
            return False
    
    def _overlay_building_structure(self):
        """在图上叠加显示建筑内部结构（墙壁、窗户、门等）"""
        try:
            # 获取建筑平面图信息
            floor_info = self.floor_info
            
            # 获取建筑边界信息
            x_min, x_max = self.building_details['X_min'], self.building_details['X_max']
            y_min, y_max = self.building_details['Y_min'], self.building_details['Y_max']
            
            # 计算网格分辨率
            resolution = self.building_details['Resolution']
            
            # 创建坐标网格
            x_coords = np.linspace(x_min, x_max, floor_info.shape[1])
            y_coords = np.linspace(y_min, y_max, floor_info.shape[0])
            
            # 绘制墙壁 (值为1)
            wall_mask = (floor_info == 1)
            if np.any(wall_mask):
                wall_y, wall_x = np.where(wall_mask)
                wall_x_real = x_coords[wall_x]
                wall_y_real = y_coords[wall_y]
                plt.scatter(wall_x_real, wall_y_real, c='black', s=1, alpha=0.7, label='墙壁')
            
            # 绘制窗户 (值为2)
            window_mask = (floor_info == 2)
            if np.any(window_mask):
                window_y, window_x = np.where(window_mask)
                window_x_real = x_coords[window_x]
                window_y_real = y_coords[window_y]
                plt.scatter(window_x_real, window_y_real, c='white', s=2, alpha=0.9, label='窗户', edgecolors='gray', linewidth=0.5)
            
            # 绘制门 (值为3)
            door_mask = (floor_info == 3)
            if np.any(door_mask):
                door_y, door_x = np.where(door_mask)
                door_x_real = x_coords[door_x]
                door_y_real = y_coords[door_y]
                plt.scatter(door_x_real, door_y_real, c='lightgray', s=3, alpha=0.9, label='门')
            
            # 添加图例
            plt.legend(loc='upper right', fontsize=8)
            
            print(f"🏗️ 建筑结构叠加完成:")
            print(f"   墙壁数量: {np.sum(wall_mask)} 个网格")
            print(f"   窗户数量: {np.sum(window_mask)} 个网格")
            print(f"   门数量: {np.sum(door_mask)} 个网格")
            
        except Exception as e:
            print(f"⚠️ 建筑结构叠加失败: {str(e)}")
    
    def validate_coordinates(self, ap_locations):
        """验证AP坐标是否在有效范围内"""
        valid_locations = []
        invalid_locations = []
        

        for i, loc in enumerate(ap_locations):
            x, y, z = loc[0], loc[1], loc[2]
            
            # 检查坐标范围
            if (self.building_details['X_min'] <= x <= self.building_details['X_max'] and
                self.building_details['Y_min'] <= y <= self.building_details['Y_max'] and
                0 <= z <= 5):  # Z高度限制在0-5米
                valid_locations.append(loc)
            else:
                invalid_locations.append((i+1, loc, "坐标超出建筑边界或高度不合理"))
        
        if invalid_locations:
            print(f"⚠️  发现 {len(invalid_locations)} 个无效坐标:")
            for idx, loc, reason in invalid_locations:
                print(f"   AP{idx}: {loc} - {reason}")
        
        if valid_locations:
            print(f"✅ 有效坐标: {len(valid_locations)} 个")
        
        return valid_locations, invalid_locations
    
    def _get_output_directory(self, output_dir=None):
        """获取输出目录，如果未指定则使用original dataset文件夹"""
        if output_dir is None:
            # 检查是否存在original dataset文件夹
            original_dataset_dir = "original dataset"
            if not os.path.exists(original_dataset_dir):
                os.makedirs(original_dataset_dir)
                print(f"📁 创建original dataset文件夹: {original_dataset_dir}")
            
            # 在original dataset文件夹下创建建筑子文件夹
            output_dir = os.path.join(original_dataset_dir, self.building_name)
        
        return output_dir
    
    def convert_with_pil(self, source_path, target_path, target_size):
        """使用PIL实现ImageMagick风格的转换"""
        
        print(f"=== 开始转换图像 ===")
        print(f"源文件: {source_path}")
        print(f"目标文件: {target_path}")
        print(f"目标尺寸: {target_size}x{target_size}")
        
        # 检查源文件是否存在
        if not os.path.exists(source_path):
            print(f"❌ 源文件不存在: {source_path}")
            return False
        
        # 创建目标目录
        target_dir = os.path.dirname(target_path)
        if target_dir:
            os.makedirs(target_dir, exist_ok=True)
        
        try:
            # 打开源图像
            with Image.open(source_path) as img:
                print(f"📊 原始图像尺寸: {img.size}")
                print(f"📊 原始图像模式: {img.mode}")
                
                # 转换为RGB模式（如果需要）
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # 计算缩放比例，保持宽高比
                width, height = img.size
                scale = min(target_size / width, target_size / height)
                
                # 计算缩放后的尺寸
                new_width = int(width * scale)
                new_height = int(height * scale)
                
                print(f"📐 缩放比例: {scale:.3f}")
                print(f"📐 缩放后尺寸: {new_width}x{new_height}")
                
                # 缩放图像，保持宽高比
                resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                # 创建目标尺寸的白色背景
                final_img = Image.new('RGB', (target_size, target_size), 'white')
                
                # 计算居中位置
                x_offset = (target_size - new_width) // 2
                y_offset = (target_size - new_height) // 2
                
                print(f"📐 居中位置: ({x_offset}, {y_offset})")
                
                # 将缩放后的图像粘贴到白色背景上
                final_img.paste(resized_img, (x_offset, y_offset))
                
                # 保存图像
                final_img.save(target_path)
                
                print(f"✅ 转换成功: {target_path}")
                print(f"📊 最终图像尺寸: {final_img.size}")
                
                return True
                
        except Exception as e:
            print(f"❌ 转换过程中出现错误: {e}")
            return False

def main():
    """主函数示例"""
    # ==================== 配置参数 ====================
    building_name = 'B30'  # 可以改为其他建筑名称
    threshold = 70  # 信号强度阈值（dB），越小越严格
    # ================================================
    
    # 测试选项：是否部署AP
    deploy_ap = True  # 设置为False来测试没有AP的情况
    
    if deploy_ap:
        # 自定义AP位置 - 你可以修改这些坐标
        # 注意：使用缩小后的物理尺寸进行坐标设置
        custom_ap_locations = [
            
        [54.48,-4.39,2.0],
        [8.33,-4.39,2.0],
        [25.53,-4.39,2.0],
        [25.53,-4.39,2.0],
        [74.48,-4.39,2.0],
            
            
        ]
    else:
        # 没有AP的情况
        custom_ap_locations = []
    
    print("🚀 自定义AP位置计算器启动")
    print("=" * 50)
    print(f"📋 当前配置:")
    print(f"   🏢 建筑名称: {building_name}")
    print(f"   📊 信号阈值: {threshold}dB")
    print("=" * 50)
    
    # 创建计算器实例
    calculator = CustomAPCalculator(building_name)
    
    if custom_ap_locations:
        # 有AP的情况：验证坐标
        valid_locations, invalid_locations = calculator.validate_coordinates(custom_ap_locations)
        
        if not valid_locations:
            print("❌ 没有有效的AP坐标，程序退出")
            return
        
        # 计算覆盖率
        result = calculator.calculate_coverage(valid_locations, threshold=threshold)
    else:
        # 没有AP的情况：直接生成建筑平面图
        print("📋 没有部署AP，将生成纯建筑平面图")
        result = calculator.calculate_coverage([], threshold=threshold)
    
    if result:
        # 获取序号（不保存数据文件）
        sequence_num = calculator._get_next_sequence_number()
        
        # 生成热力图
        print("\n🎨 正在生成热力图...")
        calculator.generate_heatmap(result, sequence_num=sequence_num)
        
        # 生成二值图
        print("\n🎨 正在生成二值图...")
        calculator.generate_binary_map(result, sequence_num=sequence_num, threshold=threshold)
        
        print(f"\n🎉 计算完成！最终覆盖率: {result['coverage']:.2f}%")
        print(f"📊 已生成热力图和二值图，请查看 original dataset/{building_name} 文件夹")
    else:
        print("❌ 计算失败")

if __name__ == "__main__":
    main()
