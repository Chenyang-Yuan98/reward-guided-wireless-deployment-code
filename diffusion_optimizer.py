#!/usr/bin/env python3
"""
纯 Diffusion Model（扩散模型）AP位置优化工具
在归一化的室内空间中寻找最高覆盖率的AP位置

核心Diffusion算法流程：
1. 在归一化的位置空间[0,1]×[0,1]中进行反向扩散过程
2. 从噪声开始，逐步去噪生成AP候选位置
3. 每个扩散步骤中采样多个候选位置，评估覆盖率
4. 使用加权组合选择最佳候选，更新扩散状态
5. 重复直到完成反向扩散过程

Usage:
    python building_analysis/diffusion_optimizer.py \
        --data_root building_analysis/datasets/B18 \
        --model_path building_analysis/models/coverage_regressor.pt \
        --n_particles 4 \
        --n_diffusion_steps 50
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
import json
from datetime import datetime
import time

# 添加当前目录到路径，确保可以导入同目录下的模块
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# 导入优化基础类（包含所有公共方法）
from optimization_base import OptimizationBase

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class DiffusionOptimizer:
    """
    Diffusion Model（扩散模型）优化器
    
    专门用于AP位置优化的扩散模型方法实现，基于反向扩散过程。
    """
    
    def __init__(self, model, indoor_space_df, building_name=None, device='cpu', threshold=70.0):
        """
        初始化Diffusion优化器
        
        Args:
            model: 训练好的覆盖率预测模型
            indoor_space_df: 室内空间数据DataFrame
            building_name: 建筑名称，如 'B1', 'B5' 等，用于加载建筑图像和生成热力图
            device: 计算设备
            threshold: 覆盖判定的信号强度阈值（dB），默认70.0
        """
        self.model = model
        self.indoor_space_df = indoor_space_df
        self.building_name = building_name
        self.device = device
        self.threshold = threshold
        
        # 从模型中获取 AP 维度信息（支持单 AP / 多 AP）
        self.ap_coord_dim = getattr(self.model, "ap_coord_dim", 2)
        if self.ap_coord_dim % 2 != 0:
            raise ValueError(f"模型的 ap_coord_dim 必须是 2 的倍数，当前为 {self.ap_coord_dim}")
        self.num_ap = self.ap_coord_dim // 2  # 1AP=1, 2AP=2, 3AP=3, ...
        
        # 准备室内空间数据
        self.indoor_coords = torch.tensor(
            indoor_space_df[['x_indoor_norm', 'y_indoor_norm']].values,
            dtype=torch.float32
        ).to(device)
        
        # 加载建筑图像和建筑详情（如果提供了building_name）
        self.building_image = None  # Flipped image (used for processing)
        self.building_image_original = None  # Original unflipped image (used for visualization)
        self.building_details = None
        if building_name:
            try:
                import sys
                import cv2
                current_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(current_dir)
                if project_root not in sys.path:
                    sys.path.insert(0, project_root)
                from utils.floor_plan_util import Building
                
                building = Building(building_name)
                # Flipped image (used for internal processing)
                self.building_image = building._get_building_image()
                # Original unflipped image (for final visualization)
                building_image_path = building.building_image_path
                self.building_image_original = cv2.imread(building_image_path, cv2.IMREAD_GRAYSCALE)
                # Map grayscale values to material properties
                if self.building_image_original is not None:
                    self.building_image_original = self.building_image_original.copy()
                    self.building_image_original[self.building_image_original == 50] = 1     # Walls
                    self.building_image_original[self.building_image_original == 200] = 2  # Windows
                    self.building_image_original[self.building_image_original == 254] = 3   # Doors
                
                self.building_details = building.building_details
                print(f"Building image loaded for {building_name} (flipped for processing, original for visualization)")
            except Exception as e:
                print(f"Warning: Failed to load building image for {building_name}: {e}")
        
        print(f"Diffusion optimizer initialized")
        print(f"Indoor space points: {len(self.indoor_coords)}")
        print(f"Normalized coordinate range: [0, 1] × [0, 1]")
        print(f"Diffusion will optimize deployment for {self.num_ap} AP(s) (ap_coord_dim={self.ap_coord_dim})")
        print(f"Coverage threshold: {self.threshold} dB")
    
    def predict_coverage(self, ap_coords: torch.Tensor) -> torch.Tensor:
        """
        预测AP位置的覆盖率
        
        Args:
            ap_coords: [N, D] AP归一化坐标（D = 2 * num_ap）
            
        Returns:
            coverage: [N, 1] 预测的覆盖率
        """
        self.model.eval()
        with torch.no_grad():
            batch_size = ap_coords.size(0)
            indoor_coords_batch = self.indoor_coords.unsqueeze(0).expand(batch_size, -1, -1)
            coverage = self.model(ap_coords, indoor_coords_batch)
            return coverage
    
    def initialize_particles(self, n_particles: int = 100, custom_positions: List[List[float]] = None) -> torch.Tensor:
        """
        初始化粒子位置，支持自定义初始位置
        
        Args:
            n_particles: 粒子数量
            custom_positions: 自定义初始位置列表，格式为[[x1,y1], [x2,y2], ...]，
                              坐标应为归一化坐标[0,1]×[0,1]。
                              - 单 AP（num_ap=1）：每个自定义点对应一个粒子
                              - 多 AP（num_ap>1）：前 num_ap 个点作为一个多 AP 部署的基准，
                                所有粒子以该部署为中心进行扩散
            
        Returns:
            particles: [N, D] 初始粒子位置（D = 2 * num_ap）
        """
        if custom_positions is not None and len(custom_positions) > 0:
            custom_positions = np.array(custom_positions, dtype=np.float32)
            if np.any(custom_positions < 0) or np.any(custom_positions > 1):
                raise ValueError("自定义位置坐标必须在[0,1]范围内")
            
            if self.num_ap == 1:
                # 单 AP：保持原有逻辑
                if len(custom_positions) < n_particles:
                    remaining = n_particles - len(custom_positions)
                    random_particles = self._get_random_indoor_particles(remaining)
                    particles = torch.cat([
                        torch.tensor(custom_positions, dtype=torch.float32, device=self.device),
                        random_particles
                    ], dim=0)
                    print(f"使用 {len(custom_positions)} 个自定义位置 + {remaining} 个随机位置")
                else:
                    particles = torch.tensor(
                        custom_positions[:n_particles],
                        dtype=torch.float32,
                        device=self.device
                    )
                    print(f"使用 {n_particles} 个自定义位置")
            else:
                # 多 AP：使用前 num_ap 个点作为一个部署基准，其余粒子从该部署出发扩散
                if len(custom_positions) < self.num_ap:
                    raise ValueError(
                        f"多 AP 模式下，自定义位置数量至少需要 {self.num_ap} 个，当前为 {len(custom_positions)}"
                    )
                base_ap_coords = custom_positions[: self.num_ap]  # [num_ap, 2]
                base_vec = base_ap_coords.reshape(-1)  # [2 * num_ap]
                particles_np = np.tile(base_vec[None, :], (n_particles, 1))  # [N, 2*num_ap]
                particles = torch.tensor(
                    particles_np, dtype=torch.float32, device=self.device
                )
                print(
                    f"多 AP 模式：使用首 {self.num_ap} 个自定义位置作为基准部署，共 {n_particles} 个粒子"
                )
        else:
            particles = self._get_random_indoor_particles(n_particles)
            if self.num_ap == 1:
                print(f"从室内空间随机选择 {n_particles} 个粒子")
            else:
                print(f"从室内空间随机选择 {n_particles} 个粒子（每个粒子包含 {self.num_ap} 个 AP）")
        
        return particles
    
    def _get_random_indoor_particles(self, n_particles: int) -> torch.Tensor:
        """
        从室内空间随机选择粒子位置
        
        单 AP：每个粒子对应一个点 [x,y]
        多 AP：每个粒子对应一个多 AP 部署 [x1,y1,x2,y2,...]
        """
        indoor_coords = self.indoor_coords.cpu().numpy()
        n_indoor_points = len(indoor_coords)
        
        if self.num_ap == 1:
            # 单 AP：与原逻辑一致
            if n_particles > n_indoor_points:
                indices = np.random.choice(n_indoor_points, n_particles, replace=True)
            else:
                indices = np.random.choice(n_indoor_points, n_particles, replace=False)
            particles = torch.tensor(
                indoor_coords[indices], dtype=torch.float32, device=self.device
            )
        else:
            # 多 AP：每个粒子需要 num_ap 个点
            particles_list = []
            for _ in range(n_particles):
                if self.num_ap > n_indoor_points:
                    idx = np.random.choice(n_indoor_points, self.num_ap, replace=True)
                else:
                    idx = np.random.choice(n_indoor_points, self.num_ap, replace=False)
                coords = indoor_coords[idx].reshape(-1)  # [2*num_ap]
                particles_list.append(coords)
            particles = torch.tensor(
                np.stack(particles_list), dtype=torch.float32, device=self.device
            )
        return particles
    
    def _validate_particle_in_indoor_space(self, particle: torch.Tensor, tolerance: float = 0.01) -> bool:
        """
        验证粒子是否在室内空间内
        
        多 AP 时要求每个 AP 到最近室内点的最小距离都不超过给定容差。
        """
        indoor_coords = self.indoor_coords.cpu().numpy()
        particle_np = particle.detach().cpu().numpy()
        coords = particle_np.reshape(self.num_ap, 2)
        max_min_dist = 0.0
        for j in range(self.num_ap):
            pt = coords[j]
            distances = np.sqrt(np.sum((indoor_coords - pt) ** 2, axis=1))
            min_distance = np.min(distances)
            if min_distance > max_min_dist:
                max_min_dist = min_distance
        return max_min_dist <= tolerance
    
    def optimize(self, n_particles: int = 100, n_diffusion_steps: int = 50,
                 num_samples_per_step: int = 50, temperature: float = 1.0,
                 custom_positions: List[List[float]] = None,
                 beta0: float = 1e-4, betaT: float = 2e-2,
                 constraint_penalty: float = 10.0,
                 target_coverage: Optional[float] = None,
                 pred_target_coverage: Optional[float] = None) -> Dict:
        """
        使用扩散模型（Diffusion Model）优化AP位置
        
        核心思想（从扩散控制模型适配）：
        1. 在归一化的位置空间[0,1]×[0,1]中进行反向扩散过程
        2. 从噪声开始，逐步去噪生成AP候选位置
        3. 每个扩散步骤中采样多个候选位置，评估覆盖率
        4. 使用加权组合选择最佳候选，更新扩散状态
        5. 重复直到完成反向扩散过程
        
        Args:
            n_particles: 粒子数量（用于初始化多个候选位置）
            n_diffusion_steps: 扩散步数（反向扩散迭代次数）
            num_samples_per_step: 每个扩散步骤中采样的候选位置数量
            temperature: 温度参数，控制权重的软化程度
            custom_positions: 自定义初始位置列表
            beta0: 扩散噪声调度起始值
            betaT: 扩散噪声调度终止值
            constraint_penalty: 约束违反惩罚权重
            target_coverage: 目标覆盖率（可选），达到此值后提前结束优化
            
        Returns:
            results: 优化结果字典，包含优化时间信息
        """
        # 记录优化开始时间
        start_time = time.time()
        
        print(f"\n=== 开始扩散模型优化 ===")
        print(f"粒子数量: {n_particles}")
        print(f"扩散步数: {n_diffusion_steps}")
        print(f"每步采样数: {num_samples_per_step}")
        print(f"温度参数: {temperature}")
        print(f"约束惩罚权重: {constraint_penalty}")
        if target_coverage is not None:
            print(f"真实覆盖率目标 (raytracer): {target_coverage:.4f} (达到此值将提前结束)")
        if pred_target_coverage is not None:
            print(f"预测覆盖率目标 (模型输出): {pred_target_coverage:.4f} (达到此值将提前结束)")
        
        # 初始化粒子位置（直接在[0,1]空间进行扩散，无需转换）
        particles_norm = self.initialize_particles(n_particles, custom_positions)
        initial_particles = particles_norm.clone()
        
        # 直接在[0,1]空间进行扩散（无需额外的归一化/反归一化）
        Y_current = particles_norm.clone()  # [N, 2]，直接在[0,1]空间
        
        # 扩散参数设置
        betas = torch.linspace(beta0, betaT, n_diffusion_steps, device=self.device)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)  # 累积乘积
        sigmas = torch.sqrt(1.0 - alphas_bar)  # 噪声标准差
        
        # 使用公共方法初始化历史记录和最佳结果跟踪
        history = OptimizationBase.initialize_optimization_history()
        best_coverage, best_position, _ = OptimizationBase.initialize_best_tracking()
        # 使用真实射线追踪（raytracer）计算得到的最佳覆盖率（单位：0~1）
        best_ray_coverage = None
        raytracer_convergence_iteration: Optional[int] = None
        pred_target_convergence_iteration: Optional[int] = None
        
        # 记录初始状态（iteration 0）：用户设置的起始点
        initial_coverage_values = self.predict_coverage(particles_norm).squeeze()
        initial_mean_coverage = float(initial_coverage_values.mean().item())
        initial_std_coverage = float(initial_coverage_values.std().item())
        initial_max_coverage = float(initial_coverage_values.max().item())
        initial_max_idx = int(initial_coverage_values.argmax().item())
        initial_best_pos = particles_norm[initial_max_idx].cpu().numpy()
        
        # 更新初始最佳结果
        best_coverage, best_position, _ = OptimizationBase.update_best_result(
            particles_norm, initial_max_coverage, initial_best_pos, initial_max_idx,
            best_coverage, best_position, self._validate_particle_in_indoor_space, -1
        )
        
        # 记录初始状态到历史（iteration 0）
        initial_weights = np.ones(particles_norm.shape[0]) / particles_norm.shape[0]  # 均匀权重
        OptimizationBase.record_iteration_history(
            history, 0, initial_max_coverage, initial_mean_coverage, initial_std_coverage,
            initial_best_pos, particles_norm, initial_weights, best_position, best_coverage
        )
        
        print(f"初始状态 (iteration 0): 预测最佳覆盖率={initial_max_coverage:.4f}, "
              f"平均覆盖率={initial_mean_coverage:.4f}, 标准差={initial_std_coverage:.4f}")
        
        # 反向扩散过程
        for i in range(n_diffusion_steps - 1, 0, -1):
            # 记录本步开始时间，用于统计单步耗时
            step_start_time = time.time()

            # 当前扩散状态（在[0,1]空间）
            Yi = Y_current * torch.sqrt(alphas_bar[i])
            
            # 生成候选位置（直接在[0,1]空间中）
            # 为每个粒子生成多个候选样本
            batch_size = Y_current.shape[0]
            D = self.ap_coord_dim
            eps = torch.randn(batch_size, num_samples_per_step, D, device=self.device)
            # 注意：sigmas需要适当缩放，因为我们在[0,1]空间而不是[-1,1]
            # 将噪声标准差缩放到[0,1]空间的合理范围（约0.5倍，因为[0,1]范围是[-1,1]的一半）
            scaled_sigmas = sigmas[i] * 0.5  # 缩放因子，使噪声适合[0,1]空间
            Y0s = eps * scaled_sigmas + Y_current.unsqueeze(1).expand(-1, num_samples_per_step, -1)
            Y0s = torch.clamp(Y0s, 0.0, 1.0)  # 限制在[0,1]范围内
            
            # 展平所有候选位置进行评估（已经在[0,1]空间，无需转换）
            Y0s_flat = Y0s.reshape(-1, D)  # [N * num_samples, D]
            
            # 预测覆盖率（批量评估）
            coverage_flat = self.predict_coverage(Y0s_flat).squeeze()  # [N * num_samples]
            coverage = coverage_flat.reshape(batch_size, num_samples_per_step)  # [N, num_samples]
            
            # 评估约束违反（室内空间约束）
            violations = torch.zeros(batch_size, num_samples_per_step, device=self.device)
            for b in range(batch_size):
                for s in range(num_samples_per_step):
                    pos_01 = Y0s_flat[b * num_samples_per_step + s]  # [D]
                    pos_tensor = pos_01.unsqueeze(0)
                    
                    # 检查是否在室内空间内
                    if not self._validate_particle_in_indoor_space(pos_tensor):
                        # 多 AP：对每个 AP 计算到室内空间的最小距离，取最大值作为违反程度
                        indoor_coords = self.indoor_coords.cpu().numpy()
                        particle_vec = pos_01.detach().cpu().numpy()
                        coords = particle_vec.reshape(self.num_ap, 2)
                        max_min_dist = 0.0
                        for j in range(self.num_ap):
                            pt = coords[j]
                            distances = np.sqrt(np.sum((indoor_coords - pt) ** 2, axis=1))
                            min_distance = float(np.min(distances))
                            if min_distance > max_min_dist:
                                max_min_dist = min_distance
                        # 转成纯 Python float 再赋值，避免 numpy.float32 与 CUDA Tensor 的类型冲突
                        violations[b, s] = float(max_min_dist ** 2)  # 使用平方最远最小距离作为惩罚
            
            # 计算成本（负覆盖率 + 约束惩罚）
            # 注意：我们最大化覆盖率，所以用负覆盖率
            coverage_costs = -coverage  # 负覆盖率（越小越好）
            combined_costs = coverage_costs + constraint_penalty * violations
            
            # 计算权重（使用softmax，成本越小权重越大）
            logits = -combined_costs / temperature
            weights = torch.nn.functional.softmax(logits, dim=1)  # [N, num_samples]
            
            # 加权组合更新每个粒子的位置（已经在[0,1]空间）
            Y_updated = torch.sum(weights.unsqueeze(2) * Y0s, dim=1)  # [N, 2]
            
            # 计算score函数（扩散模型的去噪步骤）
            score = 1.0 / (1.0 - alphas_bar[i]) * (-Yi + torch.sqrt(alphas_bar[i]) * Y_updated)
            
            # 更新扩散状态（反向扩散步骤）
            Y_im1 = 1.0 / torch.sqrt(alphas[i]) * (Yi + (1.0 - alphas_bar[i]) * score)
            
            if i > 1:
                Y_current = Y_im1 / torch.sqrt(alphas_bar[i-1])
            else:
                Y_current = Y_im1
            
            # 已经在[0,1]空间，直接使用（无需转换）
            particles_current_01 = Y_current
            
            # 确保所有粒子都在[0,1]范围内
            particles_current_01 = torch.clamp(particles_current_01, 0.0, 1.0)
            
            # 强制确保所有粒子都在室内空间内（针对每个 AP 单独投影）
            indoor_coords = self.indoor_coords.cpu().numpy()
            validation_tolerance = 0.01
            particles_np = particles_current_01.cpu().numpy()
            for p in range(len(particles_np)):
                particles_np[p] = self._project_particle_to_indoor_space(
                    particles_np[p], tolerance=validation_tolerance, indoor_coords=indoor_coords
                )
            particles_current_01 = torch.tensor(
                particles_np, dtype=torch.float32, device=self.device
            )
            
            # 更新Y_current（已经在[0,1]空间，直接使用）
            Y_current = particles_current_01
            
            # 使用公共方法计算统计信息
            coverage_values = self.predict_coverage(particles_current_01).squeeze()
            mean_coverage, std_coverage, max_coverage, max_idx, best_pos = \
                OptimizationBase.compute_iteration_statistics(particles_current_01, coverage_values)
            
            # 使用公共方法更新最佳结果（基于模型预测的覆盖率）
            iteration_num = n_diffusion_steps - i
            best_coverage, best_position, _ = OptimizationBase.update_best_result(
                particles_current_01, max_coverage, best_pos, max_idx, best_coverage, best_position,
                self._validate_particle_in_indoor_space, iteration_num - 1  # 转换为从0开始的索引
            )

            # 使用 raytracer 计算当前这一步"模型预测覆盖率最高的部署方案"的真实覆盖率，
            # 注意这里用的是本步扩散的 best_pos（而不是跨步的全局 best_position）
            target_reached = False          # 真实覆盖率目标是否达成
            pred_target_reached = False     # 预测覆盖率目标是否达成
            raytracer_coverage = None
            if target_coverage is not None and best_pos is not None:
                raytracer_coverage = self._evaluate_with_raytracer(best_pos, threshold=self.threshold)
                if 'raytracer_coverage' not in history:
                    history['raytracer_coverage'] = []
                history['raytracer_coverage'].append(raytracer_coverage)
                if raytracer_coverage is not None:
                    if best_ray_coverage is None or raytracer_coverage > best_ray_coverage:
                        best_ray_coverage = raytracer_coverage
                    if raytracer_coverage >= target_coverage:
                        target_reached = True
                        if raytracer_convergence_iteration is None:
                            raytracer_convergence_iteration = iteration_num

            # 基于模型预测覆盖率的提前结束条件（不依赖 raytracer）
            if pred_target_coverage is not None:
                if max_coverage >= pred_target_coverage:
                    pred_target_reached = True
                    if pred_target_convergence_iteration is None:
                        pred_target_convergence_iteration = iteration_num
            
            # 使用平均权重作为记录（Diffusion特有）
            mean_weights = weights.mean(dim=1).cpu().numpy()  # [N]
            
            # 使用公共方法记录历史（注意：diffusion的iteration_num从1开始，需要转换为从0开始）
            OptimizationBase.record_iteration_history(
                history, iteration_num - 1, max_coverage, mean_coverage, std_coverage,
                best_pos, particles_current_01, mean_weights, best_position, best_coverage
            )

            # 计算本步耗时
            step_duration = time.time() - step_start_time

            # 构造当前步对应的 AP 部署方案（归一化坐标，便于查看）
            ap_scheme_norm = None
            if best_pos is not None:
                try:
                    pos_arr = np.array(best_pos, dtype=float)
                    pos_arr = pos_arr.reshape(self.num_ap, 2)
                    ap_scheme_norm = pos_arr.round(4).tolist()
                except Exception:
                    pass

            # 打印精简且信息集中的单行日志
            log_msg = (
                f"扩散步骤 {iteration_num:3d}/{n_diffusion_steps}: "
                f"预测最佳覆盖率={max_coverage:.4f}, "
                f"平均覆盖率={mean_coverage:.4f}, "
                f"标准差={std_coverage:.4f}"
            )
            if raytracer_coverage is not None:
                log_msg += f", 真实覆盖率={raytracer_coverage:.4f}"
            log_msg += f", 本步耗时={step_duration:.2f}秒"
            if ap_scheme_norm is not None:
                log_msg += f", AP方案(归一化)={ap_scheme_norm}"
            print(log_msg)

            # 如果在 raytracer 真实覆盖率意义下达到目标覆盖率，提前结束
            # 如果任一目标达成，则提前结束
            if target_reached or pred_target_reached:
                print(
                    f"在第 {iteration_num} 步扩散过程中，"
                    f"{'真实覆盖率' if target_reached else '预测覆盖率'} 首次达到或超过目标值，提前结束优化"
                )
                break
        
        # 计算优化总时间
        end_time = time.time()
        optimization_time = end_time - start_time
        
        # 最终结果（已经在[0,1]空间）
        final_particles_01 = torch.clamp(Y_current, 0.0, 1.0)
        
        # 最终验证和修正（针对每个 AP 单独投影）
        indoor_coords = self.indoor_coords.cpu().numpy()
        validation_tolerance = 0.01
        particles_np = final_particles_01.cpu().numpy()
        for p in range(len(particles_np)):
            particles_np[p] = self._project_particle_to_indoor_space(
                particles_np[p], tolerance=validation_tolerance, indoor_coords=indoor_coords
            )
        final_particles_01 = torch.tensor(
            particles_np, dtype=torch.float32, device=self.device
        )
        
        # 在循环结束后，对最终的全局 best_position 进行一次 raytracer 评估
        # 确保 best_ray_coverage 是最新的（即使提前结束）
        if target_coverage is not None and best_position is not None:
            final_ray_coverage = self._evaluate_with_raytracer(best_position, threshold=self.threshold)
            if final_ray_coverage is not None:
                if best_ray_coverage is None or final_ray_coverage > best_ray_coverage:
                    best_ray_coverage = final_ray_coverage
        
        # 使用公共方法构建最终结果
        # 这里将 "converged" 定义为：优先在真实 raytracer 覆盖率意义下达到了目标覆盖率；
        # 如果未设置真实覆盖率目标，则退化为是否达到了预测覆盖率目标。
        converged = False
        if target_coverage is not None:
            converged = best_ray_coverage is not None and best_ray_coverage >= target_coverage
        elif pred_target_coverage is not None:
            converged = best_coverage >= pred_target_coverage
        results = OptimizationBase.build_final_results(
            final_particles_01, initial_particles, history, n_diffusion_steps - 1, converged,
            self.predict_coverage, best_position, best_coverage
        )
        
        # 添加优化时间信息
        results['optimization_time_seconds'] = optimization_time
        results['optimization_time_formatted'] = f"{int(optimization_time // 60)}分{int(optimization_time % 60)}秒"
        results['target_coverage'] = target_coverage
        results['pred_target_coverage'] = pred_target_coverage
        # 记录 raytracer 真实覆盖率相关信息
        results['raytracer_best_coverage'] = best_ray_coverage
        results['target_reached'] = (
            target_coverage is not None and best_ray_coverage is not None and best_ray_coverage >= target_coverage
        ) if target_coverage is not None else False
        
        # Diffusion 方法的 convergence_iteration：
        # - 如果设置了真实覆盖率目标：使用 raytracer 达到目标覆盖率的步数（如果有）
        # - 否则如果只设置了预测覆盖率目标：使用预测覆盖率达到目标的步数
        if target_coverage is not None:
            results['optimization_summary']['convergence_iteration'] = raytracer_convergence_iteration
        elif pred_target_coverage is not None:
            results['optimization_summary']['convergence_iteration'] = pred_target_convergence_iteration
        
        # 使用公共方法打印完成信息
        OptimizationBase.print_completion_message(
            "扩散模型优化", results['best_position'], results['best_coverage'],
            n_diffusion_steps - 1, converged
        )
        
        # 打印优化时间和目标覆盖率信息
        print(f"优化总时间: {results['optimization_time_formatted']} ({optimization_time:.2f}秒)")
        print(f"Diffusion steps: {n_diffusion_steps - 1}")
        if target_coverage is not None:
            if results['target_reached']:
                print(f"✅ 成功达到目标覆盖率 {target_coverage:.4f}")
            else:
                print(f"⚠️  未达到目标覆盖率 {target_coverage:.4f}，当前最佳: {best_coverage:.4f}")
        
        return results
    
    # ========== 坐标转换 & 真实覆盖率评估方法 ==========
    
    def _normalize_to_physical_coords(self, norm_coords):
        """转换单个 AP 的归一化坐标到物理坐标（norm_coords 形状为 [2]）"""
        if self.building_details is None:
            return None
        indoor_physical_coords = []
        for _, row in self.indoor_space_df.iterrows():
            indoor_physical_coords.append([row['X_physical'], row['Y_physical']])
        indoor_physical_coords = np.array(indoor_physical_coords)
        x_min, x_max = indoor_physical_coords[:, 0].min(), indoor_physical_coords[:, 0].max()
        y_min, y_max = indoor_physical_coords[:, 1].min(), indoor_physical_coords[:, 1].max()
        x_physical = norm_coords[0] * (x_max - x_min) + x_min
        y_physical = norm_coords[1] * (y_max - y_min) + y_min
        return np.array([x_physical, y_physical])

    def _evaluate_with_raytracer(self, best_position_norm, threshold: float = None):
        """
        使用 CustomAPCalculator / raytracer 对当前"全局最佳"部署方案计算真实覆盖率。
        
        Args:
            best_position_norm: 当前全局最佳部署的归一化坐标（形状 [2*num_ap]）
            threshold: 覆盖判定的信号强度阈值（dB），如果为None则使用实例变量self.threshold
        
        Returns:
            coverage_rate: 真实覆盖率（0~1），如果评估失败则返回 None
        """
        if threshold is None:
            threshold = self.threshold
        if best_position_norm is None:
            return None
        if self.building_name is None or self.building_details is None:
            print("Warning: 无法进行 raytracer 评估（缺少 building_name 或 building_details）")
            return None
        try:
            import sys
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(current_dir)
            if project_root not in sys.path:
                sys.path.insert(0, project_root)
            if current_dir not in sys.path:
                sys.path.insert(0, current_dir)
            from custom_ap_calculator import CustomAPCalculator

            # 将归一化坐标拆成多个 AP 的 [x, y]
            pos_array = np.array(best_position_norm, dtype=np.float32)
            try:
                pos_array = pos_array.reshape(self.num_ap, 2)
            except Exception:
                pos_array = pos_array.reshape(-1, 2)

            physical_list = []
            for k in range(pos_array.shape[0]):
                phys = self._normalize_to_physical_coords(pos_array[k])
                if phys is not None:
                    physical_list.append([float(phys[0]), float(phys[1])])
            if len(physical_list) == 0:
                print("Warning: 无法将归一化坐标转换为物理坐标，跳过 raytracer 评估")
                return None

            # 创建 / 复用 CustomAPCalculator 实例
            if not hasattr(self, "_raytracer_calculator") or self._raytracer_calculator is None:
                self._raytracer_calculator = CustomAPCalculator(self.building_name)
            calc = self._raytracer_calculator

            # 构造 AP 位置（加上高度 Z=2.0m）
            ap_locations = [[x, y, 2.0] for (x, y) in physical_list]
            result = calc.calculate_coverage(ap_locations, threshold=threshold)
            if result is None:
                return None
            coverage_percent = result.get('coverage', None)
            if coverage_percent is None:
                return None
            # custom_ap_calculator 返回的是百分比（0~100），这里统一转换为 0~1
            coverage_rate = float(coverage_percent) / 100.0
            return coverage_rate
        except Exception as e:
            print(f"Warning: raytracer 真实覆盖率评估失败: {e}")
            return None

    def _project_particle_to_indoor_space(
        self, particle_vec: np.ndarray, tolerance: float, indoor_coords: np.ndarray
    ) -> np.ndarray:
        """
        将一个粒子（可能包含多个 AP）投影到最近的室内空间点集上（如果超出容差）。
        
        Args:
            particle_vec: [2*num_ap] 的扁平坐标向量
            tolerance: 允许的最大距离
            indoor_coords: [M, 2] 室内空间点坐标（归一化）
        """
        coords = particle_vec.reshape(self.num_ap, 2)  # [K,2]
        for j in range(self.num_ap):
            pt = coords[j]
            distances = np.sqrt(np.sum((indoor_coords - pt) ** 2, axis=1))
            closest_idx = np.argmin(distances)
            if distances[closest_idx] > tolerance:
                coords[j] = indoor_coords[closest_idx]
        return coords.reshape(-1)
    
    def _physical_to_pixel_coords(self, physical_coords, use_original_image=False):
        """转换物理坐标到像素坐标"""
        if self.building_details is None:
            return None
        x_min = self.building_details['X_min']
        y_min = self.building_details['Y_min']
        resolution = self.building_details['Resolution']
        x_pixel = int((physical_coords[0] - x_min) / resolution)
        y_pixel_flipped = int((physical_coords[1] - y_min) / resolution)
        if use_original_image and self.building_image_original is not None:
            H = self.building_image_original.shape[0]
            y_pixel = H - 1 - y_pixel_flipped
            return np.array([x_pixel, y_pixel])
        else:
            return np.array([x_pixel, y_pixel_flipped])
    
    # ========== 可视化方法 ==========
    
    def visualize_optimization(self, results: Dict, save_path: str = None):
        """可视化优化过程

        目前按照你的需求，只实际生成 Figure 11
        `*_11_building_floor_plan_trajectory.png` 这一张建筑平面图+轨迹图，
        其它图的绘制逻辑保留在代码里但不再执行。
        """
        history = results['history']
        best_positions = np.array(history['best_positions'])  # [T, D]，D=2*num_ap 或 2
        global_best_positions = np.array(history['global_best_positions'])

        # 提取保存路径信息
        save_dir = None
        save_prefix = None
        if save_path:
            save_dir = os.path.dirname(save_path) if os.path.dirname(save_path) else '.'
            base_name = os.path.basename(save_path)
            save_prefix = os.path.splitext(base_name)[0]

        # 仅绘制 11. Building floor plan with optimization trajectory
        if self.building_image is not None and self.building_details is not None:
            self._plot_building_floor_plan_with_trajectory(
                best_positions, global_best_positions, results, save_dir, save_prefix
            )

        if save_prefix and save_dir:
            print(f"\nFigure 11 saved to: {save_dir}")

        # 下方是原本会绘制 2/3/4 以及 original dataset 风格图片的代码，
        # 为了减少生成图片数量与运行时间，现阶段不再执行，仅作参考保留。
    
    def _plot_building_floor_plan_with_trajectory(self, best_positions, global_best_positions, 
                                                  results, save_dir, save_prefix):
        """绘制建筑平面图与优化轨迹"""
        try:
            fig, ax = plt.subplots(figsize=(14, 12))
            x_min = self.building_details['X_min']
            x_max = self.building_details['X_max']
            y_min = self.building_details['Y_min']
            y_max = self.building_details['Y_max']
            
            if self.building_image_original is None:
                building_img = self.building_image.copy() if self.building_image is not None else None
            else:
                building_img = self.building_image_original.copy()
            
            if building_img is None:
                print("Warning: Building image not available")
                return
            
            H, W = building_img.shape
            # 与 custom_ap_calculator.py 的风格统一，且“室外区域保持白色”：
            # - 室外：白色（不涂灰）
            # - 室内自由空间：浅灰
            # - 墙：黑色
            # - 窗：亮蓝 #00BFFF
            # - 门：橙色 #FF8C00
            #
            # 注意：很多 building 图里 “室外背景” 的像素值也可能是 0，
            # 所以不能简单地把 building_img==0 全部涂灰，需要 indoor_mask。
            indoor_mask = None
            try:
                import sys
                current_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(current_dir)
                if project_root not in sys.path:
                    sys.path.insert(0, project_root)
                from utils.pathloss_to_llm_coverter import find_building_boundary, create_indoor_mask

                building_boundary, contour = find_building_boundary(building_img)
                if building_boundary and contour is not None:
                    indoor_mask = create_indoor_mask(building_img, contour)
            except Exception:
                indoor_mask = None

            # 先铺白底（室外默认白色）
            colored_img = np.full((H, W, 3), 255, dtype=np.uint8)

            # 室内自由空间上色（只有在 indoor_mask 有效时才这么做）
            if indoor_mask is not None:
                colored_img[(building_img == 0) & (indoor_mask.astype(bool))] = [160, 160, 160]
            else:
                # 回退：如果无法获得 indoor_mask，则保持原策略（可能会把室外也涂灰）
                colored_img[building_img == 0] = [160, 160, 160]

            # Walls / Windows / Doors
            colored_img[building_img == 1] = [0, 0, 0]
            colored_img[building_img == 2] = [0, 191, 255]   # #00BFFF
            colored_img[building_img == 3] = [255, 140, 0]   # #FF8C00
            colored_img_flipped = np.flipud(colored_img)
            
            # 室外背景保持白色
            ax.set_facecolor('white')
            ax.imshow(
                colored_img_flipped,
                origin='lower',
                extent=[x_min, x_max, y_min, y_max],
                alpha=1.0,
                aspect='equal'
            )
            
            # 将 best_positions 视为 [T, 2*num_ap]，为每轮迭代的每个 AP 画点（颜色随迭代变化）
            best_positions = np.array(best_positions)
            if best_positions.ndim == 2 and best_positions.shape[1] == 2 * getattr(self, "num_ap", 1):
                T = best_positions.shape[0]
                best_positions_reshaped = best_positions.reshape(T, self.num_ap, 2)

                cmap = plt.cm.get_cmap('coolwarm')
                norm_iter = plt.Normalize(vmin=0, vmax=T - 1)

                xs_all, ys_all, colors_all = [], [], []
                for t in range(T):
                    color = cmap(norm_iter(t))
                    for k in range(self.num_ap):
                        phys = self._normalize_to_physical_coords(best_positions_reshaped[t, k])
                        if phys is None:
                            continue
                        X_phys, Y_phys = phys[0], phys[1]
                        if x_min <= X_phys <= x_max and y_min <= Y_phys <= y_max:
                            xs_all.append(X_phys)
                            ys_all.append(Y_phys)
                            colors_all.append(color)

                if len(xs_all) > 0:
                    scatter = ax.scatter(
                        xs_all, ys_all,
                        c=colors_all,
                        s=80,
                        alpha=0.85,
                        edgecolors='black',
                        linewidths=1.0,
                        zorder=5,
                        label='Best APs per Iteration',
                    )
                    # 标记最终迭代的所有 AP 位置为红色星标
                    final_norm = best_positions_reshaped[-1]  # [num_ap, 2]
                    for k in range(self.num_ap):
                        phys = self._normalize_to_physical_coords(final_norm[k])
                        if phys is None:
                            continue
                        X_phys, Y_phys = phys[0], phys[1]
                        if x_min <= X_phys <= x_max and y_min <= Y_phys <= y_max:
                            ax.scatter(
                                X_phys, Y_phys,
                                c='#d62728',
                                s=260,
                                marker='*',
                                edgecolors='white',
                                linewidths=2,
                                zorder=6,
                            )
                    plt.colorbar(scatter, ax=ax, label='Iteration')
            
            ax.set_xlabel('X (m)', fontsize=12)
            ax.set_ylabel('Y (m)', fontsize=12)
            ax.set_title(f'{self.building_name} - Building Floor Plan with Optimization Trajectory (Original Map)', 
                        fontsize=14, fontweight='bold')
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            if save_prefix:
                save_file = os.path.join(save_dir, f'{save_prefix}_11_building_floor_plan_trajectory.png')
                plt.savefig(save_file, dpi=300, bbox_inches='tight')
                print(f"Figure 11 saved: {save_file}")
            plt.close()
        except Exception as e:
            print(f"Warning: Failed to plot building floor plan: {e}")
    
    def _create_original_dataset_images_via_custom_calc(self, physical_coords, save_dir, save_prefix, tag='first', threshold=None):
        """使用 custom_ap_calculator 生成热力图与二值图，直接保存到实验目录"""
        if threshold is None:
            threshold = self.threshold
        try:
            import sys
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(current_dir)
            if project_root not in sys.path:
                sys.path.insert(0, project_root)
            if current_dir not in sys.path:
                sys.path.insert(0, current_dir)
            from custom_ap_calculator import CustomAPCalculator
            
            # 支持多 AP：physical_coords 可以是单个 [x, y]，也可以是 [[x1, y1], [x2, y2], ...]
            if isinstance(physical_coords, np.ndarray):
                physical_coords_list = np.asarray(physical_coords).reshape(-1, 2).tolist()
            elif isinstance(physical_coords, (list, tuple)) and len(physical_coords) > 0 and isinstance(physical_coords[0], (list, tuple, np.ndarray)):
                # 已经是列表形式 [[x1, y1], [x2, y2], ...]
                physical_coords_list = [list(map(float, pc[:2])) for pc in physical_coords]
            else:
                # 单个点 [x, y]
                physical_coords_list = [list(map(float, physical_coords[:2]))]

            calc = CustomAPCalculator(self.building_name)
            ap_locations = [[x, y, 2.0] for (x, y) in physical_coords_list]
            result = calc.calculate_coverage(ap_locations, threshold=threshold)
            seq = 1
            calc.generate_heatmap(result, sequence_num=seq, output_dir=save_dir)
            calc.generate_binary_map(result, sequence_num=seq, threshold=threshold, output_dir=save_dir)
            
            heat_src = os.path.join(save_dir, f"{self.building_name}_heatmap_{seq:03d}.png")
            bin_src = os.path.join(save_dir, f"{self.building_name}_binary_{seq:03d}.png")
            heat_dst = os.path.join(save_dir, f"{save_prefix}_{tag}_original_heatmap.png")
            bin_dst = os.path.join(save_dir, f"{save_prefix}_{tag}_original_binary.png")
            
            if os.path.exists(heat_src):
                if os.path.exists(heat_dst):
                    os.remove(heat_dst)
                os.rename(heat_src, heat_dst)
                print(f"Saved original-style heatmap: {heat_dst}")
            if os.path.exists(bin_src):
                if os.path.exists(bin_dst):
                    os.remove(bin_dst)
                os.rename(bin_src, bin_dst)
                print(f"Saved original-style binary: {bin_dst}")
        except Exception as e:
            print(f"Warning: custom_ap_calculator 生成原图风格图片失败: {e}")
    
    def plot_iteration_best_trajectory(self, results: Dict, save_path: str = None):
        """绘制每轮迭代最佳部署轨迹（支持多 AP，用颜色表示迭代进度）"""
        history = results['history']
        best_positions = np.array(history['best_positions'])  # [T, 2*num_ap] 或 [T, 2]
        best_coverage = np.array(history['best_coverage'])
        indoor_coords = self.indoor_coords.cpu().numpy()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.scatter(indoor_coords[:, 0], indoor_coords[:, 1], 
                  c='lightgray', s=1, alpha=0.3, label='Indoor Space', zorder=0)
        
        T = best_positions.shape[0]
        cmap = plt.cm.get_cmap('coolwarm')
        norm_iter = plt.Normalize(vmin=0, vmax=T - 1)

        if best_positions.ndim == 2 and best_positions.shape[1] == 2 * getattr(self, "num_ap", 1):
            best_positions_reshaped = best_positions.reshape(T, self.num_ap, 2)

            # 为每个迭代、每个 AP 画点
            for t in range(T):
                color = cmap(norm_iter(t))
                for k in range(self.num_ap):
                    x, y = best_positions_reshaped[t, k]
                    ax.scatter(
                        x, y,
                        c=[color],
                        s=80,
                        edgecolors='black',
                        linewidths=1.0,
                        alpha=0.85,
                        zorder=3,
                    )

            # 为每个 AP 画一条灰色轨迹线
            for k in range(self.num_ap):
                xs = best_positions_reshaped[:, k, 0]
                ys = best_positions_reshaped[:, k, 1]
                ax.plot(xs, ys, '-', color='gray', alpha=0.3, linewidth=1.0, zorder=2)

            # 起点和终点标记（用第一个 AP 的位置代表）
            start_color = cmap(norm_iter(0))
            end_color = cmap(norm_iter(T - 1))
            ax.scatter(
                best_positions_reshaped[0, 0, 0], best_positions_reshaped[0, 0, 1],
                c=[start_color], s=300, marker='o',
                label='Start Deployment (Iter 1)',
                edgecolors='white', linewidths=2, zorder=4,
            )
            ax.scatter(
                best_positions_reshaped[-1, 0, 0], best_positions_reshaped[-1, 0, 1],
                c=[end_color], s=350, marker='*',
                label=f'Final Deployment (Iter {T})',
                edgecolors='white', linewidths=2, zorder=4,
            )
        else:
            # 回退到单 AP 情况
            iteration_indices = np.arange(len(best_positions))
            scatter = ax.scatter(best_positions[:, 0], best_positions[:, 1],
                                 c=iteration_indices, cmap='coolwarm', s=100,
                                 alpha=0.8, edgecolors='black', linewidths=1.5,
                                 zorder=3, label='Best Position per Iteration',
                                 vmin=0, vmax=len(best_positions) - 1)
            start_color = cmap(norm_iter(0))
            end_color = cmap(norm_iter(len(best_positions) - 1))
            ax.scatter(best_positions[0, 0], best_positions[0, 1],
                       c=[start_color], s=300, marker='o',
                       label='Start Position (Iter 1)',
                       edgecolors='white', linewidths=3, zorder=4)
            ax.scatter(best_positions[-1, 0], best_positions[-1, 1],
                       c=[end_color], s=300, marker='*',
                       label=f'Final Position (Iter {len(best_positions)})',
                       edgecolors='white', linewidths=3, zorder=4)
        
        ax.set_xlabel('X (Normalized)', fontsize=12)
        ax.set_ylabel('Y (Normalized)', fontsize=12)
        ax.set_title('Best AP Deployment Trajectory per Iteration\n(Color from Blue to Red)', fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='best', fontsize=10)
        
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm_iter)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label('Iteration', fontsize=11)
        
        stats_text = f'Trajectory Statistics:\n'
        stats_text += f'Total Iterations: {len(best_positions)}\n'
        stats_text += f'Start Coverage: {best_coverage[0]:.4f}\n'
        stats_text += f'Final Coverage: {best_coverage[-1]:.4f}\n'
        stats_text += f'Max Coverage: {best_coverage.max():.4f}\n'
        stats_text += f'Coverage Improvement: {best_coverage[-1] - best_coverage[0]:.4f}'
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Trajectory plot saved: {save_path}")
        plt.close()
    
    # ========== 保存方法 ==========
    
    def save_results(self, results: Dict, save_path: str):
        """保存优化结果到JSON文件"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # --- helper: normalized -> physical (supports 1ap / multi-ap) ---
        def _get_xy_ranges_from_indoor_df():
            try:
                df = getattr(self, "indoor_space_df", None)
                if df is None or len(df) == 0:
                    return None
                x_min = float(df["X_physical"].min())
                x_max = float(df["X_physical"].max())
                y_min = float(df["Y_physical"].min())
                y_max = float(df["Y_physical"].max())
                if not (x_max > x_min and y_max > y_min):
                    return None
                return x_min, x_max, y_min, y_max
            except Exception:
                return None

        def _norm_xy_to_phys_xy(norm_xy: np.ndarray, ranges):
            # norm_xy: [...,2] in [0,1]
            x_min, x_max, y_min, y_max = ranges
            out = np.array(norm_xy, dtype=float, copy=True)
            out[..., 0] = out[..., 0] * (x_max - x_min) + x_min
            out[..., 1] = out[..., 1] * (y_max - y_min) + y_min
            return out

        xy_ranges = _get_xy_ranges_from_indoor_df()
        
        iteration_records = []
        for i in range(len(results['history']['iterations'])):
            iteration_num = results['history']['iterations'][i]
            pos_norm = results['history']['best_positions'][i]
            
            if isinstance(pos_norm, np.ndarray):
                pos_norm_list = pos_norm.tolist()
                pos_norm_array = pos_norm
            elif isinstance(pos_norm, list):
                pos_norm_list = pos_norm
                pos_norm_array = np.array(pos_norm)
            else:
                pos_norm_array = np.array(pos_norm)
                pos_norm_list = pos_norm_array.tolist()
            
            physical = self._normalize_to_physical_coords(pos_norm_array)
            physical_list = physical.tolist() if physical is not None else None
            
            iteration_record = {
                'iteration': iteration_num,
                'best_coverage': float(results['history']['best_coverage'][i]),
                'mean_coverage': float(results['history']['mean_coverage'][i]),
                'std_coverage': float(results['history']['std_coverage'][i]),
                'position_normalized': pos_norm_list,
                'position_physical': physical_list
            }

            # 新增：保存“每轮所有粒子点”（用于可视化每次 particle 的分布随迭代变化）
            # 注意：这会增加 diffusion_results.json 的体积；但通常 N_particles * N_steps 仍可接受。
            all_particles = results.get('history', {}).get('all_particles', None)
            all_weights = results.get('history', {}).get('all_weights', None)
            if all_particles is not None and i < len(all_particles):
                try:
                    p_norm = np.asarray(all_particles[i], dtype=float)  # [N, 2*num_ap]
                    iteration_record['particles_normalized'] = p_norm.tolist()

                    # 物理坐标转换：优先用室内采样点的物理范围（更一致）
                    if xy_ranges is not None:
                        num_ap = int(getattr(self, "num_ap", 1))
                        p_reshaped = p_norm.reshape(p_norm.shape[0], num_ap, 2)
                        p_phys = _norm_xy_to_phys_xy(p_reshaped, xy_ranges)
                        if num_ap == 1:
                            iteration_record['particles_physical'] = p_phys[:, 0, :].tolist()  # [N,2]
                        else:
                            iteration_record['particles_physical'] = p_phys.tolist()  # [N,num_ap,2]
                    else:
                        # fallback：保持为空，让绘图脚本提示用户（避免 silent wrong）
                        iteration_record['particles_physical'] = None
                except Exception:
                    iteration_record['particles_normalized'] = None
                    iteration_record['particles_physical'] = None

            if all_weights is not None and i < len(all_weights):
                try:
                    w = np.asarray(all_weights[i], dtype=float).reshape(-1)
                    iteration_record['particle_weights'] = w.tolist()
                except Exception:
                    iteration_record['particle_weights'] = None

            iteration_records.append(iteration_record)
        
        save_data = {
            'best_position': results['best_position'].tolist(),
            'best_coverage': float(results['best_coverage']),
            # 新增：raytracer 真实覆盖率（如果有）
            'raytracer_best_coverage': float(results.get('raytracer_best_coverage'))
            if results.get('raytracer_best_coverage') is not None else None,
            'n_iterations': results['n_iterations'],
            'converged': results['converged'],
            'optimization_time': datetime.now().isoformat(),
            'optimization_time_seconds': results.get('optimization_time_seconds', 0.0),
            'optimization_time_formatted': results.get('optimization_time_formatted', 'N/A'),
            'target_coverage': results.get('target_coverage'),
            'target_reached': results.get('target_reached', False),
            'final_particles': results['final_particles'].tolist(),
            'final_coverage': results['final_coverage'].tolist(),
            'history': {
                'iterations': iteration_records,
                # 新增：每轮 raytracer 覆盖率历史（如果有）
                'raytracer_coverage': results['history'].get('raytracer_coverage', [])
            }
        }
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        
        print(f"Optimization results saved: {save_path}")
        print(f"  - Recorded {len(iteration_records)} iterations with complete data (normalized + physical coordinates)")
    
    def save_final_ap_data(self, results: Dict, building_name: str, save_path: str):
        """保存最终最佳AP数据"""
        final_best_position_norm = results['best_position']  # [2*num_ap] 或 [2]
        final_best_coverage = results['best_coverage']
        
        # 将归一化坐标拆分为每个 AP 的 [x,y]
        try:
            coords_norm = np.array(final_best_position_norm).reshape(self.num_ap, 2)
        except Exception:
            coords_norm = np.array(final_best_position_norm).reshape(-1, 2)
        
        # 计算每个 AP 的物理坐标和像素坐标
        positions_physical = []
        positions_pixel = []
        if self.building_details is not None:
            for j in range(len(coords_norm)):
                phys = self._normalize_to_physical_coords(coords_norm[j])
                positions_physical.append(phys.tolist() if phys is not None else None)
                if phys is not None:
                    pix = self._physical_to_pixel_coords(phys, use_original_image=True)
                    positions_pixel.append(pix.tolist() if pix is not None else None)
                else:
                    positions_pixel.append(None)
        else:
            positions_physical = [None] * len(coords_norm)
            positions_pixel = [None] * len(coords_norm)
        
        data_to_save = {
            "building": building_name if building_name else "unknown",
            # 标记这是几个 AP 的优化结果，例如 optimized_2ap
            "ap_type": f"optimized_{getattr(self, 'num_ap', 1)}ap",
            "num_ap": getattr(self, "num_ap", 1),
            "ap_coord_dim": getattr(self, "ap_coord_dim", 2),
            "coverage_rate": float(final_best_coverage),
            # 所有 AP 的归一化坐标和物理/像素坐标
            "positions_normalized": coords_norm.tolist(),
            "positions_physical": positions_physical,
            "positions_pixel": positions_pixel,
        }
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, indent=2, ensure_ascii=False)
        
        print(f"Final best AP data saved: {save_path}")
    
    def generate_verification_report(self, results: Dict, save_path: str = None):
        """生成验证报告"""
        print(f"\n=== 生成验证报告 ===")
        
        initial_coverage = self.predict_coverage(torch.tensor(results['initial_particles'], device=self.device)).cpu().numpy()
        final_coverage = results['final_coverage']
        
        stats = {
            'initial_stats': {
                'mean': float(np.mean(initial_coverage)),
                'std': float(np.std(initial_coverage)),
                'max': float(np.max(initial_coverage)),
                'min': float(np.min(initial_coverage))
            },
            'final_stats': {
                'mean': float(np.mean(final_coverage)),
                'std': float(np.std(final_coverage)),
                'max': float(np.max(final_coverage)),
                'min': float(np.min(final_coverage))
            },
            'improvement': {
                'best_coverage_improvement': float(results['best_coverage'] - np.max(initial_coverage)),
                'mean_coverage_improvement': float(np.mean(final_coverage) - np.mean(initial_coverage)),
                'relative_improvement': float((results['best_coverage'] - np.max(initial_coverage)) / np.max(initial_coverage) * 100)
            },
            'convergence': {
                'converged': results['converged'],
                'iterations': results['n_iterations'],
                'convergence_rate': float(results['n_iterations'] / len(results['history']['iterations'])) if results['converged'] else 1.0
            }
        }
        
        print(f"\n=== Diffusion Model Optimization Verification Report ===")
        print(f"Initial State:")
        print(f"  Mean Coverage: {stats['initial_stats']['mean']:.4f}")
        print(f"  Best Coverage: {stats['initial_stats']['max']:.4f}")
        print(f"  Coverage Std Dev: {stats['initial_stats']['std']:.4f}")
        
        print(f"\nFinal State:")
        print(f"  Mean Coverage: {stats['final_stats']['mean']:.4f}")
        print(f"  Best Coverage: {stats['final_stats']['max']:.4f}")
        print(f"  Coverage Std Dev: {stats['final_stats']['std']:.4f}")
        
        print(f"\nOptimization Effect:")
        print(f"  Best Coverage Improvement: {stats['improvement']['best_coverage_improvement']:.4f}")
        print(f"  Mean Coverage Improvement: {stats['improvement']['mean_coverage_improvement']:.4f}")
        print(f"  Relative Improvement: {stats['improvement']['relative_improvement']:.2f}%")
        
        print(f"\nConvergence Info:")
        print(f"  Converged: {'Yes' if stats['convergence']['converged'] else 'No'}")
        print(f"  Iterations: {stats['convergence']['iterations']}")
        print(f"  Convergence Rate: {stats['convergence']['convergence_rate']:.2f}")
        
        print(f"\nBest AP Position:")
        print(f"  Normalized Coordinates: ({results['best_position'][0]:.4f}, {results['best_position'][1]:.4f})")
        print(f"  Coverage: {results['best_coverage']:.4f}")
        
        print(f"\nOptimization Time:")
        print(f"  Total Time: {results.get('optimization_time_formatted', 'N/A')} ({results.get('optimization_time_seconds', 0.0):.2f}秒)")
        
        if results.get('target_coverage') is not None:
            print(f"\nTarget Coverage:")
            print(f"  Target: {results.get('target_coverage'):.4f}")
            print(f"  Reached: {'Yes' if results.get('target_reached', False) else 'No'}")
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write("Diffusion Model AP Position Optimization Verification Report\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Optimization Parameters:\n")
                f.write(f"  Number of Particles: {len(results['initial_particles'])}\n")
                f.write(f"  Diffusion Steps: {results['n_iterations']}\n")
                f.write(f"  Converged: {'Yes' if results['converged'] else 'No'}\n")
                f.write(f"  Optimization Time: {results.get('optimization_time_formatted', 'N/A')} ({results.get('optimization_time_seconds', 0.0):.2f}秒)\n")
                if results.get('target_coverage') is not None:
                    f.write(f"  Target Coverage: {results.get('target_coverage'):.4f}\n")
                    f.write(f"  Target Reached: {'Yes' if results.get('target_reached', False) else 'No'}\n")
                f.write(f"\n")
                f.write(f"Initial State Statistics:\n")
                for key, value in stats['initial_stats'].items():
                    f.write(f"  {key}: {value:.4f}\n")
                f.write(f"\nFinal State Statistics:\n")
                for key, value in stats['final_stats'].items():
                    f.write(f"  {key}: {value:.4f}\n")
                f.write(f"\nOptimization Effect:\n")
                for key, value in stats['improvement'].items():
                    f.write(f"  {key}: {value:.4f}\n")
                f.write(f"\nBest AP Position:\n")
                f.write(f"  Normalized Coordinates: ({results['best_position'][0]:.4f}, {results['best_position'][1]:.4f})\n")
                f.write(f"  Coverage: {results['best_coverage']:.4f}\n")
                f.write(f"\nOptimization History:\n")
                for i, (iter_num, best_cov, mean_cov, std_cov) in enumerate(zip(
                    results['history']['iterations'],
                    results['history']['best_coverage'],
                    results['history']['mean_coverage'],
                    results['history']['std_coverage']
                )):
                    f.write(f"  Iteration {iter_num}: Best={best_cov:.4f}, Mean={mean_cov:.4f}, Std={std_cov:.4f}\n")
            print(f"Verification report saved: {save_path}")
        
        return stats


def load_model(model_path: str, device: str = 'cpu'):
    """加载训练好的模型，自动检测AP数量并兼容不同的键名格式"""
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from building_analysis.train_coverage_regressor import CoverageRegressor
    
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['state_dict']
    
    # 优先从 checkpoint 中读取 ap_coord_dim（新模型会保存这个字段）
    ap_coord_dim = checkpoint.get('ap_coord_dim', None)
    
    # 如果 checkpoint 中没有，尝试从 state_dict 推断
    if ap_coord_dim is None:
        # 尝试从 single_ap_encoder（新格式）推断
        single_ap_weight = state_dict.get('single_ap_encoder.0.weight', None)
        if single_ap_weight is not None:
            # single_ap_encoder 输入维度固定为 2，所以需要从其他信息推断
            # 检查是否有其他线索，或者尝试从模型结构推断
            # 如果模型是单AP，ap_coord_dim=2；如果是多AP，需要从其他层推断
            # 但 single_ap_encoder 本身无法告诉我们有几个AP
            # 所以我们需要检查是否有其他信息
            pass
        
        # 尝试从 ap_encoder（旧格式）推断
        ap_encoder_weight = state_dict.get('ap_encoder.0.weight', None)
        if ap_encoder_weight is not None:
            # 旧格式：ap_encoder 的输入维度就是 ap_coord_dim
            ap_coord_dim = int(ap_encoder_weight.shape[1])
            print(f"从旧模型格式（ap_encoder）推断 ap_coord_dim = {ap_coord_dim}")
        else:
            # 如果都没有，尝试从其他可能的键推断
            # 检查是否有其他编码器层
            for key in state_dict.keys():
                if 'encoder' in key and 'weight' in key and key.endswith('.weight'):
                    # 尝试从第一个线性层的输入维度推断
                    weight = state_dict[key]
                    if len(weight.shape) == 2:
                        input_dim = weight.shape[1]
                        # 如果是 2 的倍数，可能是 ap_coord_dim
                        if input_dim % 2 == 0 and input_dim >= 2:
                            ap_coord_dim = input_dim
                            print(f"从 {key} 推断 ap_coord_dim = {ap_coord_dim}")
                            break
            
            # 如果还是没找到，默认单AP
            if ap_coord_dim is None:
                ap_coord_dim = 2
                print("无法自动推断 ap_coord_dim，默认使用单AP (ap_coord_dim=2)")
    
    # 创建模型
    model = CoverageRegressor(ap_coord_dim=ap_coord_dim)
    
    # 处理键名不匹配：如果 state_dict 使用旧格式 ap_encoder.*，转换为新格式 single_ap_encoder.*
    # 新模型使用 single_ap_encoder.*，旧模型可能使用 ap_encoder.*
    has_old_format = 'ap_encoder.0.weight' in state_dict
    has_new_format = 'single_ap_encoder.0.weight' in state_dict
    
    if has_old_format and not has_new_format:
        # 需要转换键名：ap_encoder.* -> single_ap_encoder.*
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('ap_encoder.'):
                # 将 ap_encoder.* 重命名为 single_ap_encoder.*
                new_key = key.replace('ap_encoder.', 'single_ap_encoder.', 1)
                new_state_dict[new_key] = value
                print(f"键名转换: {key} -> {new_key}")
            else:
                new_state_dict[key] = value
        state_dict = new_state_dict
        print("检测到旧模型格式（ap_encoder），已自动转换为新格式（single_ap_encoder）")
    
    # 加载模型权重
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        # 如果严格加载失败，尝试非严格加载（忽略不匹配的键）
        print(f"警告: 严格加载失败，尝试非严格加载: {e}")
        model.load_state_dict(state_dict, strict=False)
    
    model.to(device)
    model.eval()
    
    # 确保模型有 ap_coord_dim 属性
    model.ap_coord_dim = ap_coord_dim
    
    num_ap = ap_coord_dim // 2
    print(f"Model loaded: {model_path}")
    print(f"Best validation RMSE: {checkpoint.get('best_val_rmse', 'N/A')}")
    print(f"AP coordinate dimension: {ap_coord_dim} (num_ap = {num_ap})")
    return model


def load_indoor_space_data(data_root: str, num_ap: Optional[int] = None) -> pd.DataFrame:
    """加载室内空间数据
    
    自动处理路径：
    1. 如果 data_root 直接包含 indoor_space_normalized.csv，直接使用
    2. 否则尝试在多个 AP 子目录下查找（优先尝试与 num_ap 匹配的目录，然后尝试其他常见目录）
    """
    # 规范化路径（处理 Windows/Unix 路径分隔符）
    data_root = os.path.normpath(data_root)
    
    # 首先尝试直接路径
    indoor_file = os.path.join(data_root, 'indoor_space_normalized.csv')
    
    if not os.path.exists(indoor_file):
        # 尝试在多个 AP 子目录下查找
        # 检测路径中是否包含建筑名称（如 B18）
        path_parts = data_root.replace('\\', '/').split('/')
        building_name = None
        base_dir = None
        
        # 从路径中提取建筑名称和基础目录
        for i, part in enumerate(path_parts):
            if part.startswith('B') and part[1:].isdigit():
                building_name = part
                # 基础目录是包含 datasets 的目录
                if 'datasets' in path_parts:
                    datasets_idx = path_parts.index('datasets')
                    base_dir = '/'.join(path_parts[:datasets_idx + 1])
                else:
                    base_dir = '/'.join(path_parts[:i])
                break
        
        if building_name and base_dir:
            # 构建要尝试的 AP 目录列表
            # 如果指定了 num_ap，优先尝试对应的目录
            ap_dirs = []
            if num_ap is not None:
                ap_dirs.append(f"{num_ap}ap")
            # 然后尝试其他常见目录（按常见顺序），避免重复添加
            common_ap_dirs = ['1ap', '2ap', '3ap', '5ap', '6ap', '7ap', '8ap', '10ap', '12ap']
            for ap_dir in common_ap_dirs:
                if num_ap is None or f"{num_ap}ap" != ap_dir:
                    ap_dirs.append(ap_dir)
            
            tried_paths = [indoor_file]
            
            for ap_dir in ap_dirs:
                data_root_ap = os.path.join(base_dir, ap_dir, building_name)
                indoor_file_ap = os.path.join(data_root_ap, 'indoor_space_normalized.csv')
                tried_paths.append(indoor_file_ap)
                if os.path.exists(indoor_file_ap):
                    indoor_file = indoor_file_ap
                    print(f"找到数据在 {ap_dir} 目录: {data_root_ap}")
                    break
            else:
                # 如果所有目录都没找到
                raise FileNotFoundError(
                    "Indoor space data not found. Tried:\n" +
                    "\n".join(f"  - {path}" for path in tried_paths)
                )
        else:
            raise FileNotFoundError(
                f"Indoor space data not found: {indoor_file}\n"
                f"Could not extract building name from path: {data_root}"
            )
    
    df = pd.read_csv(indoor_file)
    print(f"Indoor space data loaded: {len(df)} points from {indoor_file}")
    return df

# ===== 关键参数统一配置（推荐直接在这里修改） =====
# 你可以在这里一次性设置本脚本的主要参数，
# 后面的 argparse 默认值会全部引用这些常量。
DEFAULT_BUILDING_NAME = "B2"
DEFAULT_AP_MODE = "2ap"

# Diffusion 特有参数
DEFAULT_N_PARTICLES = 2
DEFAULT_N_DIFFUSION_STEPS = 100
DEFAULT_NUM_SAMPLES_PER_STEP = 1
DEFAULT_TEMPERATURE = 0.1
DEFAULT_BETA0 = 1e-4
DEFAULT_BETAT = 5e-2
DEFAULT_CONSTRAINT_PENALTY = 10.0
DEFAULT_TARGET_COVERAGE = 0.5
DEFAULT_PRED_TARGET_COVERAGE = 0.5
DEFAULT_N_RUNS = 10
DEFAULT_THRESHOLD = 80.0

DEFAULT_OUTPUT_DIR = "building_analysis/results"
DEFAULT_DEVICE = "cpu"  # 'auto', 'cpu', 或 'cuda'


def main():
    """主函数 - 可以直接运行
    
    使用示例（最简单的方式）：
        python building_analysis/diffusion_optimizer.py --building_name B30 --ap_mode 8ap
    
    或者在代码中直接修改上面的 DEFAULT_* 常量，然后直接运行：
        python building_analysis/diffusion_optimizer.py
    
    所有路径将自动推断：
        - 数据路径: building_analysis/datasets/{ap_mode}/{building_name}
        - 模型路径: building_analysis/models/{building_name}_{ap_mode}/coverage_regressor.pt
        - 输出路径: building_analysis/results/{building_name}_{date}_{ap_mode}/
    """
    parser = argparse.ArgumentParser(description='Diffusion Model method for optimizing AP positions')
    parser.add_argument('--building_name', type=str, default=DEFAULT_BUILDING_NAME,
                       help=f'Building name (e.g., B30). Default: {DEFAULT_BUILDING_NAME}')
    parser.add_argument('--ap_mode', type=str, default=DEFAULT_AP_MODE,
                       help=f'AP mode (e.g., 8ap, 4ap, 12ap). Default: {DEFAULT_AP_MODE}')
    
    # 可选的高级参数（通常不需要设置）
    parser.add_argument('--data_root', type=str, default=None,
                       help='Dataset root directory. Auto-detected from building_name and ap_mode if not provided.')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Model path. Auto-detected from building_name and ap_mode if not provided.')
    
    # Diffusion参数
    parser.add_argument('--n_particles', type=int, default=DEFAULT_N_PARTICLES,
                       help=f'Number of particles. Default: {DEFAULT_N_PARTICLES}')
    parser.add_argument('--n_diffusion_steps', type=int, default=DEFAULT_N_DIFFUSION_STEPS,
                       help=f'Number of diffusion steps. Default: {DEFAULT_N_DIFFUSION_STEPS}')
    parser.add_argument('--num_samples_per_step', type=int, default=DEFAULT_NUM_SAMPLES_PER_STEP,
                       help=f'Number of samples per diffusion step. Default: {DEFAULT_NUM_SAMPLES_PER_STEP}')
    parser.add_argument('--temperature', type=float, default=DEFAULT_TEMPERATURE,
                       help=f'Temperature parameter for softmax weighting. Default: {DEFAULT_TEMPERATURE}')
    parser.add_argument('--beta0', type=float, default=DEFAULT_BETA0,
                       help=f'Diffusion noise schedule start value. Default: {DEFAULT_BETA0}')
    parser.add_argument('--betaT', type=float, default=DEFAULT_BETAT,
                       help=f'Diffusion noise schedule end value. Default: {DEFAULT_BETAT}')
    parser.add_argument('--constraint_penalty', type=float, default=DEFAULT_CONSTRAINT_PENALTY,
                       help=f'Constraint violation penalty weight. Default: {DEFAULT_CONSTRAINT_PENALTY}')
    parser.add_argument('--target_coverage', type=float, default=DEFAULT_TARGET_COVERAGE,
                       help=f'目标真实覆盖率 (基于 raytracer)，达到后提前结束. Default: {DEFAULT_TARGET_COVERAGE}')
    parser.add_argument('--pred_target_coverage', type=float, default=DEFAULT_PRED_TARGET_COVERAGE,
                       help=f'目标预测覆盖率 (基于模型输出)，达到后也会提前结束. Default: {DEFAULT_PRED_TARGET_COVERAGE}')
    parser.add_argument('--n_runs', type=int, default=DEFAULT_N_RUNS,
                       help=f'Number of experimental runs. Each run will be saved in a separate numbered folder (diffusion_01, diffusion_02, ...). Default: {DEFAULT_N_RUNS}')
    
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR,
                       help=f'Output directory. Default: {DEFAULT_OUTPUT_DIR}')
    parser.add_argument('--device', type=str, default=DEFAULT_DEVICE,
                       help=f'Computing device (auto/cpu/cuda). Default: {DEFAULT_DEVICE}')
    # 注意：不要在末尾加分号 ';'，否则 split 后会多出一个空字段，导致解析失败并回退到随机初始化
    parser.add_argument('--custom_positions', type=str, default="0.9,0.9;0.9,0.9",
                       help='Custom initial positions, format: "x1,y1;x2,y2;x3,y3" (normalized coordinates)')
    parser.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD,
                       help=f'覆盖判定的信号强度阈值（dB），用于 raytracer 真实覆盖率评估. Default: {DEFAULT_THRESHOLD}')
    
    args = parser.parse_args()
    
    # ========== 参数验证和自动推断 ==========
    building_name = args.building_name
    ap_mode = args.ap_mode
    
    # 验证必需参数
    if not building_name:
        raise ValueError("必须提供 --building_name 参数（例如：--building_name B30）")
    if not ap_mode:
        raise ValueError("必须提供 --ap_mode 参数（例如：--ap_mode 8ap）")
    
    # 验证 ap_mode 格式
    if not (ap_mode.endswith('ap') and ap_mode[:-2].isdigit()):
        raise ValueError(f"ap_mode 格式错误: {ap_mode}，应为类似 '8ap', '12ap' 的格式")
    
    print("=" * 60)
    print("扩散模型优化器 - 自动路径推断")
    print("=" * 60)
    print(f"建筑名称: {building_name}")
    print(f"AP 模式: {ap_mode}")
    
    # ========== 自动构建数据路径 ==========
    if args.data_root is None:
        # 自动构建数据路径：building_analysis/datasets/{ap_mode}/{building_name}
        data_root = os.path.join('building_analysis', 'datasets', ap_mode, building_name)
        print(f"自动推断数据路径: {data_root}")
    else:
        data_root = args.data_root
        print(f"使用指定的数据路径: {data_root}")
    
    # 检查数据路径是否存在
    if not os.path.exists(data_root):
        # 尝试其他可能的位置
        alternative_paths = [
            os.path.join('building_analysis', 'datasets', '1ap', building_name),  # 回退到1ap目录
            os.path.join('building_analysis', 'datasets', building_name),  # 直接在datasets下
        ]
        found = False
        for alt_path in alternative_paths:
            if os.path.exists(alt_path):
                data_root = alt_path
                print(f"⚠️  原始路径不存在，使用替代路径: {data_root}")
                found = True
                break
        if not found:
            raise FileNotFoundError(
                f"数据目录不存在: {data_root}\n"
                f"请确保数据文件位于: building_analysis/datasets/{ap_mode}/{building_name}/"
            )
    
    # ========== 自动构建模型路径 ==========
    if args.model_path is None:
        # 自动构建模型路径：building_analysis/models/{building_name}_{ap_mode}/coverage_regressor.pt
        model_dir = os.path.join('building_analysis', 'models', f'{building_name}_{ap_mode}')
        model_path = os.path.join(model_dir, 'coverage_regressor.pt')
        print(f"自动推断模型路径: {model_path}")
    else:
        model_path = args.model_path
        print(f"使用指定的模型路径: {model_path}")
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"模型文件不存在: {model_path}\n"
            f"请确保已训练对应的模型。\n"
            f"预期路径: building_analysis/models/{building_name}_{ap_mode}/coverage_regressor.pt"
        )
    
    # ========== 设置设备 ==========
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"使用设备: {device}")
    print("=" * 60)
    print()
    
    # ========== 解析自定义位置 ==========
    custom_positions = None
    if args.custom_positions:
        try:
            # 允许用户末尾带 ';'，这里做鲁棒处理：跳过空字段
            position_strings = [s for s in args.custom_positions.split(';') if s.strip()]
            custom_positions = []
            for pos_str in position_strings:
                x, y = map(float, pos_str.strip().split(','))
                custom_positions.append([x, y])
            print(f"自定义初始位置: {custom_positions}")
        except Exception as e:
            print(f"解析自定义位置失败: {e}")
            custom_positions = None
    
    # ========== 加载模型和数据 ==========
    # 先加载模型以获取 num_ap，然后加载数据（这样可以优先查找匹配的 AP 目录）
    model = load_model(model_path, device)
    num_ap = model.ap_coord_dim // 2
    print(f"模型配置: {num_ap} 个 AP (ap_coord_dim={model.ap_coord_dim})")
    
    # 加载数据（传入 num_ap 以便优先查找匹配的目录）
    indoor_space_df = load_indoor_space_data(data_root, num_ap=num_ap)
    
    # 创建优化器（传入阈值参数）
    optimizer = DiffusionOptimizer(model, indoor_space_df, building_name=building_name, device=device, threshold=args.threshold)
    
    # 创建输出目录（自动检测已有序号，创建新的序号文件夹）
    date_str = datetime.now().strftime('%Y%m%d')
    # 使用之前从模型中获取的 num_ap（已在上面定义）
    output_folder = f'{building_name}_{date_str}_{num_ap}ap'
    output_base = os.path.join(args.output_dir, output_folder)
    os.makedirs(output_base, exist_ok=True)
    
    # 运行多次实验
    print(f"\n{'='*60}")
    print(f"开始运行 {args.n_runs} 次 Diffusion Model 优化实验")
    print(f"{'='*60}")
    
    all_results = []
    for run_idx in range(args.n_runs):
        print(f"\n{'='*60}")
        print(f"实验运行 {run_idx + 1}/{args.n_runs}")
        print(f"{'='*60}")
        
        # 检测已有的diffusion_XX文件夹，找到最大序号
        # 支持两种格式：diffusion_XX 和 diffusion_XX_Nap（N为AP数量）
        existing_dirs = []
        if os.path.exists(output_base):
            for item in os.listdir(output_base):
                item_path = os.path.join(output_base, item)
                if os.path.isdir(item_path) and item.startswith('diffusion_'):
                    try:
                        # 提取序号（diffusion_01 -> 1, diffusion_02 -> 2, diffusion_01_2ap -> 1）
                        parts = item.split('_')
                        seq_num = int(parts[1])
                        existing_dirs.append(seq_num)
                    except (ValueError, IndexError):
                        # 如果格式不对，跳过
                        continue
        
        # 确定下一个序号
        if existing_dirs:
            next_seq = max(existing_dirs) + 1
        else:
            next_seq = 1
        
        # 创建新的序号文件夹（包含AP数量信息）
        method_images_dir = os.path.join(output_base, f'diffusion_{next_seq:02d}_{num_ap}ap')
        os.makedirs(method_images_dir, exist_ok=True)
        print(f"📁 结果将保存到: {method_images_dir}")
        
        # 运行Diffusion优化
        print(f"\n=== 使用优化方法: Diffusion Model ===")
        results = optimizer.optimize(
            n_particles=args.n_particles,
            n_diffusion_steps=args.n_diffusion_steps,
            num_samples_per_step=args.num_samples_per_step,
            temperature=args.temperature,
            custom_positions=custom_positions,
            beta0=args.beta0,
            betaT=args.betaT,
            constraint_penalty=args.constraint_penalty,
            target_coverage=args.target_coverage,
            pred_target_coverage=args.pred_target_coverage,
        )
        
        # 可视化和保存结果
        viz_path = os.path.join(method_images_dir, 'diffusion_optimization.png')
        optimizer.visualize_optimization(results, viz_path)
        
        results_path = os.path.join(method_images_dir, 'diffusion_results.json')
        optimizer.save_results(results, results_path)
        
        report_path = os.path.join(method_images_dir, 'verification_report.txt')
        stats = optimizer.generate_verification_report(results, report_path)
        
        trajectory_path = os.path.join(method_images_dir, 'iteration_best_trajectory.png')
        optimizer.plot_iteration_best_trajectory(results, trajectory_path)
        
        final_ap_data_path = os.path.join(method_images_dir, 'final_best_ap_data.json')
        optimizer.save_final_ap_data(results, building_name, final_ap_data_path)
        
        print(f"\n=== Diffusion Model Optimization Completed (Run {run_idx + 1}/{args.n_runs}) ===")
        print(f"Best AP position: ({results['best_position'][0]:.4f}, {results['best_position'][1]:.4f})")
        print(f"Best coverage: {results['best_coverage']:.4f}")
        print(f"Relative improvement: {stats['improvement']['relative_improvement']:.2f}%")
        print(f"All results saved to: {method_images_dir}")
        
        # 保存本次运行的结果用于后续统计
        all_results.append({
            'run': run_idx + 1,
            'best_coverage': results['best_coverage'],
            'raytracer_best_coverage': results.get('raytracer_best_coverage'),
            'best_position': results['best_position'],
            'optimization_time': results.get('optimization_time_seconds', 0.0),
            'target_reached': results.get('target_reached', False),
            'save_dir': method_images_dir
        })
    
    # 打印所有运行的汇总信息
    if args.n_runs > 1:
        print(f"\n{'='*60}")
        print(f"所有 {args.n_runs} 次实验运行完成！汇总信息：")
        print(f"{'='*60}")
        print(f"注意：目标达成判断基于 raytracer 真实覆盖率（阈值={args.threshold}dB），而非模型预测覆盖率")
        for result in all_results:
            ray_cov = result.get('raytracer_best_coverage')
            ray_cov_str = f"{ray_cov:.4f}" if ray_cov is not None else "N/A"
            print(f"运行 {result['run']}: 预测覆盖率={result['best_coverage']:.4f}, "
                  f"真实覆盖率={ray_cov_str}, "
                  f"位置=({result['best_position'][0]:.4f}, {result['best_position'][1]:.4f}), "
                  f"时间={result['optimization_time']:.2f}秒, "
                  f"目标达成={'是' if result['target_reached'] else '否'}")
        
        # 统计信息
        coverages = [r['best_coverage'] for r in all_results]
        ray_coverages = [r.get('raytracer_best_coverage') for r in all_results if r.get('raytracer_best_coverage') is not None]
        times = [r['optimization_time'] for r in all_results]
        print(f"\n统计信息:")
        print(f"  模型预测覆盖率: 最高={max(coverages):.4f}, 最低={min(coverages):.4f}, 平均={np.mean(coverages):.4f}, 标准差={np.std(coverages):.4f}")
        if ray_coverages:
            print(f"  Raytracer真实覆盖率: 最高={max(ray_coverages):.4f}, 最低={min(ray_coverages):.4f}, 平均={np.mean(ray_coverages):.4f}, 标准差={np.std(ray_coverages):.4f}")
        print(f"  优化时间: 最长={max(times):.2f}秒, 最短={min(times):.2f}秒, 平均={np.mean(times):.2f}秒")
        print(f"  目标达成次数（基于真实覆盖率）: {sum(1 for r in all_results if r['target_reached'])}/{args.n_runs}")
        print(f"{'='*60}")


if __name__ == '__main__':
    main()

