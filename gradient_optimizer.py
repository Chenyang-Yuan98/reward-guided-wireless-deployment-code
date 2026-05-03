#!/usr/bin/env python3
"""
纯梯度方法（Gradient-based）AP位置优化工具
在归一化的室内空间中寻找最高覆盖率的AP位置

核心梯度算法流程：
1. 在归一化的位置空间[0,1]×[0,1]中初始化粒子位置
2. 对每个粒子，使用autodifferentiation计算覆盖率对位置的梯度
3. 沿着梯度方向（梯度上升）移动固定步长
4. 确保粒子仍在室内空间内
5. 重复步骤2-4直到收敛

Usage:
    python building_analysis/gradient_optimizer.py \
        --data_root building_analysis/datasets/B18 \
        --model_path building_analysis/models/coverage_regressor.pt \
        --n_particles 2 \
        --n_iterations 100 \
        --step_size 0.01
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


class GradientOptimizer:
    """
    纯梯度方法优化器
    
    使用固定步长的梯度上升方法优化AP位置，每次迭代沿着梯度方向移动。
    """
    
    def __init__(self, model, indoor_space_df, building_name=None, device='cpu', threshold=80.0):
        """
        初始化梯度优化器
        
        Args:
            model: 训练好的覆盖率预测模型
            indoor_space_df: 室内空间数据DataFrame
            building_name: 建筑名称，如 'B1', 'B5' 等，用于加载建筑图像和生成热力图
            device: 计算设备
            threshold: 覆盖判定的信号强度阈值（dB），默认80.0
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
        
        print(f"Gradient optimizer initialized")
        print(f"Indoor space points: {len(self.indoor_coords)}")
        print(f"Normalized coordinate range: [0, 1] × [0, 1]")
        print(f"Gradient method will optimize deployment for {self.num_ap} AP(s) (ap_coord_dim={self.ap_coord_dim})")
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
    
    def predict_coverage_with_gradients(self, ap_coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        预测AP位置的覆盖率并计算梯度（用于梯度上升）
        
        Args:
            ap_coords: [N, D] AP归一化坐标，需要requires_grad=True（D = 2 * num_ap）
            
        Returns:
            coverage: [N, 1] 预测的覆盖率
            gradients: [N, D] 覆盖率对坐标的梯度
        """
        self.model.eval()
        batch_size = ap_coords.size(0)
        indoor_coords_batch = self.indoor_coords.unsqueeze(0).expand(batch_size, -1, -1)
        coverage = self.model(ap_coords, indoor_coords_batch)
        
        # 计算梯度：对每个粒子的覆盖率分别计算梯度
        # 由于每个粒子的覆盖率只依赖于它自己的位置，我们可以一次性计算所有梯度
        gradients = torch.autograd.grad(
            outputs=coverage.sum(),  # 对所有粒子的覆盖率求和
            inputs=ap_coords,
            create_graph=False,
            retain_graph=False,
            only_inputs=True
        )[0]
        
        # 注意：gradients[i] 是 coverage.sum() 对 ap_coords[i] 的梯度
        # 由于 coverage.sum() = sum(coverage[i])，所以 gradients[i] = d(coverage[i])/d(ap_coords[i])
        # 这正是我们需要的
        
        return coverage, gradients
    
    def initialize_particles(self, n_particles: int = 100, custom_positions: List[List[float]] = None) -> torch.Tensor:
        """
        初始化粒子位置，支持自定义初始位置
        
        Args:
            n_particles: 粒子数量
            custom_positions: 自定义初始位置列表，格式为[[x1,y1], [x2,y2], ...]，
                              坐标应为归一化坐标[0,1]×[0,1]。
                              - 单 AP（num_ap=1）：每个自定义点对应一个粒子
                              - 多 AP（num_ap>1）：前 num_ap 个点作为一个多 AP 部署的基准，
                                所有粒子以该部署为中心进行优化
            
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
                # 多 AP：使用前 num_ap 个点作为一个部署基准，其余粒子从该部署出发优化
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
    
    def gradient_step_with_optimizer(self, particles: torch.Tensor, optimizer: torch.optim.Optimizer, 
                                     max_grad_norm: float = 1.0) -> torch.Tensor:
        """
        使用优化器执行一次梯度上升步骤（推荐方法）
        
        Args:
            particles: [N, D] 当前粒子位置（需要requires_grad=True，D = 2 * num_ap）
            optimizer: PyTorch优化器（如Adam）
            max_grad_norm: 梯度裁剪的最大范数
            
        Returns:
            new_particles: [N, 2] 更新后的粒子位置
        """
        optimizer.zero_grad()
        self.model.eval()
        batch_size = particles.size(0)
        indoor_coords_batch = self.indoor_coords.unsqueeze(0).expand(batch_size, -1, -1)
        coverage = self.model(particles, indoor_coords_batch)
        
        # 最大化覆盖率，所以损失是负覆盖率
        loss = -coverage.sum()
        loss.backward()
        
        # 梯度裁剪（防止梯度爆炸）
        torch.nn.utils.clip_grad_norm_([particles], max_grad_norm)
        
        # 优化器更新
        optimizer.step()
        
        # 限制在[0,1]范围内
        with torch.no_grad():
            particles.data = torch.clamp(particles.data, 0.0, 1.0)
            
            # 确保所有粒子都在室内空间内（针对每个 AP 单独投影）
            indoor_coords = self.indoor_coords.cpu().numpy()
            validation_tolerance = 0.01
            particles_np = particles.data.cpu().numpy()
            for i in range(len(particles_np)):
                particles_np[i] = self._project_particle_to_indoor_space(
                    particles_np[i], tolerance=validation_tolerance, indoor_coords=indoor_coords
                )
            particles.data = torch.tensor(
                particles_np, dtype=particles.data.dtype, device=self.device
            )
            # 规范化 AP 顺序（permutation-invariant）
            particles.data = self._canonicalize_particles(particles.data)
        
        return particles
    
    def gradient_step(self, particles: torch.Tensor, step_size: float) -> torch.Tensor:
        """
        执行一次梯度上升步骤（固定步长方法，不推荐）
        
        Args:
            particles: [N, D] 当前粒子位置（D = 2 * num_ap）
            step_size: 固定步长
            
        Returns:
            new_particles: [N, 2] 更新后的粒子位置
        """
        # 需要梯度计算
        particles_grad = particles.clone().detach().requires_grad_(True)
        
        # 计算覆盖率和梯度
        coverage, gradients = self.predict_coverage_with_gradients(particles_grad)
        
        # 梯度归一化（防止梯度爆炸）
        gradient_norms = torch.norm(gradients, dim=1, keepdim=True)
        min_grad_norm = 1e-8
        normalized_gradients = gradients / (gradient_norms + min_grad_norm)
        
        # 沿着梯度方向移动（梯度上升，所以是加号）
        new_particles = particles + step_size * normalized_gradients
        
        # 限制在[0,1]范围内
        new_particles = torch.clamp(new_particles, 0.0, 1.0)
        
        # 确保所有粒子都在室内空间内（针对每个 AP 单独投影）
        indoor_coords = self.indoor_coords.cpu().numpy()
        validation_tolerance = 0.01
        new_particles_np = new_particles.cpu().numpy()
        for i in range(len(new_particles_np)):
            new_particles_np[i] = self._project_particle_to_indoor_space(
                new_particles_np[i], tolerance=validation_tolerance, indoor_coords=indoor_coords
            )
        new_particles = torch.tensor(
            new_particles_np, dtype=new_particles.dtype, device=self.device
        )
        # 规范化 AP 顺序（permutation-invariant）
        new_particles = self._canonicalize_particles(new_particles)
        
        return new_particles
    
    def optimize(self, n_particles: int = 100, n_iterations: int = 50,
                 step_size: float = 0.01, convergence_threshold: float = 1e-4,
                 custom_positions: List[List[float]] = None,
                 target_coverage: Optional[float] = None,
                 use_optimizer: bool = True, lr: float = 0.01,
                 lr_decay: float = 0.95, max_grad_norm: float = 1.0) -> Dict:
        """
        使用纯梯度方法优化AP位置
        
        Args:
            n_particles: 粒子数量
            n_iterations: 迭代次数
            step_size: 固定步长（梯度上升的步长，仅在use_optimizer=False时使用）
            convergence_threshold: 收敛阈值
            custom_positions: 自定义初始位置列表
            target_coverage: 目标覆盖率（可选），达到此值后提前结束优化
            use_optimizer: 是否使用Adam优化器（推荐True，自适应学习率）
            lr: 学习率（Adam优化器的初始学习率）
            lr_decay: 学习率衰减因子（每轮迭代后学习率 *= lr_decay）
            max_grad_norm: 梯度裁剪的最大范数
            
        Returns:
            results: 优化结果字典，包含优化时间信息
        """
        # 记录优化开始时间
        start_time = time.time()
        
        print(f"\n=== 开始纯梯度优化 ===")
        print(f"粒子数量: {n_particles}")
        print(f"迭代次数: {n_iterations}")
        if use_optimizer:
            print(f"使用优化器: Adam (初始学习率={lr}, 衰减={lr_decay})")
        else:
            print(f"固定步长: {step_size}")
        print(f"收敛阈值: {convergence_threshold}")
        if target_coverage is not None:
            print(f"目标覆盖率: {target_coverage:.4f} (达到此值将提前结束)")
        
        # 初始化粒子
        particles = self.initialize_particles(n_particles, custom_positions)
        # 规范化 AP 顺序（permutation-invariant）
        particles = self._canonicalize_particles(particles)
        initial_particles = particles.clone()
        
        # 如果使用优化器，需要设置requires_grad
        if use_optimizer:
            particles = particles.clone().detach().requires_grad_(True)
            optimizer = torch.optim.Adam([particles], lr=lr)
            scheduler = None
            if lr_decay < 1.0:
                # 使用指数衰减学习率
                scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)
        
        # 使用公共方法初始化历史记录和最佳结果跟踪
        history = OptimizationBase.initialize_optimization_history()
        best_coverage, best_position, convergence_count = OptimizationBase.initialize_best_tracking()
        # 使用真实射线追踪（raytracer）计算得到的最佳覆盖率（单位：0~1）
        best_ray_coverage = None
        
        # 记录初始状态（iteration 0）：用户设置的起始点
        # 计算初始粒子的覆盖率统计信息
        particles_for_initial = particles.detach() if use_optimizer else particles
        initial_coverage_values = self.predict_coverage(particles_for_initial).squeeze()
        initial_mean_coverage = float(initial_coverage_values.mean().item())
        initial_std_coverage = float(initial_coverage_values.std().item())
        initial_max_coverage = float(initial_coverage_values.max().item())
        initial_max_idx = int(initial_coverage_values.argmax().item())
        initial_best_pos = particles_for_initial[initial_max_idx].cpu().numpy()
        
        # 更新初始最佳结果
        best_coverage, best_position, _ = OptimizationBase.update_best_result(
            particles_for_initial, initial_max_coverage, initial_best_pos, initial_max_idx,
            best_coverage, best_position, self._validate_particle_in_indoor_space, -1
        )
        
        # 记录初始状态到历史（iteration 0）
        # 梯度方法使用覆盖率作为权重
        initial_weights = initial_coverage_values.clone().cpu().numpy()
        initial_weights = initial_weights / (initial_weights.sum() + 1e-8)  # 归一化权重
        OptimizationBase.record_iteration_history(
            history, 0, initial_max_coverage, initial_mean_coverage, initial_std_coverage,
            initial_best_pos, particles_for_initial, initial_weights, best_position, best_coverage
        )
        
        print(f"初始状态 (iteration 0): 预测最佳覆盖率={initial_max_coverage:.4f}, "
              f"平均覆盖率={initial_mean_coverage:.4f}, 标准差={initial_std_coverage:.4f}")
        
        # 梯度上升主循环
        for iteration in range(n_iterations):
            # 计算当前覆盖率（用于统计）
            if use_optimizer:
                # 使用detach()来避免影响梯度计算
                coverage_values = self.predict_coverage(particles.detach()).squeeze()
            else:
                coverage_values = self.predict_coverage(particles).squeeze()
            
            # 使用公共方法计算统计信息
            particles_for_stats = particles.detach() if use_optimizer else particles
            mean_coverage, std_coverage, max_coverage, max_idx, best_pos = \
                OptimizationBase.compute_iteration_statistics(particles_for_stats, coverage_values)
            
            # 使用公共方法更新最佳结果
            best_coverage, best_position, _ = OptimizationBase.update_best_result(
                particles_for_stats, max_coverage, best_pos, max_idx, best_coverage, best_position,
                self._validate_particle_in_indoor_space, iteration
            )
            
            # 使用 raytracer 计算当前这一轮"模型预测覆盖率最高的部署方案"的真实覆盖率
            target_reached = False
            raytracer_coverage = None
            if target_coverage is not None and best_pos is not None:
                raytracer_coverage = self._evaluate_with_raytracer(best_pos, threshold=self.threshold)
                # 记录到 history 中（按 0~1 范围存储）
                if 'raytracer_coverage' not in history:
                    history['raytracer_coverage'] = []
                history['raytracer_coverage'].append(raytracer_coverage)
                # 更新全局最佳真实覆盖率
                if raytracer_coverage is not None:
                    if best_ray_coverage is None or raytracer_coverage > best_ray_coverage:
                        best_ray_coverage = raytracer_coverage
                    # 使用真实覆盖率来判断是否达到目标覆盖率（target_coverage 仍然按 0~1 含义）
                    if raytracer_coverage >= target_coverage:
                        print(f"\n🎯 Raytracer 达到目标覆盖率 {target_coverage:.4f}！当前真实覆盖率: {raytracer_coverage:.4f}")
                        target_reached = True
            
            # 使用公共方法记录历史（梯度方法没有权重，使用覆盖率作为权重）
            weights_np = coverage_values.clone().cpu().numpy()
            weights_np = weights_np / (weights_np.sum() + 1e-8)  # 归一化权重
            OptimizationBase.record_iteration_history(
                history, iteration, max_coverage, mean_coverage, std_coverage,
                best_pos, particles_for_stats, weights_np, best_position, best_coverage
            )
            
            # 使用公共方法检查收敛
            convergence_info, convergence_count, should_stop = \
                OptimizationBase.check_convergence(history, iteration, convergence_threshold, convergence_count)
            history['convergence_info'].append(convergence_info)
            
            # 如果达到目标覆盖率或收敛，提前结束
            if target_reached or should_stop:
                if target_reached:
                    print(f"在第 {iteration + 1} 次迭代达到目标覆盖率，提前结束优化")
                break
            
            # 使用公共方法打印进度
            OptimizationBase.print_iteration_progress(
                iteration, max_coverage, mean_coverage, std_coverage, best_pos, "迭代"
            )
            
            # 执行梯度上升步骤
            if use_optimizer:
                # 使用Adam优化器（推荐）
                particles = self.gradient_step_with_optimizer(particles, optimizer, max_grad_norm)
                # 更新学习率
                if scheduler is not None:
                    scheduler.step()
            else:
                # 使用固定步长（不推荐）
                particles = self.gradient_step(particles, step_size)
            
            # 规范化 AP 顺序（permutation-invariant）
            particles = self._canonicalize_particles(particles)
        
        # 计算优化总时间
        end_time = time.time()
        optimization_time = end_time - start_time
        
        # 使用公共方法构建最终结果
        # 这里将 "converged" 定义为：是否在真实 raytracer 覆盖率意义下达到了目标覆盖率
        converged = target_coverage is not None and best_ray_coverage is not None and best_ray_coverage >= target_coverage
        final_particles = particles.detach() if use_optimizer else particles
        # 规范化最终粒子（permutation-invariant）
        final_particles = self._canonicalize_particles(final_particles)
        results = OptimizationBase.build_final_results(
            final_particles, initial_particles, history, iteration + 1, converged,
            self.predict_coverage, best_position, best_coverage
        )
        
        # 添加优化时间信息
        results['optimization_time_seconds'] = optimization_time
        results['optimization_time_formatted'] = f"{int(optimization_time // 60)}分{int(optimization_time % 60)}秒"
        results['target_coverage'] = target_coverage
        # 记录 raytracer 真实覆盖率相关信息
        results['raytracer_best_coverage'] = best_ray_coverage
        results['target_reached'] = (
            target_coverage is not None and best_ray_coverage is not None and best_ray_coverage >= target_coverage
        ) if target_coverage is not None else False
        
        # 使用公共方法打印完成信息
        OptimizationBase.print_completion_message(
            "纯梯度优化", results['best_position'], results['best_coverage'],
            iteration + 1, converged
        )
        
        # 打印优化时间
        print(f"优化总时间: {results['optimization_time_formatted']} ({optimization_time:.2f}秒)")
        if target_coverage is not None:
            if results['target_reached']:
                print(f"✅ 成功达到目标覆盖率 {target_coverage:.4f}（基于 raytracer 真实覆盖率）")
            else:
                if best_ray_coverage is not None:
                    print(f"⚠️  未达到目标覆盖率 {target_coverage:.4f}，当前最佳真实覆盖率: {best_ray_coverage:.4f}")
                else:
                    print(f"⚠️  未达到目标覆盖率 {target_coverage:.4f}，且未能成功获得 raytracer 覆盖率评估结果")
        
        return results
    
    # ========== 坐标转换方法 ==========
    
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
    
    def _canonicalize_particles(self, particles: torch.Tensor) -> torch.Tensor:
        """
        对每个粒子内部的 AP 做排序规范化（按 x 再按 y 排序），
        使得等价的 AP 排列映射到同一表示，从而在优化算法中实现 permutation-invariant。
        """
        if self.num_ap <= 1:
            return particles
        particles_np = particles.detach().cpu().numpy()
        for i in range(len(particles_np)):
            coords = particles_np[i].reshape(self.num_ap, 2)  # [K,2]
            # 按 x 再按 y 排序
            order = np.lexsort((coords[:, 1], coords[:, 0]))
            coords_sorted = coords[order]
            particles_np[i] = coords_sorted.reshape(-1)
        return torch.tensor(
            particles_np, dtype=particles.dtype, device=self.device
        )
    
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
        """可视化优化过程"""
        history = results['history']
        indoor_coords = self.indoor_coords.cpu().numpy()
        particles = results['final_particles']
        coverage = results['final_coverage']
        initial_particles = results['initial_particles']
        initial_coverage = self.predict_coverage(torch.tensor(initial_particles, device=self.device)).cpu().numpy()
        best_positions = np.array(history['best_positions'])  # [T, D]，D=2*num_ap 或 2
        global_best_positions = np.array(history['global_best_positions'])
        
        # 提取保存路径信息
        save_dir = None
        save_prefix = None
        if save_path:
            save_dir = os.path.dirname(save_path) if os.path.dirname(save_path) else '.'
            base_name = os.path.basename(save_path)
            save_prefix = os.path.splitext(base_name)[0]
        
        # 2&3 Combined: left = Final Particle Deployment (first AP), right = Initial Particles (first AP)
        fig, (ax_f, ax_i) = plt.subplots(1, 2, figsize=(16, 7))
        # Left: final particles（仅绘制每个粒子第一个 AP 的位置作为代表）
        ax_f.scatter(indoor_coords[:, 0], indoor_coords[:, 1], c='lightblue', s=1, alpha=0.3, label='Indoor Space')
        particles_reshaped = particles.reshape(particles.shape[0], self.num_ap, 2)
        particles_first_ap = particles_reshaped[:, 0, :]  # [N,2]
        scatter_final = ax_f.scatter(particles_first_ap[:, 0], particles_first_ap[:, 1],
                                     c=coverage, cmap='viridis', s=50, alpha=0.85)
        best_pos_arr = np.array(results['best_position']).reshape(self.num_ap, 2)
        ax_f.scatter(best_pos_arr[0, 0], best_pos_arr[0, 1],
                     c='red', s=220, marker='*', label='Final Iteration Best (1st AP)',
                     edgecolors='white', linewidths=2)
        ax_f.set_title('Final Particles (1st AP positions)')
        ax_f.set_xlim(0, 1); ax_f.set_ylim(0, 1)
        ax_f.set_xlabel('X (Normalized)'); ax_f.set_ylabel('Y (Normalized)')
        ax_f.legend(loc='best'); fig.colorbar(scatter_final, ax=ax_f, label='Coverage')
        # Right: initial particles（同样只看第一个 AP）
        initial_particles_reshaped = initial_particles.reshape(initial_particles.shape[0], self.num_ap, 2)
        initial_first_ap = initial_particles_reshaped[:, 0, :]
        ax_i.scatter(indoor_coords[:, 0], indoor_coords[:, 1], c='lightblue', s=1, alpha=0.3, label='Indoor Space')
        scatter_init = ax_i.scatter(initial_first_ap[:, 0], initial_first_ap[:, 1],
                                    c=initial_coverage, cmap='viridis', s=40, alpha=0.85)
        initial_best_idx = np.argmax(initial_coverage)
        ax_i.scatter(initial_first_ap[initial_best_idx, 0], initial_first_ap[initial_best_idx, 1],
                     c='orange', s=160, marker='P', label='Initial Best (1st AP)',
                     edgecolors='white', linewidths=1.5)
        ax_i.set_title('Initial Particles (1st AP positions)')
        ax_i.set_xlim(0, 1); ax_i.set_ylim(0, 1)
        ax_i.set_xlabel('X (Normalized)'); ax_i.set_ylabel('Y (Normalized)')
        ax_i.legend(loc='best'); fig.colorbar(scatter_init, ax=ax_i, label='Coverage')
        plt.tight_layout()
        if save_prefix:
            save_file = os.path.join(save_dir, f'{save_prefix}_02_03_combined.png')
            plt.savefig(save_file, dpi=300, bbox_inches='tight')
            print(f"Figure 2&3 saved: {save_file}")
        plt.close()
        
        # 4. Best position trajectory（支持多 AP）
        fig, ax_r = plt.subplots(1, 1, figsize=(8, 7))
        ax_r.scatter(indoor_coords[:, 0], indoor_coords[:, 1], c='lightblue', s=1, alpha=0.25, zorder=0)
        
        if best_positions.ndim == 2 and best_positions.shape[1] == 2 * self.num_ap:
            T = best_positions.shape[0]
            best_positions_reshaped = best_positions.reshape(T, self.num_ap, 2)

            cmap = plt.cm.get_cmap('coolwarm')
            norm_iter = plt.Normalize(vmin=0, vmax=T - 1)

            # 为每个迭代、每个 AP 画点
            for t in range(T):
                color = cmap(norm_iter(t))
                for k in range(self.num_ap):
                    x, y = best_positions_reshaped[t, k]
                    ax_r.scatter(
                        x, y,
                        c=[color],
                        s=60,
                        edgecolors='black',
                        linewidths=0.8,
                        alpha=0.85,
                        zorder=3,
                    )

            # 为每个 AP 画灰色轨迹线
            for k in range(self.num_ap):
                xs = best_positions_reshaped[:, k, 0]
                ys = best_positions_reshaped[:, k, 1]
                ax_r.plot(xs, ys, '-', color='gray', alpha=0.3, linewidth=1.0, zorder=2)

            # 起点和终点标记（用第一个 AP 的位置代表）
            start_color = cmap(norm_iter(0))
            end_color = cmap(norm_iter(T - 1))
            ax_r.scatter(
                best_positions_reshaped[0, 0, 0], best_positions_reshaped[0, 0, 1],
                c=[start_color], s=140, marker='o',
                label='Start Deployment (Iter 1)',
                edgecolors='white', linewidths=1.5, zorder=4,
            )
            ax_r.scatter(
                best_positions_reshaped[-1, 0, 0], best_positions_reshaped[-1, 0, 1],
                c=[end_color], s=180, marker='*',
                label=f'Final Deployment (Iter {T})',
                edgecolors='white', linewidths=1.5, zorder=4,
            )
            
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm_iter)
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax_r)
            cbar.set_label('Iteration', fontsize=11)
        else:
            # 回退到单 AP 情况
            ax_r.plot(best_positions[:, 0], best_positions[:, 1], 'o-', color='#1f77b4', markersize=4, alpha=0.8,
                      label='Best per Iteration')
            ax_r.scatter(best_positions[0, 0], best_positions[0, 1], c='purple', s=140, marker='^',
                         label='Start', edgecolors='white', linewidths=1.5)
            ax_r.scatter(best_positions[-1, 0], best_positions[-1, 1], c='red', s=180, marker='*',
                         label='Final', edgecolors='white', linewidths=1.5)
        
        ax_r.set_title('Best AP Deployment Trajectory (Normalized Space)')
        ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1)
        ax_r.set_xlabel('X (Normalized)'); ax_r.set_ylabel('Y (Normalized)')
        ax_r.grid(True, alpha=0.3); ax_r.legend(loc='best')
        plt.tight_layout()
        if save_prefix:
            save_file = os.path.join(save_dir, f'{save_prefix}_04_trajectory.png')
            plt.savefig(save_file, dpi=300, bbox_inches='tight')
            print(f"Figure 4 saved: {save_file}")
        plt.close()
        
        # 11. Building floor plan with optimization trajectory
        if self.building_image is not None and self.building_details is not None:
            self._plot_building_floor_plan_with_trajectory(best_positions, global_best_positions, 
                                                          results, save_dir, save_prefix)
        
        # 12/13/14/15. 使用 custom_ap_calculator 生成"original dataset"风格热力图与二值图（首/末迭代最佳点）
        if self.building_name is not None and self.building_details is not None and save_dir and save_prefix:
            try:
                # 第一次迭代最佳点（支持多 AP）
                if len(history['best_positions']) > 0:
                    first_best_norm = np.array(history['best_positions'][0])
                    if first_best_norm.ndim == 1 and first_best_norm.shape[0] == 2 * getattr(self, "num_ap", 1):
                        first_best_norm = first_best_norm.reshape(self.num_ap, 2)
                    physical_list = []
                    for k in range(first_best_norm.shape[0]):
                        phys = self._normalize_to_physical_coords(first_best_norm[k])
                        if phys is not None:
                            physical_list.append([float(phys[0]), float(phys[1])])
                    if len(physical_list) > 0:
                        print(f"\n=== 生成 original dataset 风格图片（首次最佳，多 AP） ===")
                        self._create_original_dataset_images_via_custom_calc(
                            physical_list, save_dir, save_prefix, tag='first', threshold=self.threshold
                        )
                # 最后一次迭代最佳点（支持多 AP）
                if len(history['best_positions']) > 0:
                    last_best_norm = np.array(history['best_positions'][-1])
                    if last_best_norm.ndim == 1 and last_best_norm.shape[0] == 2 * getattr(self, "num_ap", 1):
                        last_best_norm = last_best_norm.reshape(self.num_ap, 2)
                    physical_list = []
                    for k in range(last_best_norm.shape[0]):
                        phys = self._normalize_to_physical_coords(last_best_norm[k])
                        if phys is not None:
                            physical_list.append([float(phys[0]), float(phys[1])])
                    if len(physical_list) > 0:
                        print(f"\n=== 生成 original dataset 风格图片（最终最佳，多 AP） ===")
                        self._create_original_dataset_images_via_custom_calc(
                            physical_list, save_dir, save_prefix, tag='final', threshold=self.threshold
                        )
            except Exception as e:
                print(f"Warning: 生成 original dataset 风格图片失败: {e}")
        
        if save_prefix:
            print(f"\nAll figures saved to: {save_dir}")
    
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
            colored_img = np.zeros((H, W, 3), dtype=np.uint8)
            colored_img[building_img == 1] = [100, 100, 100]  # Walls
            colored_img[building_img == 2] = [200, 200, 0]    # Windows
            colored_img[building_img == 3] = [0, 200, 0]      # Doors
            colored_img[building_img == 0] = [240, 240, 240]  # Free space
            colored_img_flipped = np.flipud(colored_img)
            
            ax.imshow(colored_img_flipped, origin='lower', 
                     extent=[x_min, x_max, y_min, y_max], alpha=0.7, aspect='equal')
            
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
            
            # 支持多AP：将坐标拆分为每个AP的[x,y]，然后分别转换
            try:
                coords_norm = pos_norm_array.reshape(self.num_ap, 2)
            except Exception:
                coords_norm = pos_norm_array.reshape(-1, 2)
            
            physical_list = []
            for k in range(len(coords_norm)):
                phys = self._normalize_to_physical_coords(coords_norm[k])
                if phys is not None:
                    physical_list.append(phys.tolist())
                else:
                    physical_list.append(None)
            
            iteration_record = {
                'iteration': iteration_num,
                'best_coverage': float(results['history']['best_coverage'][i]),
                'mean_coverage': float(results['history']['mean_coverage'][i]),
                'std_coverage': float(results['history']['std_coverage'][i]),
                'position_normalized': pos_norm_list,
                'position_physical': physical_list
            }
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
            # 标记本次优化任务的 AP 数量和坐标维度，便于区分 1AP / 多AP 场景
            'num_ap': getattr(self, 'num_ap', None),
            'ap_coord_dim': getattr(self, 'ap_coord_dim', None),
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
        
        print(f"\n=== Pure Gradient Optimization Verification Report ===")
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
                f.write("Pure Gradient AP Position Optimization Verification Report\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Optimization Parameters:\n")
                f.write(f"  Number of Particles: {len(results['initial_particles'])}\n")
                f.write(f"  Iterations: {results['n_iterations']}\n")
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
DEFAULT_BUILDING_NAME = "B9"
DEFAULT_AP_MODE = "1ap"

# Gradient 特有参数
DEFAULT_N_PARTICLES = 2
DEFAULT_N_ITERATIONS = 200
DEFAULT_STEP_SIZE = 0.1
DEFAULT_USE_OPTIMIZER = True
DEFAULT_LR = 0.01
DEFAULT_LR_DECAY = 0.98
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_CONVERGENCE_THRESHOLD = 1e-9
DEFAULT_TARGET_COVERAGE = 0.615
DEFAULT_N_RUNS = 1
DEFAULT_THRESHOLD = 80.0

DEFAULT_OUTPUT_DIR = "building_analysis/results"
DEFAULT_DEVICE = "cpu"  # 'auto', 'cpu', 或 'cuda'


def main():
    """主函数 - 可以直接运行
    
    使用示例（最简单的方式）：
        python building_analysis/gradient_optimizer.py --building_name B30 --ap_mode 8ap
    
    或者在代码中直接修改上面的 DEFAULT_* 常量，然后直接运行：
        python building_analysis/gradient_optimizer.py
    
    所有路径将自动推断：
        - 数据路径: building_analysis/datasets/{ap_mode}/{building_name}
        - 模型路径: building_analysis/models/{building_name}_{ap_mode}/coverage_regressor.pt
        - 输出路径: building_analysis/results/{building_name}_{date}_{ap_mode}/
    """
    parser = argparse.ArgumentParser(description='Pure Gradient method for optimizing AP positions')
    parser.add_argument('--building_name', type=str, default=DEFAULT_BUILDING_NAME,
                       help=f'Building name (e.g., B30). Default: {DEFAULT_BUILDING_NAME}')
    parser.add_argument('--ap_mode', type=str, default=DEFAULT_AP_MODE,
                       help=f'AP mode (e.g., 8ap, 4ap, 12ap). Default: {DEFAULT_AP_MODE}')
    
    # 可选的高级参数（通常不需要设置）
    parser.add_argument('--data_root', type=str, default=None,
                       help='Dataset root directory. Auto-detected from building_name and ap_mode if not provided.')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Model path. Auto-detected from building_name and ap_mode if not provided.')
    
    # 梯度优化参数
    parser.add_argument('--n_particles', type=int, default=DEFAULT_N_PARTICLES,
                       help=f'Number of particles. Default: {DEFAULT_N_PARTICLES}')
    parser.add_argument('--n_iterations', type=int, default=DEFAULT_N_ITERATIONS,
                       help=f'Number of iterations. Default: {DEFAULT_N_ITERATIONS}')
    parser.add_argument('--step_size', type=float, default=DEFAULT_STEP_SIZE,
                       help=f'Fixed step size for gradient ascent (only used when --no_optimizer). Default: {DEFAULT_STEP_SIZE}')
    parser.add_argument('--use_optimizer', action='store_true',
                       help='Use Adam optimizer (recommended, adaptive learning rate). Default: True')
    parser.add_argument('--no_optimizer', action='store_true',
                       help='Disable optimizer, use fixed step size instead')
    parser.add_argument('--lr', type=float, default=DEFAULT_LR,
                       help=f'Initial learning rate for Adam optimizer. Default: {DEFAULT_LR}')
    parser.add_argument('--lr_decay', type=float, default=DEFAULT_LR_DECAY,
                       help=f'Learning rate decay factor (per iteration). Default: {DEFAULT_LR_DECAY}')
    parser.add_argument('--max_grad_norm', type=float, default=DEFAULT_MAX_GRAD_NORM,
                       help=f'Maximum gradient norm for clipping. Default: {DEFAULT_MAX_GRAD_NORM}')
    parser.add_argument('--convergence_threshold', type=float, default=DEFAULT_CONVERGENCE_THRESHOLD,
                       help=f'Convergence threshold. Default: {DEFAULT_CONVERGENCE_THRESHOLD}')
    parser.add_argument('--target_coverage', type=float, default=DEFAULT_TARGET_COVERAGE,
                       help=f'目标真实覆盖率 (基于 raytracer)，达到后提前结束. Default: {DEFAULT_TARGET_COVERAGE}')
    parser.add_argument('--n_runs', type=int, default=DEFAULT_N_RUNS,
                       help=f'Number of experimental runs. Each run will be saved in a separate numbered folder (gradient_01, gradient_02, ...). Default: {DEFAULT_N_RUNS}')
    
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR,
                       help=f'Output directory. Default: {DEFAULT_OUTPUT_DIR}')
    parser.add_argument('--device', type=str, default=DEFAULT_DEVICE,
                       help=f'Computing device (auto/cpu/cuda). Default: {DEFAULT_DEVICE}')
    parser.add_argument('--custom_positions', type=str, default="0.98,0.59;0.98,0.59",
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
    print("纯梯度优化器 - 自动路径推断")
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
            position_strings = args.custom_positions.split(';')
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
    optimizer = GradientOptimizer(model, indoor_space_df, building_name=building_name, device=device, threshold=args.threshold)
    
    # 创建输出目录（自动检测已有序号，创建新的序号文件夹）
    date_str = datetime.now().strftime('%Y%m%d')
    # 使用之前从模型中获取的 num_ap（已在上面定义）
    output_folder = f'{building_name}_{date_str}_{num_ap}ap'
    output_base = os.path.join(args.output_dir, output_folder)
    os.makedirs(output_base, exist_ok=True)
    
    # 运行多次实验
    print(f"\n{'='*60}")
    print(f"开始运行 {args.n_runs} 次纯梯度优化实验")
    print(f"{'='*60}")
    
    all_results = []
    for run_idx in range(args.n_runs):
        print(f"\n{'='*60}")
        print(f"实验运行 {run_idx + 1}/{args.n_runs}")
        print(f"{'='*60}")
        
        # 检测已有的gradient_XX文件夹，找到最大序号
        # 支持两种格式：gradient_XX 和 gradient_XX_Nap（N为AP数量）
        existing_dirs = []
        if os.path.exists(output_base):
            for item in os.listdir(output_base):
                item_path = os.path.join(output_base, item)
                if os.path.isdir(item_path) and item.startswith('gradient_'):
                    try:
                        # 提取序号（gradient_01 -> 1, gradient_02 -> 2, gradient_01_2ap -> 1）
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
        method_images_dir = os.path.join(output_base, f'gradient_{next_seq:02d}_{num_ap}ap')
        os.makedirs(method_images_dir, exist_ok=True)
        print(f"📁 结果将保存到: {method_images_dir}")
        
        # 确定是否使用优化器
        # 如果指定了 --no_optimizer，则 use_optimizer = False
        # 如果指定了 --use_optimizer，则 use_optimizer = True
        # 如果两者都没有指定，则使用 DEFAULT_USE_OPTIMIZER
        if args.no_optimizer:
            use_optimizer = False
        elif args.use_optimizer:
            use_optimizer = True
        else:
            use_optimizer = DEFAULT_USE_OPTIMIZER
        
        # 运行梯度优化
        print(f"\n=== 使用优化方法: 纯梯度方法 ===")
        results = optimizer.optimize(
            n_particles=args.n_particles,
            n_iterations=args.n_iterations,
            step_size=args.step_size,
            convergence_threshold=args.convergence_threshold,
            custom_positions=custom_positions,
            target_coverage=args.target_coverage,
            use_optimizer=use_optimizer,
            lr=args.lr,
            lr_decay=args.lr_decay,
            max_grad_norm=args.max_grad_norm
        )
        
        # 可视化和保存结果
        viz_path = os.path.join(method_images_dir, 'gradient_optimization.png')
        optimizer.visualize_optimization(results, viz_path)
        
        results_path = os.path.join(method_images_dir, 'gradient_results.json')
        optimizer.save_results(results, results_path)
        
        report_path = os.path.join(method_images_dir, 'verification_report.txt')
        stats = optimizer.generate_verification_report(results, report_path)
        
        trajectory_path = os.path.join(method_images_dir, 'iteration_best_trajectory.png')
        optimizer.plot_iteration_best_trajectory(results, trajectory_path)
        
        final_ap_data_path = os.path.join(method_images_dir, 'final_best_ap_data.json')
        optimizer.save_final_ap_data(results, building_name, final_ap_data_path)
        
        print(f"\n=== Pure Gradient Optimization Completed (Run {run_idx + 1}/{args.n_runs}) ===")
        print(f"Best AP position: ({results['best_position'][0]:.4f}, {results['best_position'][1]:.4f})")
        print(f"Best coverage: {results['best_coverage']:.4f}")
        print(f"Relative improvement: {stats['improvement']['relative_improvement']:.2f}%")
        print(f"All results saved to: {method_images_dir}")
        
        # 保存本次运行的结果用于后续统计
        all_results.append({
            'run': run_idx + 1,
            'best_coverage': results['best_coverage'],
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
        for result in all_results:
            print(f"运行 {result['run']}: 最佳覆盖率={result['best_coverage']:.4f}, "
                  f"位置=({result['best_position'][0]:.4f}, {result['best_position'][1]:.4f}), "
                  f"时间={result['optimization_time']:.2f}秒, "
                  f"目标达成={'是' if result['target_reached'] else '否'}")
        
        # 统计信息
        coverages = [r['best_coverage'] for r in all_results]
        times = [r['optimization_time'] for r in all_results]
        print(f"\n统计信息:")
        print(f"  最佳覆盖率: 最高={max(coverages):.4f}, 最低={min(coverages):.4f}, 平均={np.mean(coverages):.4f}, 标准差={np.std(coverages):.4f}")
        print(f"  优化时间: 最长={max(times):.2f}秒, 最短={min(times):.2f}秒, 平均={np.mean(times):.2f}秒")
        print(f"  目标达成次数: {sum(1 for r in all_results if r['target_reached'])}/{args.n_runs}")
        print(f"{'='*60}")


if __name__ == '__main__':
    main()

