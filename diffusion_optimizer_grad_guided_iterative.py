#!/usr/bin/env python3
"""
带外层迭代的 Gradient 指引 Diffusion Model（扩散模型）AP 位置优化工具

在原有带梯度指引的 diffusion 优化基础上，增加外层迭代循环：
1. 设置总迭代次数（外层循环）
2. 每次迭代执行一次完整的 diffusion 过程（100步或99步）
3. 在 diffusion 过程中，如果达到目标覆盖率就提前停止
4. 每次迭代结束后，用 raytracer 评估这次迭代得到的方案的真实覆盖率
5. 判断真实覆盖率是否达到目标，如果达到就停止外层迭代

思路：在原始纯 Diffusion 搜索的基础上，在每一步扩散前先对当前粒子做一小步梯度上升，
由覆盖率网络提供"朝高覆盖率方向"的局部指引，然后再叠加噪声做全局探索。

Usage:
    python building_analysis/diffusion_optimizer_grad_guided_iterative.py \
        --building_name B30 \
        --ap_mode 8ap \
        --max_outer_iterations 5 \
        --n_diffusion_steps 100
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from typing import List, Dict, Optional
import json
from datetime import datetime
import time

# 添加当前目录到路径，确保可以导入同目录下的模块
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# 导入优化基础类（包含所有公共方法）
from optimization_base import OptimizationBase

# 从原始 Diffusion 脚本中复用模型/数据加载工具
from diffusion_optimizer import load_model, load_indoor_space_data

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class DiffusionOptimizerGradGuidedIterative:
    """
    带外层迭代的梯度指引 Diffusion Model 优化器

    在原有带梯度指引的 diffusion 优化基础上，增加外层迭代循环。
    每次外层迭代执行一次完整的 diffusion 过程，迭代结束后用 raytracer 评估真实覆盖率。

    相比原始 DiffusionOptimizer，核心区别：
      - 在每一步扩散前，对当前粒子位置先做一小步梯度上升（基于 CoverageRegressor 的自动微分），
        然后再加噪声采样候选点。
      - 增加外层迭代循环，每次迭代结束后用 raytracer 评估真实覆盖率
    """

    def __init__(self, model, indoor_space_df, building_name=None, device='cpu', threshold=80.0):
        """
        初始化优化器

        Args:
            model: 训练好的覆盖率预测模型
            indoor_space_df: 室内空间数据 DataFrame
            building_name: 建筑名称（用于可视化）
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
            dtype=torch.float32,
        ).to(device)

        # 建筑图像与详情，仅用于可视化，逻辑与原始脚本相同
        self.building_image = None
        self.building_image_original = None
        self.building_details = None
        if building_name:
            try:
                import cv2
                project_root = os.path.dirname(current_dir)
                if project_root not in sys.path:
                    sys.path.insert(0, project_root)
                from utils.floor_plan_util import Building

                building = Building(building_name)
                self.building_image = building._get_building_image()

                building_image_path = building.building_image_path
                self.building_image_original = cv2.imread(
                    building_image_path, cv2.IMREAD_GRAYSCALE
                )
                if self.building_image_original is not None:
                    self.building_image_original = self.building_image_original.copy()
                    self.building_image_original[self.building_image_original == 50] = 1
                    self.building_image_original[self.building_image_original == 200] = 2
                    self.building_image_original[self.building_image_original == 254] = 3

                self.building_details = building.building_details
                print(
                    f"Building image loaded for {building_name} "
                    f"(flipped for processing, original for visualization)"
                )
            except Exception as e:
                print(f"Warning: Failed to load building image for {building_name}: {e}")

        print("Gradient-guided Diffusion optimizer initialized")
        print(f"Indoor space points: {len(self.indoor_coords)}")
        print(f"Normalized coordinate range: [0, 1] × [0, 1]")
        print(f"Gradient-guided Diffusion will optimize deployment for {self.num_ap} AP(s) (ap_coord_dim={self.ap_coord_dim})")
        print(f"Coverage threshold: {self.threshold} dB")

    # ========= 基础预测与采样工具 =========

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
            indoor_coords_batch = self.indoor_coords.unsqueeze(0).expand(
                batch_size, -1, -1
            )
            coverage = self.model(ap_coords, indoor_coords_batch)
            return coverage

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

    def initialize_particles(
        self, n_particles: int = 100, custom_positions: Optional[List[List[float]]] = None
    ) -> torch.Tensor:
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

    def _validate_particle_in_indoor_space(
        self, particle: torch.Tensor, tolerance: float = 0.01
    ) -> bool:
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

    # ========= 关键：梯度指引步骤 =========

    def _gradient_guidance_step(
        self, positions: torch.Tensor, step_size: float, max_grad_norm: float = 1.0,
        gradient_weight: float = 0.3
    ) -> torch.Tensor:
        """
        对当前粒子位置执行梯度引导的移动（类似 SMC 的方式）：
          1. 使用 CoverageRegressor 预测覆盖率并计算梯度
          2. 组合随机探索和梯度引导（gradient_weight 控制梯度方向的影响程度）
          3. 限制在 [0,1] 并投影回室内空间
          4. 规范化 AP 顺序（permutation-invariant）

        Args:
            positions: [N, D] 当前粒子位置（归一化，D = 2 * num_ap）
            step_size: 总步长（用于随机噪声和梯度步的缩放）
            max_grad_norm: 梯度裁剪的最大范数
            gradient_weight: 梯度权重，控制梯度方向的影响程度（0.0=纯随机，1.0=纯梯度）
        """
        # 克隆并开启梯度
        pos = positions.clone().detach().requires_grad_(True)

        self.model.eval()
        batch_size = pos.size(0)
        indoor_coords_batch = self.indoor_coords.unsqueeze(0).expand(
            batch_size, -1, -1
        )
        coverage = self.model(pos, indoor_coords_batch)

        # 最大化覆盖率 → 损失为负覆盖率
        loss = -coverage.sum()
        loss.backward()

        with torch.no_grad():
            grads = pos.grad  # [N, D]
            
            # 梯度裁剪和归一化（类似 SMC）
            if max_grad_norm is not None and max_grad_norm > 0:
                grad_norms = grads.norm(dim=1, keepdim=True)  # [N, 1]
                # 计算缩放因子，将过大的梯度裁剪到 max_grad_norm
                scale = torch.clamp(max_grad_norm / (grad_norms + 1e-8), max=1.0)
                grads_clipped = grads * scale
            else:
                grads_clipped = grads
                grad_norms = grads.norm(dim=1, keepdim=True)
            
            # 归一化梯度方向
            min_grad_norm = 1e-6
            valid_gradients = grad_norms.squeeze() > min_grad_norm
            normalized_gradients = grads_clipped / (grad_norms + 1e-8)
            normalized_gradients = torch.where(
                valid_gradients.unsqueeze(1),
                normalized_gradients,
                torch.zeros_like(normalized_gradients)
            )

            # 组合随机探索和梯度引导（类似 SMC）
            random_noise = torch.randn_like(positions) * step_size
            gradient_step = normalized_gradients * step_size * gradient_weight
            total_movement = random_noise + gradient_step
            
            new_pos = pos + total_movement
            # 限制在 [0,1]
            new_pos = torch.clamp(new_pos, 0.0, 1.0)

            # 确保在室内空间内（如不在则投影到最近室内点）
            indoor_coords = self.indoor_coords.cpu().numpy()
            validation_tolerance = 0.01
            new_pos_np = new_pos.cpu().numpy()
            for i in range(len(new_pos_np)):
                particle_vec = new_pos_np[i]
                projected = self._project_particle_to_indoor_space(
                    particle_vec, tolerance=validation_tolerance, indoor_coords=indoor_coords
                )
                new_pos[i] = torch.tensor(
                    projected, dtype=torch.float32, device=self.device
                )
            # 规范化 AP 顺序（permutation-invariant）
            new_pos = self._canonicalize_particles(new_pos)

        return new_pos
    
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

    # ========= 主优化过程（Diffusion + Gradient guidance） =========

    def _optimize_single_diffusion(
        self,
        n_particles: int = 100,
        n_diffusion_steps: int = 50,
        num_samples_per_step: int = 50,
        temperature: float = 1.0,
        convergence_threshold: float = 1e-4,
        custom_positions: Optional[List[List[float]]] = None,
        beta0: float = 1e-4,
        betaT: float = 2e-2,
        constraint_penalty: float = 10.0,
        pred_target_coverage: Optional[float] = None,
        grad_step_size: float = 0.01,
        use_grad_guidance: bool = True,
        max_grad_norm: float = 1.0,
        gradient_weight: float = 0.3,
    ) -> Dict:
        """
        执行单次 diffusion 优化过程（内部方法，不进行 raytracer 评估）

        这是从原始 diffusion_optimizer_grad_guided.py 中复制并修改的方法。
        移除了 raytracer 评估部分，因为会在外层迭代中进行评估。

        相比原版 optimize 的唯一逻辑差异：
          - 在每个扩散步骤中，先对 Y_current 执行 _gradient_guidance_step，
            然后再进行采样 + 加权更新。
          - 梯度指引采用类似 SMC 的方式：组合随机探索和梯度引导（gradient_weight 控制比例）
        """
        start_time = time.time()

        # 注意：这里不打印外层迭代信息，因为会在外层 optimize 方法中打印

        # 初始化粒子
        particles_norm = self.initialize_particles(n_particles, custom_positions)
        # 规范化 AP 顺序（permutation-invariant）
        particles_norm = self._canonicalize_particles(particles_norm)
        initial_particles = particles_norm.clone()

        # 在 [0,1] 空间中工作的当前粒子
        Y_current = particles_norm.clone()

        # 扩散参数
        betas = torch.linspace(beta0, betaT, n_diffusion_steps, device=self.device)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        sigmas = torch.sqrt(1.0 - alphas_bar)

        history = OptimizationBase.initialize_optimization_history()
        best_coverage, best_position, _ = OptimizationBase.initialize_best_tracking()
        pred_target_convergence_iteration: Optional[int] = None

        # 反向扩散主循环：从大噪声到小噪声
        for i in range(n_diffusion_steps - 1, 0, -1):
            iteration_num = n_diffusion_steps - i

            # ==== 新增：梯度指引步骤 ====
            if use_grad_guidance and grad_step_size > 0.0:
                Y_current = self._gradient_guidance_step(
                    Y_current, grad_step_size, max_grad_norm, gradient_weight
                )

            # 当前扩散状态
            Yi = Y_current * torch.sqrt(alphas_bar[i])

            # 生成候选位置（在 [0,1] 空间）
            batch_size = Y_current.shape[0]
            D = self.ap_coord_dim
            eps = torch.randn(batch_size, num_samples_per_step, D, device=self.device)
            # 注意：sigmas需要适当缩放，因为我们在[0,1]空间而不是[-1,1]
            scaled_sigmas = sigmas[i] * 0.5
            Y0s = (
                eps * scaled_sigmas
                + Y_current.unsqueeze(1).expand(-1, num_samples_per_step, -1)
            )
            Y0s = torch.clamp(Y0s, 0.0, 1.0)

            # 展平评估覆盖率（已经在[0,1]空间，无需转换）
            Y0s_flat = Y0s.reshape(-1, D)  # [N * num_samples, D]

            # 预测覆盖率（批量评估）
            coverage_flat = self.predict_coverage(Y0s_flat).squeeze()  # [N * num_samples]
            coverage = coverage_flat.reshape(batch_size, num_samples_per_step)  # [N, num_samples]

            # 评估约束违反（室内空间约束）
            violations = torch.zeros(
                batch_size, num_samples_per_step, device=self.device
            )
            indoor_coords_np = self.indoor_coords.cpu().numpy()
            for b in range(batch_size):
                for s in range(num_samples_per_step):
                    pos_01 = Y0s_flat[b * num_samples_per_step + s]  # [D]
                    pos_tensor = pos_01.unsqueeze(0)
                    
                    # 检查是否在室内空间内
                    if not self._validate_particle_in_indoor_space(pos_tensor):
                        # 多 AP：对每个 AP 计算到室内空间的最小距离，取最大值作为违反程度
                        particle_vec = pos_01.detach().cpu().numpy()
                        coords = particle_vec.reshape(self.num_ap, 2)
                        max_min_dist = 0.0
                        for j in range(self.num_ap):
                            pt = coords[j]
                            distances = np.sqrt(np.sum((indoor_coords_np - pt) ** 2, axis=1))
                            min_distance = np.min(distances)
                            if min_distance > max_min_dist:
                                max_min_dist = min_distance
                        # 转成 Python float 再赋值，避免 numpy.float32 与 torch.FloatTensor 的类型冲突
                        violations[b, s] = float(max_min_dist ** 2)  # 使用平方最远最小距离作为惩罚

            # 组合成本：负覆盖率 + 约束
            coverage_costs = -coverage
            combined_costs = coverage_costs + constraint_penalty * violations

            # softmax 权重
            logits = -combined_costs / temperature
            weights = torch.nn.functional.softmax(logits, dim=1)

            # 加权平均更新粒子位置
            Y_updated = torch.sum(weights.unsqueeze(2) * Y0s, dim=1)

            # 根据扩散公式更新
            score = 1.0 / (1.0 - alphas_bar[i]) * (
                -Yi + torch.sqrt(alphas_bar[i]) * Y_updated
            )
            Y_im1 = 1.0 / torch.sqrt(alphas[i]) * (Yi + (1.0 - alphas_bar[i]) * score)

            if i > 1:
                Y_current = Y_im1 / torch.sqrt(alphas_bar[i - 1])
            else:
                Y_current = Y_im1

            Y_current = torch.clamp(Y_current, 0.0, 1.0)

            # 强制确保所有粒子（每个 AP）都在室内空间内
            indoor_coords = self.indoor_coords.cpu().numpy()
            validation_tolerance = 0.01
            Y_np = Y_current.cpu().numpy()
            for p in range(len(Y_np)):
                Y_np[p] = self._project_particle_to_indoor_space(
                    Y_np[p], tolerance=validation_tolerance, indoor_coords=indoor_coords
                )
            Y_current = torch.tensor(
                Y_np, dtype=torch.float32, device=self.device
            )
            # 规范化 AP 顺序（permutation-invariant）
            Y_current = self._canonicalize_particles(Y_current)

            # 统计当前粒子覆盖率
            coverage_values = self.predict_coverage(Y_current).squeeze()
            (
                mean_coverage,
                std_coverage,
                max_coverage,
                max_idx,
                best_pos,
            ) = OptimizationBase.compute_iteration_statistics(Y_current, coverage_values)

            best_coverage, best_position, _ = OptimizationBase.update_best_result(
                Y_current,
                max_coverage,
                best_pos,
                max_idx,
                best_coverage,
                best_position,
                self._validate_particle_in_indoor_space,
                iteration_num - 1,
            )

            # 基于模型预测覆盖率的提前结束条件（不依赖 raytracer）
            pred_target_reached = False
            if pred_target_coverage is not None:
                if max_coverage >= pred_target_coverage:
                    pred_target_reached = True
                    if pred_target_convergence_iteration is None:
                        pred_target_convergence_iteration = iteration_num

            # 记录历史（沿用 Diffusion 的 mean_weights 逻辑）
            mean_weights = weights.mean(dim=1).cpu().numpy()
            OptimizationBase.record_iteration_history(
                history,
                iteration_num - 1,
                max_coverage,
                mean_coverage,
                std_coverage,
                best_pos,
                Y_current,
                mean_weights,
                best_position,
                best_coverage,
            )

            # 收敛检查（沿用原逻辑）
            convergence_info = {
                "iteration": iteration_num,
                "coverage_diff": 0.0,
                "converged": False,
            }
            if iteration_num > 1:
                coverage_diff = abs(
                    history["best_coverage"][-1] - history["best_coverage"][-2]
                )
                convergence_info["coverage_diff"] = coverage_diff
                if coverage_diff < convergence_threshold:
                    convergence_info["converged"] = True
                    print(f"在第 {iteration_num} 步扩散过程收敛")
            history["convergence_info"].append(convergence_info)

            # 如果预测覆盖率目标达成，则提前结束
            if pred_target_reached:
                print(
                    f"在第 {iteration_num} 步扩散过程中，预测覆盖率首次达到或超过目标值 {pred_target_coverage:.4f}，提前结束本次 diffusion"
                )
                break

            if iteration_num % 5 == 0 or iteration_num == 1:
                print(
                    f"扩散步骤 {iteration_num:3d}/{n_diffusion_steps}: "
                    f"最佳覆盖率={max_coverage:.4f}, "
                    f"平均覆盖率={mean_coverage:.4f}, "
                    f"标准差={std_coverage:.4f}"
                )

        end_time = time.time()
        optimization_time = end_time - start_time

        # 最终粒子
        final_particles_01 = torch.clamp(Y_current, 0.0, 1.0)

        # 最终验证和修正（针对每个 AP 单独投影）
        indoor_coords = self.indoor_coords.cpu().numpy()
        validation_tolerance = 0.01
        final_np = final_particles_01.cpu().numpy()
        for p in range(len(final_np)):
            final_np[p] = self._project_particle_to_indoor_space(
                final_np[p], tolerance=validation_tolerance, indoor_coords=indoor_coords
            )
        final_particles_01 = torch.tensor(
            final_np, dtype=torch.float32, device=self.device
        )
        # 规范化 AP 顺序（permutation-invariant）
        final_particles_01 = self._canonicalize_particles(final_particles_01)

        # 使用公共方法构建最终结果
        converged = pred_target_coverage is not None and best_coverage >= pred_target_coverage
        results = OptimizationBase.build_final_results(
            final_particles_01,
            initial_particles,
            history,
            n_diffusion_steps - 1,
            converged,
            self.predict_coverage,
            best_position,
            best_coverage,
        )

        results["optimization_time_seconds"] = optimization_time
        results["optimization_time_formatted"] = (
            f"{int(optimization_time // 60)}分{int(optimization_time % 60)}秒"
        )
        results["pred_target_coverage"] = pred_target_coverage
        if pred_target_coverage is not None:
            results["optimization_summary"]["convergence_iteration"] = pred_target_convergence_iteration

        return results

    def optimize(
        self,
        max_outer_iterations: int = 5,
        n_particles: int = 100,
        n_diffusion_steps: int = 50,
        num_samples_per_step: int = 50,
        temperature: float = 1.0,
        convergence_threshold: float = 1e-4,
        custom_positions: Optional[List[List[float]]] = None,
        beta0: float = 1e-4,
        betaT: float = 2e-2,
        constraint_penalty: float = 10.0,
        target_coverage: Optional[float] = None,
        pred_target_coverage: Optional[float] = None,
        grad_step_size: float = 0.01,
        use_grad_guidance: bool = True,
        max_grad_norm: float = 1.0,
        gradient_weight: float = 0.3,
    ) -> Dict:
        """
        带外层迭代的优化方法

        每次外层迭代执行一次完整的 diffusion 过程，迭代结束后用 raytracer 评估真实覆盖率。
        如果真实覆盖率达到目标，则提前结束外层迭代。

        Args:
            max_outer_iterations: 最大外层迭代次数
            n_particles: 粒子数量
            n_diffusion_steps: 每次 diffusion 的步数
            num_samples_per_step: 每个扩散步骤中采样的候选位置数量
            temperature: 温度参数
            convergence_threshold: 收敛阈值
            custom_positions: 自定义初始位置列表（仅第一次迭代使用）
            beta0: 扩散噪声调度起始值
            betaT: 扩散噪声调度终止值
            constraint_penalty: 约束违反惩罚权重
            target_coverage: 目标真实覆盖率（基于 raytracer），达到后提前结束外层迭代
            pred_target_coverage: 目标预测覆盖率（基于模型输出），在 diffusion 过程中达到后提前结束该次 diffusion
            grad_step_size: 梯度指引步长
            use_grad_guidance: 是否启用梯度指引
            max_grad_norm: 梯度裁剪的最大范数
            gradient_weight: 梯度权重，控制梯度方向的影响程度（0.0=纯随机，1.0=纯梯度）

        Returns:
            results: 优化结果字典，包含所有外层迭代的信息
        """
        # 记录优化开始时间
        start_time = time.time()

        print(f"\n{'='*60}")
        print(f"=== 开始带外层迭代的梯度指引扩散模型优化 ===")
        print(f"{'='*60}")
        print(f"最大外层迭代次数: {max_outer_iterations}")
        print(f"每次 diffusion 步数: {n_diffusion_steps}")
        print(f"粒子数量: {n_particles}")
        print(f"每步采样数: {num_samples_per_step}")
        print(f"温度参数: {temperature}")
        print(f"约束惩罚权重: {constraint_penalty}")
        if target_coverage is not None:
            print(f"目标真实覆盖率 (raytracer): {target_coverage:.4f} (达到此值将提前结束外层迭代)")
        if pred_target_coverage is not None:
            print(f"目标预测覆盖率 (模型输出): {pred_target_coverage:.4f} (达到此值将在 diffusion 过程中提前结束)")
        if use_grad_guidance and grad_step_size > 0:
            print(
                f"启用梯度指引: step_size={grad_step_size}, max_grad_norm={max_grad_norm}, gradient_weight={gradient_weight}"
            )
        else:
            print("未启用梯度指引（退化为纯 Diffusion）")
        print(f"{'='*60}\n")

        # 外层迭代历史记录
        outer_iteration_results = []
        global_best_position = None
        global_best_coverage = None
        global_best_ray_coverage = None
        global_best_outer_iter = None

        # 外层迭代循环
        for outer_iter in range(max_outer_iterations):
            print(f"\n{'='*60}")
            print(f"外层迭代 {outer_iter + 1}/{max_outer_iterations}")
            print(f"{'='*60}")

            # 决定是否使用自定义初始位置（仅第一次迭代使用）
            iter_custom_positions = custom_positions if outer_iter == 0 else None

            # 执行单次 diffusion 优化
            diffusion_start_time = time.time()
            diffusion_results = self._optimize_single_diffusion(
                n_particles=n_particles,
                n_diffusion_steps=n_diffusion_steps,
                num_samples_per_step=num_samples_per_step,
                temperature=temperature,
                convergence_threshold=convergence_threshold,
                custom_positions=iter_custom_positions,
                beta0=beta0,
                betaT=betaT,
                constraint_penalty=constraint_penalty,
                pred_target_coverage=pred_target_coverage,
                grad_step_size=grad_step_size,
                use_grad_guidance=use_grad_guidance,
                max_grad_norm=max_grad_norm,
                gradient_weight=gradient_weight,
            )
            diffusion_time = time.time() - diffusion_start_time

            # 获取本次 diffusion 的最佳位置
            iter_best_position = diffusion_results['best_position']
            iter_best_coverage = diffusion_results['best_coverage']

            # 使用 raytracer 评估本次迭代的真实覆盖率
            iter_ray_coverage = None
            if iter_best_position is not None:
                iter_ray_coverage = self._evaluate_with_raytracer(iter_best_position, threshold=self.threshold)

            # 更新全局最佳结果
            if iter_ray_coverage is not None:
                if global_best_ray_coverage is None or iter_ray_coverage > global_best_ray_coverage:
                    global_best_ray_coverage = iter_ray_coverage
                    global_best_position = iter_best_position
                    global_best_coverage = iter_best_coverage
                    global_best_outer_iter = outer_iter + 1
            elif global_best_coverage is None or iter_best_coverage > global_best_coverage:
                # 如果没有 raytracer 结果，至少更新预测覆盖率最佳结果
                global_best_coverage = iter_best_coverage
                global_best_position = iter_best_position
                if global_best_outer_iter is None:
                    global_best_outer_iter = outer_iter + 1

            # 记录本次外层迭代的结果
            outer_iter_result = {
                'outer_iteration': outer_iter + 1,
                'best_position': iter_best_position,
                'best_coverage': iter_best_coverage,
                'raytracer_coverage': iter_ray_coverage,
                'diffusion_time_seconds': diffusion_time,
                'diffusion_results': diffusion_results
            }
            outer_iteration_results.append(outer_iter_result)

            # 打印本次迭代的总结
            print(f"\n--- 外层迭代 {outer_iter + 1} 完成 ---")
            print(f"预测最佳覆盖率: {iter_best_coverage:.4f}")
            if iter_ray_coverage is not None:
                print(f"真实覆盖率 (raytracer): {iter_ray_coverage:.4f}")
            else:
                print(f"真实覆盖率 (raytracer): N/A (评估失败)")
            print(f"本次 diffusion 耗时: {diffusion_time:.2f}秒")

            # 判断是否达到目标真实覆盖率
            target_reached = False
            if target_coverage is not None and iter_ray_coverage is not None:
                if iter_ray_coverage >= target_coverage:
                    target_reached = True
                    print(f"\n✅ 在第 {outer_iter + 1} 次外层迭代中，真实覆盖率 {iter_ray_coverage:.4f} 达到或超过目标值 {target_coverage:.4f}")
                    print(f"提前结束外层迭代循环")
                    break

            # 如果未达到目标，继续下一次迭代
            if not target_reached and outer_iter < max_outer_iterations - 1:
                print(f"继续下一次外层迭代...")

        # 计算优化总时间
        end_time = time.time()
        optimization_time = end_time - start_time

        # 构建最终结果
        final_results = {
            'best_position': global_best_position,
            'best_coverage': global_best_coverage,
            'raytracer_best_coverage': global_best_ray_coverage,
            'best_outer_iteration': global_best_outer_iter,
            'n_outer_iterations': len(outer_iteration_results),
            'target_coverage': target_coverage,
            'target_reached': (
                target_coverage is not None and 
                global_best_ray_coverage is not None and 
                global_best_ray_coverage >= target_coverage
            ) if target_coverage is not None else False,
            'optimization_time_seconds': optimization_time,
            'optimization_time_formatted': f"{int(optimization_time // 60)}分{int(optimization_time % 60)}秒",
            'outer_iteration_results': outer_iteration_results,
            # 使用最后一次 diffusion 的结果作为主要历史记录（用于可视化等）
            'history': outer_iteration_results[-1]['diffusion_results']['history'] if outer_iteration_results else {},
            'final_particles': outer_iteration_results[-1]['diffusion_results']['final_particles'] if outer_iteration_results else None,
            'final_coverage': outer_iteration_results[-1]['diffusion_results']['final_coverage'] if outer_iteration_results else None,
            'initial_particles': outer_iteration_results[0]['diffusion_results']['initial_particles'] if outer_iteration_results else None,
        }

        # 打印最终总结
        print(f"\n{'='*60}")
        print(f"=== 所有外层迭代完成 ===")
        print(f"{'='*60}")
        print(f"总迭代次数: {len(outer_iteration_results)}/{max_outer_iterations}")
        print(f"总优化时间: {final_results['optimization_time_formatted']} ({optimization_time:.2f}秒)")
        print(f"全局最佳预测覆盖率: {global_best_coverage:.4f}" if global_best_coverage is not None else "N/A")
        if global_best_ray_coverage is not None:
            print(f"全局最佳真实覆盖率: {global_best_ray_coverage:.4f} (来自第 {global_best_outer_iter} 次外层迭代)")
        if target_coverage is not None:
            if final_results['target_reached']:
                print(f"✅ 成功达到目标真实覆盖率 {target_coverage:.4f}")
            else:
                print(f"⚠️  未达到目标真实覆盖率 {target_coverage:.4f}")
        print(f"{'='*60}\n")

        return final_results

    # ========= 下游：可视化、结果保存等（大体复用原版逻辑） =========

    def _normalize_to_physical_coords(self, norm_coords):
        """转换归一化坐标到物理坐标"""
        if self.building_details is None:
            return None
        indoor_physical_coords = []
        for _, row in self.indoor_space_df.iterrows():
            indoor_physical_coords.append([row["X_physical"], row["Y_physical"]])
        indoor_physical_coords = np.array(indoor_physical_coords)
        x_min, x_max = indoor_physical_coords[:, 0].min(), indoor_physical_coords[:, 0].max()
        y_min, y_max = indoor_physical_coords[:, 1].min(), indoor_physical_coords[:, 1].max()
        x_physical = norm_coords[0] * (x_max - x_min) + x_min
        y_physical = norm_coords[1] * (y_max - y_min) + y_min
        return np.array([x_physical, y_physical])

    def _physical_to_pixel_coords(self, physical_coords, use_original_image=False):
        """转换物理坐标到像素坐标"""
        if self.building_details is None:
            return None
        x_min = self.building_details["X_min"]
        y_min = self.building_details["Y_min"]
        resolution = self.building_details["Resolution"]
        x_pixel = int((physical_coords[0] - x_min) / resolution)
        y_pixel_flipped = int((physical_coords[1] - y_min) / resolution)
        if use_original_image and self.building_image_original is not None:
            H = self.building_image_original.shape[0]
            y_pixel = H - 1 - y_pixel_flipped
            return np.array([x_pixel, y_pixel])
        else:
            return np.array([x_pixel, y_pixel_flipped])

    def visualize_optimization(self, results: Dict, save_path: str = None):
        """可视化优化过程（复用原始脚本的风格）"""
        # 使用最后一次 diffusion 的结果
        if 'outer_iteration_results' in results and len(results['outer_iteration_results']) > 0:
            last_diffusion_results = results['outer_iteration_results'][-1]['diffusion_results']
            history = last_diffusion_results.get("history", {})
            particles = last_diffusion_results.get("final_particles")
            coverage = last_diffusion_results.get("final_coverage")
            initial_particles = last_diffusion_results.get("initial_particles")
        else:
            history = results.get("history", {})
            particles = results.get("final_particles")
            coverage = results.get("final_coverage")
            initial_particles = results.get("initial_particles")
        
        if particles is None or initial_particles is None:
            print("Warning: 缺少粒子数据，跳过可视化")
            return
        
        indoor_coords = self.indoor_coords.cpu().numpy()
        initial_coverage = (
            self.predict_coverage(torch.tensor(initial_particles, device=self.device))
            .cpu()
            .numpy()
        )
        best_positions = np.array(history.get("best_positions", []))
        global_best_positions = np.array(history.get("global_best_positions", []))

        save_dir = None
        save_prefix = None
        if save_path:
            save_dir = os.path.dirname(save_path) if os.path.dirname(save_path) else "."
            base_name = os.path.basename(save_path)
            save_prefix = os.path.splitext(base_name)[0]

        # 2&3 Combined: final vs initial
        fig, (ax_f, ax_i) = plt.subplots(1, 2, figsize=(16, 7))
        ax_f.scatter(
            indoor_coords[:, 0],
            indoor_coords[:, 1],
            c="lightblue",
            s=1,
            alpha=0.3,
            label="Indoor Space",
        )
        scatter_final = ax_f.scatter(
            particles[:, 0],
            particles[:, 1],
            c=coverage,
            cmap="viridis",
            s=50,
            alpha=0.85,
        )
        ax_f.scatter(
            results["best_position"][0],
            results["best_position"][1],
            c="red",
            s=220,
            marker="*",
            label="Final Iteration Best",
            edgecolors="white",
            linewidths=2,
        )
        ax_f.set_title("Final Particles")
        ax_f.set_xlim(0, 1)
        ax_f.set_ylim(0, 1)
        ax_f.set_xlabel("X (Normalized)")
        ax_f.set_ylabel("Y (Normalized)")
        ax_f.legend(loc="best")
        fig.colorbar(scatter_final, ax=ax_f, label="Coverage")

        ax_i.scatter(
            indoor_coords[:, 0],
            indoor_coords[:, 1],
            c="lightblue",
            s=1,
            alpha=0.3,
            label="Indoor Space",
        )
        scatter_init = ax_i.scatter(
            initial_particles[:, 0],
            initial_particles[:, 1],
            c=initial_coverage,
            cmap="viridis",
            s=40,
            alpha=0.85,
        )
        initial_best_idx = np.argmax(initial_coverage)
        ax_i.scatter(
            initial_particles[initial_best_idx, 0],
            initial_particles[initial_best_idx, 1],
            c="orange",
            s=160,
            marker="P",
            label="Initial Best",
            edgecolors="white",
            linewidths=1.5,
        )
        ax_i.set_title("Initial Particles")
        ax_i.set_xlim(0, 1)
        ax_i.set_ylim(0, 1)
        ax_i.set_xlabel("X (Normalized)")
        ax_i.set_ylabel("Y (Normalized)")
        ax_i.legend(loc="best")
        fig.colorbar(scatter_init, ax=ax_i, label="Coverage")

        plt.tight_layout()
        if save_prefix:
            save_file = os.path.join(save_dir, f"{save_prefix}_02_03_combined.png")
            plt.savefig(save_file, dpi=300, bbox_inches="tight")
            print(f"Figure 2&3 saved: {save_file}")
        plt.close()

        # 4. Best position trajectory
        fig, ax_r = plt.subplots(1, 1, figsize=(8, 7))
        ax_r.scatter(
            indoor_coords[:, 0],
            indoor_coords[:, 1],
            c="lightblue",
            s=1,
            alpha=0.25,
            zorder=0,
        )
        ax_r.plot(
            best_positions[:, 0],
            best_positions[:, 1],
            "o-",
            color="#1f77b4",
            markersize=4,
            alpha=0.8,
            label="Best per Iteration",
        )
        ax_r.scatter(
            best_positions[0, 0],
            best_positions[0, 1],
            c="purple",
            s=140,
            marker="^",
            label="Start",
            edgecolors="white",
            linewidths=1.5,
        )
        ax_r.scatter(
            best_positions[-1, 0],
            best_positions[-1, 1],
            c="red",
            s=180,
            marker="*",
            label="Final",
            edgecolors="white",
            linewidths=1.5,
        )
        ax_r.set_title("Best Position Trajectory")
        ax_r.set_xlim(0, 1)
        ax_r.set_ylim(0, 1)
        ax_r.set_xlabel("X (Normalized)")
        ax_r.set_ylabel("Y (Normalized)")
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(loc="best")
        plt.tight_layout()
        if save_prefix:
            save_file = os.path.join(save_dir, f"{save_prefix}_04_trajectory.png")
            plt.savefig(save_file, dpi=300, bbox_inches="tight")
            print(f"Figure 4 saved: {save_file}")
        plt.close()

        # 建筑平面图 + 轨迹（如有）
        if self.building_image is not None and self.building_details is not None:
            self._plot_building_floor_plan_with_trajectory(
                best_positions, global_best_positions, results, save_dir, save_prefix
            )

    def _plot_building_floor_plan_with_trajectory(
        self, best_positions, global_best_positions, results, save_dir, save_prefix
    ):
        """绘制建筑平面图与优化轨迹"""
        try:
            fig, ax = plt.subplots(figsize=(14, 12))
            x_min = self.building_details["X_min"]
            x_max = self.building_details["X_max"]
            y_min = self.building_details["Y_min"]
            y_max = self.building_details["Y_max"]

            if self.building_image_original is None:
                building_img = (
                    self.building_image.copy()
                    if self.building_image is not None
                    else None
                )
            else:
                building_img = self.building_image_original.copy()

            if building_img is None:
                print("Warning: Building image not available")
                return

            H, W = building_img.shape
            colored_img = np.zeros((H, W, 3), dtype=np.uint8)
            colored_img[building_img == 1] = [100, 100, 100]
            colored_img[building_img == 2] = [200, 200, 0]
            colored_img[building_img == 3] = [0, 200, 0]
            colored_img[building_img == 0] = [240, 240, 240]
            colored_img_flipped = np.flipud(colored_img)

            ax.imshow(
                colored_img_flipped,
                origin="lower",
                extent=[x_min, x_max, y_min, y_max],
                alpha=0.7,
                aspect="equal",
            )

            best_physical_coords = []
            for pos_norm in best_positions:
                physical = self._normalize_to_physical_coords(pos_norm)
                if physical is not None:
                    X_phys, Y_phys = physical[0], physical[1]
                    if x_min <= X_phys <= x_max and y_min <= Y_phys <= y_max:
                        best_physical_coords.append([X_phys, Y_phys])

            if len(best_physical_coords) > 0:
                best_physical_coords = np.array(best_physical_coords)
                iteration_indices = np.arange(len(best_physical_coords))
                scatter = ax.scatter(
                    best_physical_coords[:, 0],
                    best_physical_coords[:, 1],
                    c=iteration_indices,
                    cmap="Blues",
                    s=90,
                    alpha=0.9,
                    edgecolors="black",
                    linewidths=1.2,
                    zorder=5,
                    label="Best Position per Iteration",
                    vmin=0,
                    vmax=len(best_physical_coords) - 1,
                )

                for i in range(len(best_physical_coords) - 1):
                    dx = best_physical_coords[i + 1, 0] - best_physical_coords[i, 0]
                    dy = best_physical_coords[i + 1, 1] - best_physical_coords[i, 1]
                    cmap = plt.cm.get_cmap("Blues")
                    norm = plt.Normalize(
                        vmin=0, vmax=len(best_physical_coords) - 1
                    )
                    arrow_color = cmap(norm(i))
                    ax.arrow(
                        best_physical_coords[i, 0],
                        best_physical_coords[i, 1],
                        dx,
                        dy,
                        head_width=0.3,
                        head_length=0.3,
                        fc=arrow_color,
                        ec=arrow_color,
                        alpha=0.6,
                        length_includes_head=True,
                        zorder=4,
                        linewidth=1,
                    )

                ax.scatter(
                    best_physical_coords[0, 0],
                    best_physical_coords[0, 1],
                    c="#8a2be2",
                    s=260,
                    marker="^",
                    label="Start Position",
                    edgecolors="white",
                    linewidths=2,
                    zorder=6,
                )
                ax.scatter(
                    best_physical_coords[-1, 0],
                    best_physical_coords[-1, 1],
                    c="#d62728",
                    s=360,
                    marker="*",
                    label="Final Position",
                    edgecolors="white",
                    linewidths=2,
                    zorder=6,
                )
                plt.colorbar(scatter, ax=ax, label="Iteration")

            ax.set_xlabel("X (m)", fontsize=12)
            ax.set_ylabel("Y (m)", fontsize=12)
            ax.set_title(
                f"{self.building_name} - Building Floor Plan with Optimization Trajectory (Original Map)",
                fontsize=14,
                fontweight="bold",
            )
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.legend(loc="best", fontsize=10)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            if save_prefix:
                save_file = os.path.join(
                    save_dir, f"{save_prefix}_11_building_floor_plan_trajectory.png"
                )
                plt.savefig(save_file, dpi=300, bbox_inches="tight")
                print(f"Figure 11 saved: {save_file}")
            plt.close()
        except Exception as e:
            print(f"Warning: Failed to plot building floor plan: {e}")

    def save_results(self, results: Dict, save_path: str):
        """保存优化结果到 JSON 文件（格式与原始版本完全一致）"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 使用最后一次 diffusion 的结果来构建与原始版本一致的保存格式
        if 'outer_iteration_results' in results and len(results['outer_iteration_results']) > 0:
            last_diffusion_results = results['outer_iteration_results'][-1]['diffusion_results']
            history = last_diffusion_results.get('history', {})
            final_particles = last_diffusion_results.get('final_particles')
            final_coverage = last_diffusion_results.get('final_coverage')
            n_iterations = last_diffusion_results.get('n_iterations', 0)
            converged = last_diffusion_results.get('converged', False)
        else:
            history = results.get('history', {})
            final_particles = results.get('final_particles')
            final_coverage = results.get('final_coverage')
            n_iterations = results.get('n_iterations', 0)
            converged = results.get('converged', False)
        
        # 构建迭代记录（与原始版本格式一致）
        iteration_records = []
        if 'iterations' in history and 'best_positions' in history:
            for i in range(len(history['iterations'])):
                iteration_num = history['iterations'][i]
                pos_norm = history['best_positions'][i]
                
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
                    "iteration": iteration_num,
                    "best_coverage": float(history['best_coverage'][i]),
                    "mean_coverage": float(history['mean_coverage'][i]),
                    "std_coverage": float(history['std_coverage'][i]),
                    "position_normalized": pos_norm_list,
                    "position_physical": physical_list,
                }
                iteration_records.append(iteration_record)
        
        # 构建保存数据（与原始版本格式完全一致）
        save_data = {
            "best_position": results["best_position"].tolist() if results["best_position"] is not None else None,
            "best_coverage": float(results["best_coverage"]) if results["best_coverage"] is not None else None,
            # raytracer 真实覆盖率（如果有）
            "raytracer_best_coverage": float(results.get("raytracer_best_coverage"))
            if results.get("raytracer_best_coverage") is not None else None,
            "n_iterations": n_iterations,
            "converged": converged,
            "optimization_time": datetime.now().isoformat(),
            "optimization_time_seconds": results.get("optimization_time_seconds", 0.0),
            "optimization_time_formatted": results.get(
                "optimization_time_formatted", "N/A"
            ),
            "target_coverage": results.get("target_coverage"),
            "target_reached": results.get("target_reached", False),
            "final_particles": final_particles.tolist() if final_particles is not None and hasattr(final_particles, 'tolist') else (final_particles if final_particles is not None else None),
            "final_coverage": final_coverage.tolist() if final_coverage is not None and hasattr(final_coverage, 'tolist') else (final_coverage if final_coverage is not None else None),
            "history": {
                "iterations": iteration_records,
                # 每轮 raytracer 覆盖率历史（如果有）
                "raytracer_coverage": history.get("raytracer_coverage", [])
            },
        }
        
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        
        print(f"Optimization results saved: {save_path}")
        print(
            f"  - Recorded {len(iteration_records)} iterations with complete data "
            f"(normalized + physical coordinates)"
        )

    def save_final_ap_data(self, results: Dict, building_name: str, save_path: str):
        """保存最终最佳 AP 数据"""
        final_best_position_norm = results["best_position"]
        final_best_coverage = results["best_coverage"]
        final_best_position_physical = self._normalize_to_physical_coords(
            final_best_position_norm
        )
        final_best_position_pixel = None
        if final_best_position_physical is not None and self.building_details is not None:
            final_best_position_pixel = self._physical_to_pixel_coords(
                final_best_position_physical, use_original_image=True
            )

        data_to_save = {
            "building": building_name if building_name else "unknown",
            "ap_type": "optimized_ap",
            "ap_index": 0,
            "coverage_rate": float(final_best_coverage),
            "X_physical": float(final_best_position_physical[0])
            if final_best_position_physical is not None
            else None,
            "Y_physical": float(final_best_position_physical[1])
            if final_best_position_physical is not None
            else None,
            "x_indoor_norm": float(final_best_position_norm[0]),
            "y_indoor_norm": float(final_best_position_norm[1]),
            "pixel_x": int(final_best_position_pixel[0])
            if final_best_position_pixel is not None
            else None,
            "pixel_y": int(final_best_position_pixel[1])
            if final_best_position_pixel is not None
            else None,
        }

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(data_to_save, f, indent=2, ensure_ascii=False)

        print(f"Final best AP data saved: {save_path}")

    def plot_iteration_best_trajectory(self, results: Dict, save_path: str = None):
        """绘制每轮迭代最佳部署轨迹（支持多 AP，用颜色表示迭代进度）"""
        # 使用最后一次 diffusion 的结果
        if 'outer_iteration_results' in results and len(results['outer_iteration_results']) > 0:
            last_diffusion_results = results['outer_iteration_results'][-1]['diffusion_results']
            history = last_diffusion_results.get('history', {})
        else:
            history = results.get('history', {})
        
        best_positions = np.array(history.get('best_positions', []))  # [T, 2*num_ap] 或 [T, 2]
        best_coverage = np.array(history.get('best_coverage', []))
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
    
    def generate_verification_report(self, results: Dict, save_path: str = None):
        """生成验证报告（格式与原始版本完全一致）"""
        print(f"\n=== 生成验证报告 ===")
        
        # 使用最后一次 diffusion 的结果
        if 'outer_iteration_results' in results and len(results['outer_iteration_results']) > 0:
            last_diffusion_results = results['outer_iteration_results'][-1]['diffusion_results']
            initial_particles = last_diffusion_results.get('initial_particles')
            final_particles = last_diffusion_results.get('final_particles')
            final_coverage = last_diffusion_results.get('final_coverage')
            n_iterations = last_diffusion_results.get('n_iterations', 0)
            converged = last_diffusion_results.get('converged', False)
            last_history = last_diffusion_results.get('history', {})
        else:
            initial_particles = results.get('initial_particles')
            final_particles = results.get('final_particles')
            final_coverage = results.get('final_coverage')
            n_iterations = results.get('n_iterations', 0)
            converged = results.get('converged', False)
            last_history = results.get('history', {})
        
        if initial_particles is None or final_particles is None:
            print("Warning: 缺少初始或最终粒子数据")
            return None
        
        initial_coverage = self.predict_coverage(torch.tensor(initial_particles, device=self.device)).cpu().numpy()
        
        # 计算 convergence_rate（与原始版本一致）
        convergence_rate = 1.0
        if converged and 'iterations' in last_history and len(last_history['iterations']) > 0:
            convergence_rate = float(n_iterations / len(last_history['iterations']))
        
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
                'converged': converged,
                'iterations': n_iterations,
                'convergence_rate': convergence_rate
            }
        }
        
        print(f"\n=== Diffusion Model (with Gradient Guidance) Optimization Verification Report ===")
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
        if results['best_position'] is not None:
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
                f.write("Diffusion Model (with Gradient Guidance) AP Position Optimization Verification Report\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Optimization Parameters:\n")
                f.write(f"  Number of Particles: {len(initial_particles)}\n")
                f.write(f"  Diffusion Steps: {n_iterations}\n")
                f.write(f"  Converged: {'Yes' if converged else 'No'}\n")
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
                if results['best_position'] is not None:
                    f.write(f"  Normalized Coordinates: ({results['best_position'][0]:.4f}, {results['best_position'][1]:.4f})\n")
                f.write(f"  Coverage: {results['best_coverage']:.4f}\n")
                f.write(f"\nOptimization History:\n")
                if 'iterations' in last_history and 'best_coverage' in last_history:
                    for i, (iter_num, best_cov, mean_cov, std_cov) in enumerate(zip(
                        last_history['iterations'],
                        last_history['best_coverage'],
                        last_history['mean_coverage'],
                        last_history['std_coverage']
                    )):
                        f.write(f"  Iteration {iter_num}: Best={best_cov:.4f}, Mean={mean_cov:.4f}, Std={std_cov:.4f}\n")
            print(f"Verification report saved: {save_path}")
        
        return stats

# ===== 关键参数统一配置（推荐直接在这里修改） =====
# 你可以在这里一次性设置本脚本的主要参数，
# 后面的 argparse 默认值会全部引用这些常量。
DEFAULT_BUILDING_NAME = "B2"
DEFAULT_AP_MODE = "3ap"

# Diffusion + Gradient 特有参数
DEFAULT_MAX_OUTER_ITERATIONS = 10
DEFAULT_N_PARTICLES = 10
DEFAULT_N_DIFFUSION_STEPS = 100
DEFAULT_NUM_SAMPLES_PER_STEP = 10
DEFAULT_TEMPERATURE = 1.0
DEFAULT_BETA0 = 1e-4
DEFAULT_BETAT = 5e-2
DEFAULT_CONSTRAINT_PENALTY = 10.0
DEFAULT_TARGET_COVERAGE = 0.65  
DEFAULT_PRED_TARGET_COVERAGE = 0.65
DEFAULT_CONVERGENCE_THRESHOLD = 1e-4
DEFAULT_GRAD_STEP_SIZE = 0.05
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_GRADIENT_WEIGHT = 0.3
DEFAULT_N_RUNS = 10
DEFAULT_THRESHOLD = 80.0

DEFAULT_OUTPUT_DIR = "building_analysis/results"
DEFAULT_DEVICE = "cpu"  # 'auto', 'cpu', 或 'cuda'


def main():
    """主函数 - 可以直接运行
    
    使用示例（最简单的方式）：
        python building_analysis/diffusion_optimizer_grad_guided_iterative.py --building_name B30 --ap_mode 8ap
    
    或者在代码中直接修改上面的 DEFAULT_* 常量，然后直接运行：
        python building_analysis/diffusion_optimizer_grad_guided_iterative.py
    
    所有路径将自动推断：
        - 数据路径: building_analysis/datasets/{ap_mode}/{building_name}
        - 模型路径: building_analysis/models/{building_name}_{ap_mode}/coverage_regressor.pt
        - 输出路径: building_analysis/results/{building_name}_{date}_{ap_mode}_grad_iterative/
    """
    parser = argparse.ArgumentParser(description='Iterative Diffusion Model (with gradient guidance) method for optimizing AP positions')
    parser.add_argument('--building_name', type=str, default=DEFAULT_BUILDING_NAME,
                       help=f'Building name (e.g., B30). Default: {DEFAULT_BUILDING_NAME}')
    parser.add_argument('--ap_mode', type=str, default=DEFAULT_AP_MODE,
                       help=f'AP mode (e.g., 8ap, 4ap, 12ap). Default: {DEFAULT_AP_MODE}')
    
    # 可选的高级参数（通常不需要设置）
    parser.add_argument('--data_root', type=str, default=None,
                       help='Dataset root directory. Auto-detected from building_name and ap_mode if not provided.')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Model path. Auto-detected from building_name and ap_mode if not provided.')
    
    # 外层迭代参数
    parser.add_argument('--max_outer_iterations', type=int, default=DEFAULT_MAX_OUTER_ITERATIONS,
                       help=f'Maximum number of outer iterations. Default: {DEFAULT_MAX_OUTER_ITERATIONS}')
    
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
    parser.add_argument('--convergence_threshold', type=float, default=DEFAULT_CONVERGENCE_THRESHOLD,
                       help=f'收敛阈值. Default: {DEFAULT_CONVERGENCE_THRESHOLD}')
    parser.add_argument('--n_runs', type=int, default=DEFAULT_N_RUNS,
                       help=f'Number of experimental runs. Each run will be saved in a separate numbered folder. Default: {DEFAULT_N_RUNS}')
    
    # 梯度指引相关参数（本脚本始终启用梯度指引，不提供关闭选项）
    parser.add_argument('--grad_step_size', type=float, default=DEFAULT_GRAD_STEP_SIZE,
                       help=f'Gradient guidance step size. Default: {DEFAULT_GRAD_STEP_SIZE}')
    parser.add_argument('--max_grad_norm', type=float, default=DEFAULT_MAX_GRAD_NORM,
                       help=f'Max gradient norm for guidance (for clipping). Default: {DEFAULT_MAX_GRAD_NORM}')
    parser.add_argument('--gradient_weight', type=float, default=DEFAULT_GRADIENT_WEIGHT,
                       help=f'Gradient weight for gradient-guided noise (0.0=纯随机, 1.0=纯梯度). Default: {DEFAULT_GRADIENT_WEIGHT}')
    
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR,
                       help=f'Output directory. Default: {DEFAULT_OUTPUT_DIR}')
    parser.add_argument('--device', type=str, default=DEFAULT_DEVICE,
                       help=f'Computing device (auto/cpu/cuda). Default: {DEFAULT_DEVICE}')
    parser.add_argument('--custom_positions', type=str, default="",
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
    print("带外层迭代的梯度指引扩散模型优化器 - 自动路径推断")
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
    optimizer = DiffusionOptimizerGradGuidedIterative(model, indoor_space_df, building_name=building_name, device=device, threshold=args.threshold)
    
    # 创建输出目录（自动检测已有序号，创建新的序号文件夹）
    date_str = datetime.now().strftime('%Y%m%d')
    # 使用之前从模型中获取的 num_ap（已在上面定义）
    output_folder = f'{building_name}_{date_str}_{num_ap}ap'
    output_base = os.path.join(args.output_dir, output_folder)
    os.makedirs(output_base, exist_ok=True)
    
    # 运行多次实验
    print(f"\n{'='*60}")
    print(f"开始运行 {args.n_runs} 次 带外层迭代的梯度指引 Diffusion 优化实验")
    print(f"{'='*60}")
    print(f"每次实验配置：")
    print(f"  - 最大外层迭代次数: {args.max_outer_iterations}")
    print(f"  - 每次外层迭代的 diffusion 步数: {args.n_diffusion_steps}")
    print(f"  - 粒子数量: {args.n_particles}")
    print(f"  - 每步采样数: {args.num_samples_per_step}")
    print(f"{'='*60}")
    
    all_results = []
    for run_idx in range(args.n_runs):
        print(f"\n{'='*60}")
        print(f"实验运行 {run_idx + 1}/{args.n_runs}")
        print(f"{'='*60}")
        
        # 检测已有的diffusion_grad_XX文件夹，找到最大序号
        # 支持两种格式：diffusion_grad_XX 和 diffusion_grad_XX_Nap（N为AP数量）
        existing_dirs = []
        if os.path.exists(output_base):
            for item in os.listdir(output_base):
                item_path = os.path.join(output_base, item)
                if os.path.isdir(item_path) and item.startswith('diffusion_grad_'):
                    try:
                        # 提取序号（diffusion_grad_01 -> 1, diffusion_grad_02 -> 2, diffusion_grad_01_2ap -> 1）
                        parts = item.split('_')
                        seq_num = int(parts[2])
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
        method_images_dir = os.path.join(output_base, f'diffusion_grad_{next_seq:02d}_{num_ap}ap')
        os.makedirs(method_images_dir, exist_ok=True)
        print(f"📁 结果将保存到: {method_images_dir}")
        
        # 运行带外层迭代的梯度指引Diffusion优化
        print(f"\n=== 使用优化方法: Diffusion + Gradient guidance (with outer iterations) ===")
        results = optimizer.optimize(
            max_outer_iterations=args.max_outer_iterations,
            n_particles=args.n_particles,
            n_diffusion_steps=args.n_diffusion_steps,
            num_samples_per_step=args.num_samples_per_step,
            temperature=args.temperature,
            convergence_threshold=args.convergence_threshold,
            custom_positions=custom_positions if run_idx == 0 else None,  # 仅第一次运行使用自定义位置
            beta0=args.beta0,
            betaT=args.betaT,
            constraint_penalty=args.constraint_penalty,
            target_coverage=args.target_coverage,
            pred_target_coverage=args.pred_target_coverage,
            grad_step_size=args.grad_step_size,
            use_grad_guidance=True,
            max_grad_norm=args.max_grad_norm,
            gradient_weight=args.gradient_weight,
        )
        
        # 可视化和保存结果
        viz_path = os.path.join(method_images_dir, 'diffusion_grad_optimization.png')
        optimizer.visualize_optimization(results, viz_path)
        
        results_path = os.path.join(method_images_dir, 'diffusion_grad_results.json')
        optimizer.save_results(results, results_path)
        
        report_path = os.path.join(method_images_dir, 'verification_report.txt')
        stats = optimizer.generate_verification_report(results, report_path)
        
        trajectory_path = os.path.join(method_images_dir, 'iteration_best_trajectory.png')
        optimizer.plot_iteration_best_trajectory(results, trajectory_path)
        
        final_ap_data_path = os.path.join(method_images_dir, 'diffusion_grad_final_best_ap_data.json')
        optimizer.save_final_ap_data(results, building_name, final_ap_data_path)
        
        print(f"\n=== 优化完成 (Run {run_idx + 1}/{args.n_runs}) ===")
        if results['best_position'] is not None:
            print(f"最佳位置: {results['best_position']}")
        print(f"最佳预测覆盖率: {results['best_coverage']:.4f}" if results['best_coverage'] is not None else "N/A")
        if results.get('raytracer_best_coverage') is not None:
            print(f"最佳真实覆盖率: {results['raytracer_best_coverage']:.4f}")
        if stats:
            print(f"相对改进: {stats['improvement']['relative_improvement']:.2f}%")
        print(f"所有结果已保存到: {method_images_dir}")
        
        # 保存本次运行的结果用于后续统计
        all_results.append({
            'run': run_idx + 1,
            'best_coverage': results['best_coverage'],
            'raytracer_best_coverage': results.get('raytracer_best_coverage'),
            'best_position': results['best_position'],
            'best_outer_iteration': results.get('best_outer_iteration'),
            'n_outer_iterations': results.get('n_outer_iterations', 0),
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
            best_outer = result.get('best_outer_iteration', 'N/A')
            n_outer = result.get('n_outer_iterations', 0)
            print(f"运行 {result['run']}: 预测覆盖率={result['best_coverage']:.4f}, "
                  f"真实覆盖率={ray_cov_str}, "
                  f"外层迭代={n_outer}/{args.max_outer_iterations} (最佳来自第{best_outer}次), "
                  f"位置={result['best_position']}, "
                  f"时间={result['optimization_time']:.2f}秒, "
                  f"目标达成={'是' if result['target_reached'] else '否'}")
        
        # 统计信息
        coverages = [r['best_coverage'] for r in all_results if r['best_coverage'] is not None]
        ray_coverages = [r.get('raytracer_best_coverage') for r in all_results if r.get('raytracer_best_coverage') is not None]
        times = [r['optimization_time'] for r in all_results]
        n_outer_iters = [r.get('n_outer_iterations', 0) for r in all_results]
        print(f"\n统计信息:")
        if coverages:
            print(f"  模型预测覆盖率: 最高={max(coverages):.4f}, 最低={min(coverages):.4f}, 平均={np.mean(coverages):.4f}, 标准差={np.std(coverages):.4f}")
        if ray_coverages:
            print(f"  Raytracer真实覆盖率: 最高={max(ray_coverages):.4f}, 最低={min(ray_coverages):.4f}, 平均={np.mean(ray_coverages):.4f}, 标准差={np.std(ray_coverages):.4f}")
        if times:
            print(f"  优化时间: 最长={max(times):.2f}秒, 最短={min(times):.2f}秒, 平均={np.mean(times):.2f}秒")
        if n_outer_iters:
            print(f"  实际外层迭代次数: 最多={max(n_outer_iters)}, 最少={min(n_outer_iters)}, 平均={np.mean(n_outer_iters):.1f}")
        print(f"  目标达成次数（基于真实覆盖率）: {sum(1 for r in all_results if r['target_reached'])}/{args.n_runs}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()


