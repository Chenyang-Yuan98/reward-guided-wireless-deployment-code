#!/usr/bin/env python3
"""
Bayesian/TuRBO AP 位置优化 baseline（离散候选版）。

核心设计：
1. 目标函数：CoverageRegressor 预测覆盖率（与 diffusion/greedy 一致）
2. 搜索空间：indoor_space_normalized.csv 离散候选点
3. 代理模型：Gaussian Process Regressor
4. 采集函数：Expected Improvement (EI)
5. TuRBO 机制：局部信任域（Trust Region）+ 成功扩域/失败缩域 + 可重启
6. raytracer：仅用于真实性能评估与目标判定（可选 always / after_pred_target）
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
except ImportError as e:
    raise ImportError(
        "缺少 scikit-learn。请先安装：`pip install scikit-learn` 或 `conda install scikit-learn`"
    ) from e

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from optimization_base import OptimizationBase
from diffusion_optimizer import load_model, load_indoor_space_data

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _normal_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    # 数值稳定的正态 CDF 近似（避免额外 scipy 依赖）
    # 使用 erf 近似：Phi(z)=0.5*(1+erf(z/sqrt(2)))
    # numpy 没有向量化 erf 的稳定实现时可通过 np.vectorize(math.erf)
    import math

    erf_vec = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf_vec(z / np.sqrt(2.0)))


class BayesianOptimizer:
    """离散候选空间上的 Bayesian Optimization（TuRBO 风格）。"""

    def __init__(self, model, indoor_space_df, building_name=None, device="cpu", threshold=80.0):
        self.model = model
        self.indoor_space_df = indoor_space_df
        self.building_name = building_name
        self.device = device
        self.threshold = threshold

        self.ap_coord_dim = getattr(self.model, "ap_coord_dim", 2)
        if self.ap_coord_dim % 2 != 0:
            raise ValueError(f"模型的 ap_coord_dim 必须是 2 的倍数，当前为 {self.ap_coord_dim}")
        self.num_ap = self.ap_coord_dim // 2

        self.indoor_coords = torch.tensor(
            indoor_space_df[["x_indoor_norm", "y_indoor_norm"]].values, dtype=torch.float32
        ).to(device)

        indoor_physical_coords = self.indoor_space_df[["X_physical", "Y_physical"]].values
        self.x_min_physical = float(indoor_physical_coords[:, 0].min())
        self.x_max_physical = float(indoor_physical_coords[:, 0].max())
        self.y_min_physical = float(indoor_physical_coords[:, 1].min())
        self.y_max_physical = float(indoor_physical_coords[:, 1].max())

        self.building_details = None
        if building_name:
            try:
                project_root = os.path.dirname(current_dir)
                if project_root not in sys.path:
                    sys.path.insert(0, project_root)
                from utils.floor_plan_util import Building

                building = Building(building_name)
                self.building_details = building.building_details
            except Exception as e:
                print(f"Warning: Failed to load building details for {building_name}: {e}")

        print("Bayesian optimizer initialized")
        print(f"Indoor space points: {len(self.indoor_coords)}")
        print(f"Bayesian optimization for {self.num_ap} AP(s) (ap_coord_dim={self.ap_coord_dim})")
        print(f"Coverage threshold: {self.threshold} dB")

    def predict_coverage(self, ap_coords: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            batch_size = ap_coords.size(0)
            indoor_coords_batch = self.indoor_coords.unsqueeze(0).expand(batch_size, -1, -1)
            coverage = self.model(ap_coords, indoor_coords_batch)
            return coverage

    def _canonicalize_deployment(self, deployment: np.ndarray) -> np.ndarray:
        if self.num_ap <= 1:
            return deployment
        coords = deployment.reshape(self.num_ap, 2)
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        return coords[order].reshape(-1)

    def _deployment_key(self, deployment: np.ndarray, decimals: int = 6) -> Tuple[float, ...]:
        return tuple(np.round(deployment.astype(np.float64), decimals=decimals).tolist())

    def _sample_random_deployments(
        self,
        n_samples: int,
        rng: np.random.Generator,
        avoid: Optional[set] = None,
        max_tries_factor: int = 20,
    ) -> np.ndarray:
        indoor_np = self.indoor_coords.detach().cpu().numpy()
        n_points = len(indoor_np)
        results: List[np.ndarray] = []
        tries = 0
        max_tries = max(n_samples * max_tries_factor, 200)
        avoid = avoid or set()

        while len(results) < n_samples and tries < max_tries:
            tries += 1
            replace = self.num_ap > n_points
            idx = rng.choice(n_points, size=self.num_ap, replace=replace)
            dep = indoor_np[idx].reshape(-1)
            dep = self._canonicalize_deployment(dep)
            k = self._deployment_key(dep)
            if k in avoid:
                continue
            avoid.add(k)
            results.append(dep)

        if len(results) == 0:
            # 兜底：至少返回一个随机样本
            replace = self.num_ap > n_points
            idx = rng.choice(n_points, size=self.num_ap, replace=replace)
            dep = self._canonicalize_deployment(indoor_np[idx].reshape(-1))
            results.append(dep)

        return np.stack(results, axis=0).astype(np.float32)

    def _normalize_to_physical_coords(self, norm_coords):
        x_physical = norm_coords[0] * (self.x_max_physical - self.x_min_physical) + self.x_min_physical
        y_physical = norm_coords[1] * (self.y_max_physical - self.y_min_physical) + self.y_min_physical
        return np.array([x_physical, y_physical])

    def _evaluate_with_raytracer(self, best_position_norm, threshold: float = None):
        if threshold is None:
            threshold = self.threshold
        if best_position_norm is None:
            return None
        if self.building_name is None:
            return None
        try:
            project_root = os.path.dirname(current_dir)
            if project_root not in sys.path:
                sys.path.insert(0, project_root)
            if current_dir not in sys.path:
                sys.path.insert(0, current_dir)
            from custom_ap_calculator import CustomAPCalculator

            pos_array = np.array(best_position_norm, dtype=np.float32).reshape(self.num_ap, 2)
            physical_list = []
            for k in range(pos_array.shape[0]):
                phys = self._normalize_to_physical_coords(pos_array[k])
                if phys is not None:
                    physical_list.append([float(phys[0]), float(phys[1])])
            if len(physical_list) == 0:
                return None

            if not hasattr(self, "_raytracer_calculator") or self._raytracer_calculator is None:
                self._raytracer_calculator = CustomAPCalculator(self.building_name)
            calc = self._raytracer_calculator

            ap_locations = [[x, y, 2.0] for (x, y) in physical_list]
            result = calc.calculate_coverage(ap_locations, threshold=threshold)
            if result is None:
                return None
            coverage_percent = result.get("coverage", None)
            if coverage_percent is None:
                return None
            return float(coverage_percent) / 100.0
        except Exception as e:
            print(f"Warning: raytracer 真实覆盖率评估失败: {e}")
            return None

    def _fit_gp(self, X: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
        d = X.shape[1]
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(length_scale=np.ones(d), length_scale_bounds=(1e-3, 1e3))
            + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-8, 1e-2))
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=1,
            random_state=0,
        )
        gp.fit(X, y)
        return gp

    def _expected_improvement(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        best_y: float,
        xi: float = 0.01,
    ) -> np.ndarray:
        sigma_safe = np.maximum(sigma, 1e-12)
        improvement = mu - best_y - xi
        z = improvement / sigma_safe
        ei = improvement * _normal_cdf(z) + sigma_safe * _normal_pdf(z)
        ei[sigma < 1e-12] = 0.0
        return ei

    def _is_valid_deployment(self, deployment: np.ndarray, min_ap_distance_norm: float) -> bool:
        """检查 AP 最小间距约束。"""
        if self.num_ap <= 1 or min_ap_distance_norm <= 0:
            return True
        coords = deployment.reshape(self.num_ap, 2)
        for i in range(self.num_ap):
            for j in range(i + 1, self.num_ap):
                d = float(np.linalg.norm(coords[i] - coords[j]))
                if d < min_ap_distance_norm:
                    return False
        return True

    def _sample_local_deployments(
        self,
        center: np.ndarray,
        n_samples: int,
        trust_radius_norm: float,
        n_mutate_aps: int,
        rng: np.random.Generator,
        min_ap_distance_norm: float,
        avoid: Optional[set] = None,
        max_tries_factor: int = 30,
    ) -> np.ndarray:
        """围绕当前中心部署采样局部候选（离散点上）。"""
        center = center.reshape(self.num_ap, 2)
        indoor_np = self.indoor_coords.detach().cpu().numpy()
        n_points = indoor_np.shape[0]
        avoid = avoid or set()
        results: List[np.ndarray] = []

        # 为每个 AP 预计算局部候选索引（半径过滤，兜底最近点）
        local_idx_per_ap: List[np.ndarray] = []
        for k in range(self.num_ap):
            d = np.linalg.norm(indoor_np - center[k][None, :], axis=1)
            idx = np.where(d <= trust_radius_norm)[0]
            if idx.size == 0:
                k_near = min(64, n_points)
                idx = np.argpartition(d, k_near - 1)[:k_near]
            local_idx_per_ap.append(idx)

        max_tries = max(n_samples * max_tries_factor, 300)
        tries = 0
        while len(results) < n_samples and tries < max_tries:
            tries += 1
            dep = center.copy()
            m = max(1, min(self.num_ap, n_mutate_aps))
            mutate_aps = rng.choice(self.num_ap, size=m, replace=False)
            for k in mutate_aps:
                idx_pool = local_idx_per_ap[k]
                pick = int(rng.choice(idx_pool))
                dep[k] = indoor_np[pick]
            dep_flat = self._canonicalize_deployment(dep.reshape(-1))
            if not self._is_valid_deployment(dep_flat, min_ap_distance_norm):
                continue
            key = self._deployment_key(dep_flat)
            if key in avoid:
                continue
            avoid.add(key)
            results.append(dep_flat.astype(np.float32))

        if len(results) == 0:
            # 兜底至少返回中心点
            center_flat = self._canonicalize_deployment(center.reshape(-1))
            if self._is_valid_deployment(center_flat, min_ap_distance_norm):
                results.append(center_flat.astype(np.float32))
            else:
                # 再兜底一个随机点
                dep = self._sample_random_deployments(1, rng, avoid=avoid)[0]
                results.append(dep.astype(np.float32))

        return np.stack(results, axis=0)

    def optimize(
        self,
        n_init_points: int = 10,
        n_bayes_iterations: int = 50,
        n_acq_candidates: int = 3000,
        candidate_sampling_seed: Optional[int] = None,
        target_coverage: Optional[float] = None,
        pred_target_coverage: Optional[float] = None,
        raytracer_eval_mode: str = "always",
        ei_xi: float = 0.01,
        trust_radius_init: float = 0.12,
        trust_radius_min: float = 0.01,
        trust_radius_max: float = 0.5,
        trust_expand_factor: float = 1.6,
        trust_shrink_factor: float = 0.5,
        turbo_success_tolerance: int = 3,
        turbo_failure_tolerance: int = 5,
        n_local_candidates: int = 2000,
        n_global_candidates: int = 400,
        n_mutate_aps_local: int = 1,
        min_ap_distance_norm: float = 0.0,
        max_gp_train_size: int = 300,
    ) -> Dict:
        start_time = time.time()
        rng = np.random.default_rng(candidate_sampling_seed)

        print("\n=== 开始 Bayesian Optimization (TuRBO) ===")
        print(f"初始点数: {n_init_points}")
        print(f"BO迭代数: {n_bayes_iterations}")
        print(f"每轮采集候选总数: {n_acq_candidates}")
        print(
            f"TuRBO参数: r0={trust_radius_init}, r_min={trust_radius_min}, "
            f"r_max={trust_radius_max}, expand={trust_expand_factor}, shrink={trust_shrink_factor}"
        )
        print(f"EI xi: {ei_xi}")
        print(f"raytracer评估模式: {raytracer_eval_mode}")
        if target_coverage is not None:
            print(f"真实覆盖率目标 (raytracer): {target_coverage:.4f}")
        if pred_target_coverage is not None:
            print(f"预测覆盖率目标 (模型输出): {pred_target_coverage:.4f}")

        history = OptimizationBase.initialize_optimization_history()
        best_coverage, best_position, _ = OptimizationBase.initialize_best_tracking()
        best_ray_coverage = None
        raytracer_convergence_iteration: Optional[int] = None
        pred_target_convergence_iteration: Optional[int] = None
        target_reached = False
        pred_target_reached = False

        X_list: List[np.ndarray] = []
        y_list: List[float] = []
        evaluated = set()
        trust_radius = float(trust_radius_init)
        success_count = 0
        failure_count = 0
        restart_count = 0

        # 初始样本
        X_init = self._sample_random_deployments(n_init_points, rng, avoid=evaluated)
        if min_ap_distance_norm > 0:
            filtered = [x for x in X_init if self._is_valid_deployment(x, min_ap_distance_norm)]
            if len(filtered) == 0:
                filtered = [X_init[0]]
            X_init = np.stack(filtered, axis=0).astype(np.float32)
        X_init_t = torch.tensor(X_init, dtype=torch.float32, device=self.device)
        y_init = self.predict_coverage(X_init_t).squeeze().detach().cpu().numpy()
        if np.ndim(y_init) == 0:
            y_init = np.array([float(y_init)], dtype=np.float32)

        for i in range(X_init.shape[0]):
            X_list.append(X_init[i].copy())
            y_list.append(float(y_init[i]))

        best_idx_init = int(np.argmax(y_init))
        best_coverage = float(y_init[best_idx_init])
        best_position = X_init[best_idx_init].copy()
        center = best_position.copy()

        # 历史初始记录
        OptimizationBase.record_iteration_history(
            history=history,
            iteration=0,
            max_coverage=best_coverage,
            mean_coverage=float(np.mean(y_init)),
            std_coverage=float(np.std(y_init)),
            best_pos=best_position.copy(),
            particles=torch.tensor(best_position[None, :], dtype=torch.float32, device=self.device),
            weights=np.array([1.0], dtype=np.float32),
            best_position=best_position.copy(),
            best_coverage=best_coverage,
        )
        print(f"初始最佳预测覆盖率: {best_coverage:.4f}")

        for bo_iter in range(1, n_bayes_iterations + 1):
            X_all = np.asarray(X_list, dtype=np.float64)
            y_all = np.asarray(y_list, dtype=np.float64)

            # GP 训练子集（避免 O(n^3) 失控）
            if X_all.shape[0] > max_gp_train_size:
                best_idx = int(np.argmax(y_all))
                all_idx = np.arange(X_all.shape[0])
                rest = np.delete(all_idx, best_idx)
                pick_rest_n = max_gp_train_size - 1
                picked_rest = rng.choice(rest, size=pick_rest_n, replace=False)
                train_idx = np.concatenate([[best_idx], picked_rest])
                X = X_all[train_idx]
                y = y_all[train_idx]
            else:
                X = X_all
                y = y_all

            # TuRBO 候选：局部 + 全局
            local_n = min(n_local_candidates, n_acq_candidates)
            global_n = min(n_global_candidates, max(0, n_acq_candidates - local_n))
            X_local = self._sample_local_deployments(
                center=center,
                n_samples=local_n,
                trust_radius_norm=trust_radius,
                n_mutate_aps=n_mutate_aps_local,
                rng=rng,
                min_ap_distance_norm=min_ap_distance_norm,
                avoid=None,
            )
            if global_n > 0:
                X_global = self._sample_random_deployments(global_n, rng, avoid=None)
                X_cand = np.concatenate([X_local, X_global], axis=0)
            else:
                X_cand = X_local

            if len(np.unique(y)) >= 2 and X.shape[0] >= 3:
                gp = self._fit_gp(X, y)
                mu, sigma = gp.predict(X_cand, return_std=True)
                ei = self._expected_improvement(mu, sigma, best_y=float(np.max(y)), xi=ei_xi)
                pick_idx = int(np.argmax(ei))
            else:
                # 早期样本太少时退化为随机提议
                pick_idx = int(rng.integers(0, X_cand.shape[0]))

            x_next = X_cand[pick_idx].astype(np.float32)
            x_key = self._deployment_key(x_next)
            # 避免重复评估
            if x_key in evaluated:
                # 简单回退：从候选中找第一个未评估点
                found = False
                for j in range(X_cand.shape[0]):
                    k = self._deployment_key(X_cand[j])
                    if k not in evaluated:
                        x_next = X_cand[j].astype(np.float32)
                        x_key = k
                        found = True
                        break
                if not found:
                    x_next = self._sample_random_deployments(1, rng, avoid=evaluated)[0]
                    x_key = self._deployment_key(x_next)

            evaluated.add(x_key)
            prev_best = best_coverage
            y_next = float(
                self.predict_coverage(
                    torch.tensor(x_next[None, :], dtype=torch.float32, device=self.device)
                )
                .squeeze()
                .item()
            )

            X_list.append(x_next.copy())
            y_list.append(y_next)

            if y_next > best_coverage:
                best_coverage = y_next
                best_position = x_next.copy()
                center = best_position.copy()

            if pred_target_coverage is not None and y_next >= pred_target_coverage:
                pred_target_reached = True
                if pred_target_convergence_iteration is None:
                    pred_target_convergence_iteration = bo_iter

            # 记录历史（仅记录本轮采样点，控制体积）
            OptimizationBase.record_iteration_history(
                history=history,
                iteration=bo_iter,
                max_coverage=y_next,
                mean_coverage=float(np.mean(y_list)),
                std_coverage=float(np.std(y_list)),
                best_pos=x_next.copy(),
                particles=torch.tensor(x_next[None, :], dtype=torch.float32, device=self.device),
                weights=np.array([1.0], dtype=np.float32),
                best_position=best_position.copy(),
                best_coverage=best_coverage,
            )

            # raytracer 评估门控
            ray_cov = None
            should_eval_raytracer = False
            if target_coverage is not None and x_next is not None:
                if raytracer_eval_mode == "always":
                    should_eval_raytracer = True
                elif raytracer_eval_mode == "after_pred_target":
                    should_eval_raytracer = pred_target_reached
                else:
                    raise ValueError(
                        f"Unknown raytracer_eval_mode: {raytracer_eval_mode}. "
                        f"Use 'always' or 'after_pred_target'."
                    )

            if should_eval_raytracer:
                ray_cov = self._evaluate_with_raytracer(x_next, threshold=self.threshold)
                if "raytracer_coverage" not in history:
                    history["raytracer_coverage"] = []
                history["raytracer_coverage"].append(ray_cov)
                if ray_cov is not None:
                    if best_ray_coverage is None or ray_cov > best_ray_coverage:
                        best_ray_coverage = ray_cov
                    if ray_cov >= target_coverage:
                        target_reached = True
                        if raytracer_convergence_iteration is None:
                            raytracer_convergence_iteration = bo_iter

            # TuRBO 伸缩逻辑（以预测覆盖率提升为准）
            improved = (best_coverage > prev_best + 1e-6)
            if improved:
                success_count += 1
                failure_count = 0
            else:
                failure_count += 1
                success_count = 0
            if success_count >= turbo_success_tolerance:
                trust_radius = min(trust_radius * trust_expand_factor, trust_radius_max)
                success_count = 0
            if failure_count >= turbo_failure_tolerance:
                trust_radius = max(trust_radius * trust_shrink_factor, trust_radius_min)
                failure_count = 0

            # 半径过小触发重启：重新采样中心并重置半径
            if trust_radius <= trust_radius_min + 1e-12:
                restart_count += 1
                center = self._sample_random_deployments(1, rng, avoid=None)[0]
                trust_radius = trust_radius_init
                success_count = 0
                failure_count = 0

            msg = (
                f"BO {bo_iter:3d}/{n_bayes_iterations}: "
                f"当前预测={y_next:.4f}, 全局预测最佳={best_coverage:.4f}, "
                f"trust_radius={trust_radius:.4f}, restart={restart_count}"
            )
            if ray_cov is not None:
                msg += f", 当前真实={ray_cov:.4f}"
            elif raytracer_eval_mode == "after_pred_target" and target_coverage is not None and not pred_target_reached:
                msg += ", 真实覆盖率=未触发(等待预测达标)"
            print(msg)

            should_stop_on_pred = pred_target_reached and not (
                raytracer_eval_mode == "after_pred_target" and target_coverage is not None
            )
            if target_reached or should_stop_on_pred:
                print("达到目标覆盖率，提前结束 Bayesian 优化")
                break

        # 对全局最优做最终 raytracer 复评
        if target_coverage is not None and best_position is not None:
            final_ray_cov = self._evaluate_with_raytracer(best_position, threshold=self.threshold)
            if final_ray_cov is not None and (best_ray_coverage is None or final_ray_cov > best_ray_coverage):
                best_ray_coverage = final_ray_cov

        end_time = time.time()
        optimization_time = end_time - start_time

        final_particles = torch.tensor(np.asarray([best_position], dtype=np.float32), dtype=torch.float32, device=self.device)
        initial_particles = torch.tensor(np.asarray([X_init[0]], dtype=np.float32), dtype=torch.float32, device=self.device)

        converged = False
        if target_coverage is not None:
            converged = best_ray_coverage is not None and best_ray_coverage >= target_coverage
        elif pred_target_coverage is not None:
            converged = best_coverage >= pred_target_coverage

        results = OptimizationBase.build_final_results(
            particles=final_particles,
            initial_particles=initial_particles,
            history=history,
            n_iterations=len(y_list) - 1,
            converged=converged,
            predict_coverage_func=self.predict_coverage,
            best_position=best_position,
            best_coverage=best_coverage,
        )

        results["optimization_time_seconds"] = optimization_time
        results["optimization_time_formatted"] = f"{int(optimization_time // 60)}分{int(optimization_time % 60)}秒"
        results["target_coverage"] = target_coverage
        results["pred_target_coverage"] = pred_target_coverage
        results["raytracer_best_coverage"] = best_ray_coverage
        results["turbo_restart_count"] = restart_count
        results["final_trust_radius"] = trust_radius
        results["target_reached"] = (
            target_coverage is not None and best_ray_coverage is not None and best_ray_coverage >= target_coverage
        ) if target_coverage is not None else False

        if target_coverage is not None:
            results["optimization_summary"]["convergence_iteration"] = raytracer_convergence_iteration
        elif pred_target_coverage is not None:
            results["optimization_summary"]["convergence_iteration"] = pred_target_convergence_iteration

        print("\n=== Bayesian Optimization (TuRBO) Completed ===")
        print(f"Best coverage (pred): {results['best_coverage']:.4f}")
        if best_ray_coverage is not None:
            print(f"Best coverage (raytracer): {best_ray_coverage:.4f}")
        print(f"TuRBO restart count: {restart_count}, final trust radius: {trust_radius:.4f}")
        print(f"优化总时间: {results['optimization_time_formatted']} ({optimization_time:.2f}秒)")
        return results

    def plot_iteration_best_trajectory(self, results: Dict, save_path: str = None):
        history = results["history"]
        best_positions = np.array(history["best_positions"])
        best_coverage = np.array(history["best_coverage"])
        indoor_coords = self.indoor_coords.cpu().numpy()

        fig, ax = plt.subplots(figsize=(12, 10))
        ax.scatter(indoor_coords[:, 0], indoor_coords[:, 1], c="lightgray", s=1, alpha=0.3, label="Indoor Space")

        if best_positions.ndim == 2 and best_positions.shape[1] == 2 * getattr(self, "num_ap", 1):
            t = best_positions.shape[0]
            reshaped = best_positions.reshape(t, self.num_ap, 2)
            cmap = plt.get_cmap("coolwarm")
            norm_iter = plt.Normalize(vmin=0, vmax=max(t - 1, 1))
            for i in range(t):
                color = cmap(norm_iter(i))
                for k in range(self.num_ap):
                    ax.scatter(
                        reshaped[i, k, 0],
                        reshaped[i, k, 1],
                        c=[color],
                        s=70,
                        edgecolors="black",
                        linewidths=1.0,
                        alpha=0.85,
                    )
            for k in range(self.num_ap):
                ax.plot(reshaped[:, k, 0], reshaped[:, k, 1], "-", color="gray", alpha=0.3, linewidth=1.0)

        ax.set_xlabel("X (Normalized)")
        ax.set_ylabel("Y (Normalized)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title("Bayesian Best Deployment Trajectory")
        ax.grid(True, alpha=0.3, linestyle="--")
        stats_text = (
            f"Total Steps: {len(best_positions)}\n"
            f"Start Coverage: {best_coverage[0]:.4f}\n"
            f"Final Coverage: {best_coverage[-1]:.4f}\n"
            f"Max Coverage: {best_coverage.max():.4f}"
        )
        ax.text(
            0.02,
            0.98,
            stats_text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Trajectory plot saved: {save_path}")
        plt.close()

    def visualize_optimization(self, results: Dict, save_path: str = None):
        self.plot_iteration_best_trajectory(results, save_path)

    def save_results(self, results: Dict, save_path: str):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        iteration_records = []
        for i in range(len(results["history"]["iterations"])):
            pos_norm = np.array(results["history"]["best_positions"][i], dtype=float)
            coords_norm = pos_norm.reshape(self.num_ap, 2)
            physical_list = []
            for k in range(len(coords_norm)):
                phys = self._normalize_to_physical_coords(coords_norm[k])
                physical_list.append(phys.tolist() if phys is not None else None)
            iteration_records.append(
                {
                    "iteration": int(results["history"]["iterations"][i]),
                    "best_coverage": float(results["history"]["best_coverage"][i]),
                    "mean_coverage": float(results["history"]["mean_coverage"][i]),
                    "std_coverage": float(results["history"]["std_coverage"][i]),
                    "position_normalized": pos_norm.tolist(),
                    "position_physical": physical_list,
                }
            )

        save_data = {
            "best_position": results["best_position"].tolist(),
            "best_coverage": float(results["best_coverage"]),
            "raytracer_best_coverage": float(results.get("raytracer_best_coverage"))
            if results.get("raytracer_best_coverage") is not None
            else None,
            "n_iterations": int(results["n_iterations"]),
            "converged": bool(results["converged"]),
            "optimization_time": datetime.now().isoformat(),
            "optimization_time_seconds": results.get("optimization_time_seconds", 0.0),
            "optimization_time_formatted": results.get("optimization_time_formatted", "N/A"),
            "target_coverage": results.get("target_coverage"),
            "pred_target_coverage": results.get("pred_target_coverage"),
            "target_reached": results.get("target_reached", False),
            "final_particles": results["final_particles"].tolist(),
            "final_coverage": results["final_coverage"].tolist(),
            "num_ap": self.num_ap,
            "ap_coord_dim": self.ap_coord_dim,
            "history": {
                "iterations": iteration_records,
                "raytracer_coverage": results["history"].get("raytracer_coverage", []),
            },
        }
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        print(f"Optimization results saved: {save_path}")

    def save_final_ap_data(self, results: Dict, building_name: str, save_path: str):
        final_best_position_norm = results["best_position"]
        final_best_coverage = results["best_coverage"]
        coords_norm = np.array(final_best_position_norm).reshape(self.num_ap, 2)
        positions_physical = []
        for j in range(len(coords_norm)):
            phys = self._normalize_to_physical_coords(coords_norm[j])
            positions_physical.append(phys.tolist() if phys is not None else None)
        data_to_save = {
            "building": building_name if building_name else "unknown",
            "ap_type": f"optimized_{self.num_ap}ap",
            "num_ap": self.num_ap,
            "ap_coord_dim": self.ap_coord_dim,
            "coverage_rate": float(final_best_coverage),
            "positions_normalized": coords_norm.tolist(),
            "positions_physical": positions_physical,
        }
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(data_to_save, f, indent=2, ensure_ascii=False)
        print(f"Final best AP data saved: {save_path}")

    def generate_verification_report(self, results: Dict, save_path: str = None):
        initial_coverage = self.predict_coverage(
            torch.tensor(results["initial_particles"], dtype=torch.float32, device=self.device)
        ).cpu().numpy()
        final_coverage = results["final_coverage"]
        stats = {
            "initial_stats": {
                "mean": float(np.mean(initial_coverage)),
                "std": float(np.std(initial_coverage)),
                "max": float(np.max(initial_coverage)),
                "min": float(np.min(initial_coverage)),
            },
            "final_stats": {
                "mean": float(np.mean(final_coverage)),
                "std": float(np.std(final_coverage)),
                "max": float(np.max(final_coverage)),
                "min": float(np.min(final_coverage)),
            },
            "improvement": {
                "best_coverage_improvement": float(results["best_coverage"] - np.max(initial_coverage)),
                "mean_coverage_improvement": float(np.mean(final_coverage) - np.mean(initial_coverage)),
            },
        }
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write("Bayesian Optimization AP Position Optimization Verification Report\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Best Coverage: {results['best_coverage']:.4f}\n")
                f.write(
                    f"Raytracer Best Coverage: {results.get('raytracer_best_coverage') if results.get('raytracer_best_coverage') is not None else 'N/A'}\n"
                )
                f.write(
                    f"Optimization Time: {results.get('optimization_time_formatted', 'N/A')} ({results.get('optimization_time_seconds', 0.0):.2f}秒)\n"
                )
            print(f"Verification report saved: {save_path}")
        return stats


# ===== 默认参数 =====
DEFAULT_BUILDING_NAME = "B2"
DEFAULT_AP_MODE = "2ap"
DEFAULT_N_INIT_POINTS = 12
DEFAULT_N_BAYES_ITERATIONS = 80
DEFAULT_N_ACQ_CANDIDATES = 1000
DEFAULT_CANDIDATE_SAMPLING_SEED = 42
DEFAULT_TARGET_COVERAGE = 0.5
DEFAULT_PRED_TARGET_COVERAGE = 0.5
DEFAULT_RAYTRACER_EVAL_MODE = "always"  # "always" or "after_pred_target"
DEFAULT_EI_XI = 0.01
DEFAULT_TRUST_RADIUS_INIT = 0.12
DEFAULT_TRUST_RADIUS_MIN = 0.01
DEFAULT_TRUST_RADIUS_MAX = 0.5
DEFAULT_TRUST_EXPAND_FACTOR = 1.6
DEFAULT_TRUST_SHRINK_FACTOR = 0.5
DEFAULT_TURBO_SUCCESS_TOLERANCE = 3
DEFAULT_TURBO_FAILURE_TOLERANCE = 5
DEFAULT_N_LOCAL_CANDIDATES = 800
DEFAULT_N_GLOBAL_CANDIDATES = 200
DEFAULT_N_MUTATE_APS_LOCAL = 1
DEFAULT_MIN_AP_DISTANCE_NORM = 0.0
DEFAULT_MAX_GP_TRAIN_SIZE = 300
DEFAULT_N_RUNS = 10
DEFAULT_THRESHOLD = 80.0
DEFAULT_OUTPUT_DIR = "building_analysis/results"
DEFAULT_DEVICE = "cpu"


def main():
    parser = argparse.ArgumentParser(description="Bayesian Optimization baseline for AP position optimization")
    parser.add_argument("--building_name", type=str, default=DEFAULT_BUILDING_NAME)
    parser.add_argument("--ap_mode", type=str, default=DEFAULT_AP_MODE)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--n_init_points", type=int, default=DEFAULT_N_INIT_POINTS)
    parser.add_argument("--n_bayes_iterations", type=int, default=DEFAULT_N_BAYES_ITERATIONS)
    parser.add_argument("--n_acq_candidates", type=int, default=DEFAULT_N_ACQ_CANDIDATES)
    parser.add_argument("--candidate_sampling_seed", type=int, default=DEFAULT_CANDIDATE_SAMPLING_SEED)
    parser.add_argument("--target_coverage", type=float, default=DEFAULT_TARGET_COVERAGE)
    parser.add_argument("--pred_target_coverage", type=float, default=DEFAULT_PRED_TARGET_COVERAGE)
    parser.add_argument(
        "--raytracer_eval_mode",
        type=str,
        default=DEFAULT_RAYTRACER_EVAL_MODE,
        choices=["always", "after_pred_target"],
        help='raytracer评估模式: "always"每步评估; "after_pred_target"仅预测达标后评估',
    )
    parser.add_argument("--ei_xi", type=float, default=DEFAULT_EI_XI)
    parser.add_argument("--trust_radius_init", type=float, default=DEFAULT_TRUST_RADIUS_INIT)
    parser.add_argument("--trust_radius_min", type=float, default=DEFAULT_TRUST_RADIUS_MIN)
    parser.add_argument("--trust_radius_max", type=float, default=DEFAULT_TRUST_RADIUS_MAX)
    parser.add_argument("--trust_expand_factor", type=float, default=DEFAULT_TRUST_EXPAND_FACTOR)
    parser.add_argument("--trust_shrink_factor", type=float, default=DEFAULT_TRUST_SHRINK_FACTOR)
    parser.add_argument("--turbo_success_tolerance", type=int, default=DEFAULT_TURBO_SUCCESS_TOLERANCE)
    parser.add_argument("--turbo_failure_tolerance", type=int, default=DEFAULT_TURBO_FAILURE_TOLERANCE)
    parser.add_argument("--n_local_candidates", type=int, default=DEFAULT_N_LOCAL_CANDIDATES)
    parser.add_argument("--n_global_candidates", type=int, default=DEFAULT_N_GLOBAL_CANDIDATES)
    parser.add_argument("--n_mutate_aps_local", type=int, default=DEFAULT_N_MUTATE_APS_LOCAL)
    parser.add_argument("--min_ap_distance_norm", type=float, default=DEFAULT_MIN_AP_DISTANCE_NORM)
    parser.add_argument("--max_gp_train_size", type=int, default=DEFAULT_MAX_GP_TRAIN_SIZE)
    parser.add_argument("--n_runs", type=int, default=DEFAULT_N_RUNS)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)

    args = parser.parse_args()

    building_name = args.building_name
    ap_mode = args.ap_mode
    if not building_name:
        raise ValueError("必须提供 --building_name")
    if not ap_mode or not (ap_mode.endswith("ap") and ap_mode[:-2].isdigit()):
        raise ValueError(f"ap_mode 格式错误: {ap_mode}")

    if args.data_root is None:
        data_root = os.path.join("building_analysis", "datasets", ap_mode, building_name)
    else:
        data_root = args.data_root
    if args.model_path is None:
        model_path = os.path.join(
            "building_analysis", "models", f"{building_name}_{ap_mode}", "coverage_regressor.pt"
        )
    else:
        model_path = args.model_path

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    model = load_model(model_path, device)
    num_ap = model.ap_coord_dim // 2
    indoor_space_df = load_indoor_space_data(data_root, num_ap=num_ap)
    optimizer = BayesianOptimizer(
        model=model,
        indoor_space_df=indoor_space_df,
        building_name=building_name,
        device=device,
        threshold=args.threshold,
    )

    date_str = datetime.now().strftime("%Y%m%d")
    output_folder = f"{building_name}_{date_str}_{num_ap}ap"
    output_base = os.path.join(args.output_dir, output_folder)
    os.makedirs(output_base, exist_ok=True)

    all_results = []
    for run_idx in range(args.n_runs):
        existing_dirs = []
        if os.path.exists(output_base):
            for item in os.listdir(output_base):
                item_path = os.path.join(output_base, item)
                if os.path.isdir(item_path) and item.startswith("bayes_"):
                    try:
                        seq_num = int(item.split("_")[1])
                        existing_dirs.append(seq_num)
                    except (ValueError, IndexError):
                        continue
        next_seq = max(existing_dirs) + 1 if existing_dirs else 1
        method_images_dir = os.path.join(output_base, f"bayes_{next_seq:02d}_{num_ap}ap")
        os.makedirs(method_images_dir, exist_ok=True)

        print(f"\n=== Bayesian Run {run_idx + 1}/{args.n_runs} ===")
        print(f"结果目录: {method_images_dir}")

        results = optimizer.optimize(
            n_init_points=args.n_init_points,
            n_bayes_iterations=args.n_bayes_iterations,
            n_acq_candidates=args.n_acq_candidates,
            candidate_sampling_seed=args.candidate_sampling_seed + run_idx if args.candidate_sampling_seed is not None else None,
            target_coverage=args.target_coverage,
            pred_target_coverage=args.pred_target_coverage,
            raytracer_eval_mode=args.raytracer_eval_mode,
            ei_xi=args.ei_xi,
            trust_radius_init=args.trust_radius_init,
            trust_radius_min=args.trust_radius_min,
            trust_radius_max=args.trust_radius_max,
            trust_expand_factor=args.trust_expand_factor,
            trust_shrink_factor=args.trust_shrink_factor,
            turbo_success_tolerance=args.turbo_success_tolerance,
            turbo_failure_tolerance=args.turbo_failure_tolerance,
            n_local_candidates=args.n_local_candidates,
            n_global_candidates=args.n_global_candidates,
            n_mutate_aps_local=args.n_mutate_aps_local,
            min_ap_distance_norm=args.min_ap_distance_norm,
            max_gp_train_size=args.max_gp_train_size,
        )

        viz_path = os.path.join(method_images_dir, "bayes_trajectory.png")
        optimizer.visualize_optimization(results, viz_path)

        results_path = os.path.join(method_images_dir, "bayes_results.json")
        optimizer.save_results(results, results_path)

        report_path = os.path.join(method_images_dir, "verification_report.txt")
        optimizer.generate_verification_report(results, report_path)

        final_ap_data_path = os.path.join(method_images_dir, "final_best_ap_data.json")
        optimizer.save_final_ap_data(results, building_name, final_ap_data_path)

        all_results.append(
            {
                "run": run_idx + 1,
                "best_coverage": results["best_coverage"],
                "raytracer_best_coverage": results.get("raytracer_best_coverage"),
                "best_position": results["best_position"],
                "optimization_time": results.get("optimization_time_seconds", 0.0),
                "target_reached": results.get("target_reached", False),
            }
        )

    if args.n_runs > 1:
        coverages = [r["best_coverage"] for r in all_results]
        ray_coverages = [r["raytracer_best_coverage"] for r in all_results if r["raytracer_best_coverage"] is not None]
        times = [r["optimization_time"] for r in all_results]
        print("\n=== Bayesian 汇总 ===")
        print(
            f"模型预测覆盖率: 最高={max(coverages):.4f}, 最低={min(coverages):.4f}, "
            f"平均={np.mean(coverages):.4f}, 标准差={np.std(coverages):.4f}"
        )
        if ray_coverages:
            print(
                f"Raytracer真实覆盖率: 最高={max(ray_coverages):.4f}, 最低={min(ray_coverages):.4f}, "
                f"平均={np.mean(ray_coverages):.4f}, 标准差={np.std(ray_coverages):.4f}"
            )
        print(
            f"优化时间: 最长={max(times):.2f}秒, 最短={min(times):.2f}秒, 平均={np.mean(times):.2f}秒"
        )
        print(f"目标达成次数（基于真实覆盖率）: {sum(1 for r in all_results if r['target_reached'])}/{args.n_runs}")


if __name__ == "__main__":
    main()

