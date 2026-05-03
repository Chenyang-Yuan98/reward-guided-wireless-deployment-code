#!/usr/bin/env python3
"""
Greedy-Marginal AP 位置优化 baseline。

公平性设计要点：
1. 与 diffusion 系列使用相同的覆盖率预测模型（CoverageRegressor）
2. 与 diffusion 系列使用相同的候选空间（indoor_space_normalized.csv）
3. 与 diffusion 系列使用相同的 target_coverage / pred_target_coverage 早停逻辑
4. raytracer 仅用于真实性能评估与目标判定

核心算法（主方案）：
- 初始化一个完整的 K-AP 部署（K=num_ap）
- 逐 AP 做 greedy 替换：固定其他 AP，遍历室内候选点，选择覆盖率最高的替换位置
- 可重复多轮 pass（默认 1 轮）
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

# 添加当前目录到路径，确保可以导入同目录下的模块
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from optimization_base import OptimizationBase
from diffusion_optimizer import load_model, load_indoor_space_data

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


class GreedyOptimizer:
    """Greedy-Marginal baseline（离散候选，逐 AP 替换）。"""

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
        # 物理坐标映射范围可直接由数据集给出，不依赖 building_details/cv2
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

        print("Greedy optimizer initialized")
        print(f"Indoor space points: {len(self.indoor_coords)}")
        print(f"Greedy will optimize deployment for {self.num_ap} AP(s) (ap_coord_dim={self.ap_coord_dim})")
        print(f"Coverage threshold: {self.threshold} dB")

    def predict_coverage(self, ap_coords: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            batch_size = ap_coords.size(0)
            indoor_coords_batch = self.indoor_coords.unsqueeze(0).expand(batch_size, -1, -1)
            coverage = self.model(ap_coords, indoor_coords_batch)
            return coverage

    def _canonicalize_deployment(self, deployment: torch.Tensor) -> torch.Tensor:
        """对单个部署向量 [2*num_ap] 按 (x, y) 排序，保持 permutation-invariant 一致表示。"""
        if self.num_ap <= 1:
            return deployment
        coords = deployment.detach().cpu().numpy().reshape(self.num_ap, 2)
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        coords_sorted = coords[order].reshape(-1)
        return torch.tensor(coords_sorted, dtype=deployment.dtype, device=deployment.device)

    def _initialize_deployment(self, custom_positions: Optional[List[List[float]]] = None) -> torch.Tensor:
        """初始化完整 K-AP 部署，返回 [2*num_ap]。"""
        indoor_np = self.indoor_coords.cpu().numpy()
        n_points = len(indoor_np)

        if custom_positions is not None and len(custom_positions) > 0:
            custom = np.asarray(custom_positions, dtype=np.float32)
            if np.any(custom < 0) or np.any(custom > 1):
                raise ValueError("自定义位置坐标必须在[0,1]范围内")
            if len(custom) < self.num_ap:
                raise ValueError(
                    f"自定义位置数量不足：num_ap={self.num_ap}, custom_positions={len(custom)}"
                )
            deployment = custom[: self.num_ap].reshape(-1)
        else:
            replace = self.num_ap > n_points
            idx = np.random.choice(n_points, self.num_ap, replace=replace)
            deployment = indoor_np[idx].reshape(-1)

        deployment_t = torch.tensor(deployment, dtype=torch.float32, device=self.device)
        deployment_t = self._canonicalize_deployment(deployment_t)
        return deployment_t

    def _build_candidate_deployments(
        self,
        current_deployment: torch.Tensor,
        ap_idx: int,
        candidate_points: torch.Tensor,
    ) -> torch.Tensor:
        """
        固定除 ap_idx 外其他 AP，枚举候选点替换 ap_idx。
        返回 [M, 2*num_ap]，M 为候选点数。
        """
        m = candidate_points.shape[0]
        base = current_deployment.unsqueeze(0).repeat(m, 1)
        start = 2 * ap_idx
        end = start + 2
        base[:, start:end] = candidate_points
        return base

    def _evaluate_candidates_chunked(
        self,
        current_deployment: torch.Tensor,
        ap_idx: int,
        candidate_points: torch.Tensor,
        eval_batch_size: int,
    ) -> Tuple[float, float, float, torch.Tensor]:
        """
        分批评估候选点，避免一次性构造超大 batch 导致内存暴涨。

        Returns:
            mean_cov, std_cov, max_cov, step_best_deployment
        """
        m = int(candidate_points.shape[0])
        sum_cov = 0.0
        sum_sq_cov = 0.0
        max_cov = float("-inf")
        best_deployment = None

        for start_idx in range(0, m, eval_batch_size):
            end_idx = min(start_idx + eval_batch_size, m)
            chunk_points = candidate_points[start_idx:end_idx]
            chunk_deployments = self._build_candidate_deployments(
                current_deployment=current_deployment,
                ap_idx=ap_idx,
                candidate_points=chunk_points,
            )
            chunk_cov = self.predict_coverage(chunk_deployments).squeeze()
            if chunk_cov.ndim == 0:
                chunk_cov = chunk_cov.unsqueeze(0)

            cov_cpu = chunk_cov.detach().cpu()
            sum_cov += float(cov_cpu.sum().item())
            sum_sq_cov += float((cov_cpu * cov_cpu).sum().item())

            chunk_max_val, chunk_max_idx = torch.max(chunk_cov, dim=0)
            chunk_max_val_f = float(chunk_max_val.item())
            if chunk_max_val_f > max_cov:
                max_cov = chunk_max_val_f
                best_deployment = chunk_deployments[int(chunk_max_idx.item())].clone()

        mean_cov = sum_cov / max(m, 1)
        var_cov = max(sum_sq_cov / max(m, 1) - mean_cov * mean_cov, 0.0)
        std_cov = float(np.sqrt(var_cov))
        return mean_cov, std_cov, max_cov, best_deployment

    def _normalize_to_physical_coords(self, norm_coords):
        x_physical = norm_coords[0] * (self.x_max_physical - self.x_min_physical) + self.x_min_physical
        y_physical = norm_coords[1] * (self.y_max_physical - self.y_min_physical) + self.y_min_physical
        return np.array([x_physical, y_physical])

    def _evaluate_with_raytracer(self, best_position_norm, threshold: float = None):
        if threshold is None:
            threshold = self.threshold
        if best_position_norm is None:
            return None
        # raytracer 只需要 building_name；物理坐标转换由 indoor_space_df 范围提供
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

    def optimize(
        self,
        n_greedy_passes: int = 1,
        custom_positions: Optional[List[List[float]]] = None,
        max_candidates_per_step: Optional[int] = None,
        eval_batch_size: int = 256,
        candidate_sampling_seed: Optional[int] = None,
        target_coverage: Optional[float] = None,
        pred_target_coverage: Optional[float] = None,
        raytracer_eval_mode: str = "always",
    ) -> Dict:
        """
        Greedy-Marginal 优化：
        每轮 pass 中，对每个 AP 依次做离散候选替换。
        """
        start_time = time.time()
        rng = np.random.default_rng(candidate_sampling_seed)

        print("\n=== 开始 Greedy-Marginal 优化 ===")
        print(f"Greedy passes: {n_greedy_passes}")
        if max_candidates_per_step is None:
            print(f"每步候选点数: 全量({len(self.indoor_coords)})")
        else:
            print(f"每步候选点数上限: {max_candidates_per_step}")
        print(f"候选评估 batch_size: {eval_batch_size}")
        if target_coverage is not None:
            print(f"真实覆盖率目标 (raytracer): {target_coverage:.4f}")
        if pred_target_coverage is not None:
            print(f"预测覆盖率目标 (模型输出): {pred_target_coverage:.4f}")
        print(f"raytracer评估模式: {raytracer_eval_mode}")

        history = OptimizationBase.initialize_optimization_history()
        best_coverage, best_position, _ = OptimizationBase.initialize_best_tracking()
        best_ray_coverage = None
        raytracer_convergence_iteration: Optional[int] = None
        pred_target_convergence_iteration: Optional[int] = None
        total_steps = 0

        current_deployment = self._initialize_deployment(custom_positions)
        initial_deployment = current_deployment.clone()

        # 初始状态记录（将单部署视作一个粒子）
        initial_cov = float(self.predict_coverage(current_deployment.unsqueeze(0)).squeeze().item())
        best_coverage = initial_cov
        best_position = current_deployment.detach().cpu().numpy().copy()
        OptimizationBase.record_iteration_history(
            history=history,
            iteration=0,
            max_coverage=initial_cov,
            mean_coverage=initial_cov,
            std_coverage=0.0,
            best_pos=best_position.copy(),
            particles=current_deployment.unsqueeze(0),
            weights=np.array([1.0], dtype=np.float32),
            best_position=best_position.copy(),
            best_coverage=best_coverage,
        )
        print(f"初始部署预测覆盖率: {initial_cov:.4f}")

        target_reached = False
        pred_target_reached = False

        indoor_all = self.indoor_coords
        n_indoor = indoor_all.shape[0]

        for pass_idx in range(n_greedy_passes):
            for ap_idx in range(self.num_ap):
                total_steps += 1

                if max_candidates_per_step is not None and max_candidates_per_step < n_indoor:
                    picked = rng.choice(n_indoor, size=max_candidates_per_step, replace=False)
                    candidate_points = indoor_all[picked]
                else:
                    candidate_points = indoor_all

                mean_cov, std_cov, max_cov, step_best = self._evaluate_candidates_chunked(
                    current_deployment=current_deployment,
                    ap_idx=ap_idx,
                    candidate_points=candidate_points,
                    eval_batch_size=max(1, int(eval_batch_size)),
                )
                step_best_np = step_best.detach().cpu().numpy()
                current_deployment = step_best.clone()

                if max_cov > best_coverage:
                    best_coverage = max_cov
                    best_position = step_best_np.copy()

                # 先更新预测目标达成状态（供 raytracer 门控模式使用）
                if pred_target_coverage is not None and max_cov >= pred_target_coverage:
                    pred_target_reached = True
                    if pred_target_convergence_iteration is None:
                        pred_target_convergence_iteration = total_steps

                # 为避免历史缓存爆炸，greedy 仅记录当前最优部署，不记录整批候选
                OptimizationBase.record_iteration_history(
                    history=history,
                    iteration=total_steps,
                    max_coverage=max_cov,
                    mean_coverage=mean_cov,
                    std_coverage=std_cov,
                    best_pos=step_best_np.copy(),
                    particles=step_best.unsqueeze(0),
                    weights=np.array([1.0], dtype=np.float32),
                    best_position=best_position.copy() if best_position is not None else None,
                    best_coverage=best_coverage,
                )

                ray_cov = None
                should_eval_raytracer = False
                if target_coverage is not None and step_best_np is not None:
                    if raytracer_eval_mode == "always":
                        should_eval_raytracer = True
                    elif raytracer_eval_mode == "after_pred_target":
                        # 当预测覆盖率达到目标后，才开始调用 raytracer
                        should_eval_raytracer = pred_target_reached
                    else:
                        raise ValueError(
                            f"Unknown raytracer_eval_mode: {raytracer_eval_mode}. "
                            f"Use 'always' or 'after_pred_target'."
                        )

                if should_eval_raytracer:
                    ray_cov = self._evaluate_with_raytracer(step_best_np, threshold=self.threshold)
                    if "raytracer_coverage" not in history:
                        history["raytracer_coverage"] = []
                    history["raytracer_coverage"].append(ray_cov)
                    if ray_cov is not None:
                        if best_ray_coverage is None or ray_cov > best_ray_coverage:
                            best_ray_coverage = ray_cov
                        if ray_cov >= target_coverage:
                            target_reached = True
                            if raytracer_convergence_iteration is None:
                                raytracer_convergence_iteration = total_steps

                msg = (
                    f"pass {pass_idx + 1:2d}/{n_greedy_passes}, "
                    f"AP {ap_idx + 1:2d}/{self.num_ap}: "
                    f"预测最佳={max_cov:.4f}, 平均={mean_cov:.4f}, 标准差={std_cov:.4f}"
                )
                if ray_cov is not None:
                    msg += f", 真实覆盖率={ray_cov:.4f}"
                elif (
                    raytracer_eval_mode == "after_pred_target"
                    and target_coverage is not None
                    and not pred_target_reached
                ):
                    msg += ", 真实覆盖率=未触发(等待预测达标)"
                print(msg)

                # 在 after_pred_target 模式下，pred_target 更像 raytracer 门控而不是提前停止条件
                should_stop_on_pred = pred_target_reached and not (
                    raytracer_eval_mode == "after_pred_target" and target_coverage is not None
                )
                if target_reached or should_stop_on_pred:
                    print("达到目标覆盖率，提前结束 Greedy 优化")
                    break

            if target_reached or pred_target_reached:
                break

        # 对最终全局 best 再做一次 raytracer
        if target_coverage is not None and best_position is not None:
            final_ray_cov = self._evaluate_with_raytracer(best_position, threshold=self.threshold)
            if final_ray_cov is not None and (best_ray_coverage is None or final_ray_cov > best_ray_coverage):
                best_ray_coverage = final_ray_cov

        end_time = time.time()
        optimization_time = end_time - start_time

        final_particles = current_deployment.unsqueeze(0)
        initial_particles = initial_deployment.unsqueeze(0)

        converged = False
        if target_coverage is not None:
            converged = best_ray_coverage is not None and best_ray_coverage >= target_coverage
        elif pred_target_coverage is not None:
            converged = best_coverage >= pred_target_coverage

        results = OptimizationBase.build_final_results(
            particles=final_particles,
            initial_particles=initial_particles,
            history=history,
            n_iterations=total_steps,
            converged=converged,
            predict_coverage_func=self.predict_coverage,
            best_position=best_position,
            best_coverage=best_coverage,
        )

        results["optimization_time_seconds"] = optimization_time
        results["optimization_time_formatted"] = (
            f"{int(optimization_time // 60)}分{int(optimization_time % 60)}秒"
        )
        results["target_coverage"] = target_coverage
        results["pred_target_coverage"] = pred_target_coverage
        results["raytracer_best_coverage"] = best_ray_coverage
        results["target_reached"] = (
            target_coverage is not None and best_ray_coverage is not None and best_ray_coverage >= target_coverage
        ) if target_coverage is not None else False

        if target_coverage is not None:
            results["optimization_summary"]["convergence_iteration"] = raytracer_convergence_iteration
        elif pred_target_coverage is not None:
            results["optimization_summary"]["convergence_iteration"] = pred_target_convergence_iteration

        print("\n=== Greedy-Marginal Completed ===")
        print(f"Best coverage (pred): {results['best_coverage']:.4f}")
        if best_ray_coverage is not None:
            print(f"Best coverage (raytracer): {best_ray_coverage:.4f}")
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
            cmap = plt.cm.get_cmap("coolwarm")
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
        ax.set_title("Greedy Best Deployment Trajectory")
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
            try:
                coords_norm = pos_norm.reshape(self.num_ap, 2)
            except Exception:
                coords_norm = pos_norm.reshape(-1, 2)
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
                f.write("Greedy-Marginal AP Position Optimization Verification Report\n")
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
DEFAULT_N_GREEDY_PASSES = 100
DEFAULT_MAX_CANDIDATES_PER_STEP = 3000  # 子采样候选数，0 表示使用全量候选
DEFAULT_EVAL_BATCH_SIZE = 128
DEFAULT_CANDIDATE_SAMPLING_SEED = 42
DEFAULT_TARGET_COVERAGE = 0.5
DEFAULT_PRED_TARGET_COVERAGE = 0.5
DEFAULT_RAYTRACER_EVAL_MODE = "after_pred_target"  # "always" or "after_pred_target"
DEFAULT_N_RUNS = 1
DEFAULT_THRESHOLD = 80.0
DEFAULT_OUTPUT_DIR = "building_analysis/results"
DEFAULT_DEVICE = "cpu"


def main():
    parser = argparse.ArgumentParser(description="Greedy-Marginal baseline for AP position optimization")
    parser.add_argument("--building_name", type=str, default=DEFAULT_BUILDING_NAME)
    parser.add_argument("--ap_mode", type=str, default=DEFAULT_AP_MODE)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--n_greedy_passes", type=int, default=DEFAULT_N_GREEDY_PASSES)
    parser.add_argument(
        "--max_candidates_per_step",
        type=int,
        default=DEFAULT_MAX_CANDIDATES_PER_STEP,
        help="每个 greedy 步骤最多评估的候选点数量；0 表示使用全量室内候选点。",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=DEFAULT_EVAL_BATCH_SIZE,
        help=f"候选部署评估的批大小。Default: {DEFAULT_EVAL_BATCH_SIZE}",
    )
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
    parser.add_argument("--n_runs", type=int, default=DEFAULT_N_RUNS)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--custom_positions",
        type=str,
        default="",
        help='Custom initial positions, format: "x1,y1;x2,y2;..."',
    )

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

    custom_positions = None
    if args.custom_positions:
        try:
            pos_tokens = [s for s in args.custom_positions.split(";") if s.strip()]
            custom_positions = []
            for token in pos_tokens:
                x, y = map(float, token.strip().split(","))
                custom_positions.append([x, y])
        except Exception as e:
            print(f"解析自定义位置失败: {e}")
            custom_positions = None

    model = load_model(model_path, device)
    num_ap = model.ap_coord_dim // 2
    indoor_space_df = load_indoor_space_data(data_root, num_ap=num_ap)
    optimizer = GreedyOptimizer(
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
                if os.path.isdir(item_path) and item.startswith("greedy_"):
                    try:
                        seq_num = int(item.split("_")[1])
                        existing_dirs.append(seq_num)
                    except (ValueError, IndexError):
                        continue
        next_seq = max(existing_dirs) + 1 if existing_dirs else 1
        method_images_dir = os.path.join(output_base, f"greedy_{next_seq:02d}_{num_ap}ap")
        os.makedirs(method_images_dir, exist_ok=True)

        print(f"\n=== Greedy Run {run_idx + 1}/{args.n_runs} ===")
        print(f"结果目录: {method_images_dir}")

        max_cands = args.max_candidates_per_step if args.max_candidates_per_step > 0 else None
        results = optimizer.optimize(
            n_greedy_passes=args.n_greedy_passes,
            custom_positions=custom_positions if run_idx == 0 else None,
            max_candidates_per_step=max_cands,
            eval_batch_size=max(1, int(args.eval_batch_size)),
            candidate_sampling_seed=args.candidate_sampling_seed,
            target_coverage=args.target_coverage,
            pred_target_coverage=args.pred_target_coverage,
            raytracer_eval_mode=args.raytracer_eval_mode,
        )

        viz_path = os.path.join(method_images_dir, "greedy_trajectory.png")
        optimizer.visualize_optimization(results, viz_path)

        results_path = os.path.join(method_images_dir, "greedy_results.json")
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
        print("\n=== Greedy 汇总 ===")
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

