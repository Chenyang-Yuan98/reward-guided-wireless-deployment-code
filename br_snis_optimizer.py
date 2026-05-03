#!/usr/bin/env python3
"""
BR-SNIS baseline for AP deployment optimization.
"""

import argparse
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from optimization_base import OptimizationBase
    from smc_optimizer import SMCOptimizer, load_indoor_space_data, load_model
except ModuleNotFoundError:
    from building_analysis.optimization_base import OptimizationBase
    from building_analysis.smc_optimizer import (
        SMCOptimizer,
        load_indoor_space_data,
        load_model,
    )


class BRSNISOptimizer(SMCOptimizer):
    """Bias-reduced weighted sampling baseline built on top of the SMC utilities."""

    def _indoor_penalty(self, particles: torch.Tensor) -> torch.Tensor:
        coords = particles.view(-1, self.num_ap, 2)
        expanded = self.indoor_coords.unsqueeze(0).expand(coords.size(0), -1, -1)
        dists = torch.cdist(coords, expanded)
        min_dists = dists.min(dim=-1).values
        return (min_dists ** 2).sum(dim=1)

    def _separation_penalty(
        self, particles: torch.Tensor, min_ap_separation: float
    ) -> torch.Tensor:
        if self.num_ap <= 1 or min_ap_separation <= 0:
            return torch.zeros(particles.size(0), device=particles.device)
        coords = particles.view(-1, self.num_ap, 2)
        penalties = torch.zeros(coords.size(0), device=particles.device)
        for i in range(self.num_ap):
            for j in range(i + 1, self.num_ap):
                dist = torch.norm(coords[:, i] - coords[:, j], dim=1)
                penalties = penalties + torch.relu(min_ap_separation - dist) ** 2
        return penalties

    def _reward_score(
        self,
        particles: torch.Tensor,
        constraint_penalty: float,
        min_ap_separation: float,
    ) -> torch.Tensor:
        coverage = self.predict_coverage(particles).squeeze()
        penalties = self._indoor_penalty(particles) + self._separation_penalty(
            particles, min_ap_separation
        )
        return coverage - constraint_penalty * penalties

    def predict_coverage_with_gradients(self, ap_coords: torch.Tensor):
        self.model.eval()
        batch_size = ap_coords.size(0)
        indoor_coords_batch = self.indoor_coords.unsqueeze(0).expand(batch_size, -1, -1)
        coverage = self.model(ap_coords, indoor_coords_batch)
        gradients = torch.autograd.grad(
            outputs=coverage.sum(),
            inputs=ap_coords,
            create_graph=False,
            retain_graph=False,
            only_inputs=True,
        )[0]
        return coverage, gradients

    def _langevin_proposals(
        self,
        current: torch.Tensor,
        n_samples: int,
        proposal_std: float,
        gradient_weight: float,
    ) -> torch.Tensor:
        current_batch = current.expand(n_samples, -1).clone().detach().requires_grad_(True)
        _, gradients = self.predict_coverage_with_gradients(current_batch)
        grad_norms = torch.norm(gradients, dim=1, keepdim=True)
        normalized_gradients = gradients / (grad_norms + 1e-8)
        random_noise = torch.randn_like(current_batch) * proposal_std
        proposals = current_batch + random_noise + gradient_weight * proposal_std * normalized_gradients
        proposals = torch.clamp(proposals, 0.0, 1.0)
        return self.add_noise(proposals.detach(), 0.0)

    def _gaussian_proposals(
        self, current: torch.Tensor, n_samples: int, proposal_std: float
    ) -> torch.Tensor:
        current_batch = current.expand(n_samples, -1)
        proposals = current_batch + torch.randn_like(current_batch) * proposal_std
        proposals = torch.clamp(proposals, 0.0, 1.0)
        return self.add_noise(proposals, 0.0)

    def optimize(
        self,
        n_particles: int = 8,
        n_iterations: int = 100,
        pool_size: int = 32,
        proposal_std: float = 0.05,
        proposal_type: str = "gaussian",
        inverse_temp: float = 20.0,
        custom_positions: Optional[List[List[float]]] = None,
        constraint_penalty: float = 10.0,
        gradient_weight: float = 0.3,
        min_ap_separation: float = 0.0,
        target_coverage: Optional[float] = None,
    ) -> Dict:
        start_time = time.time()
        print("\n=== Starting BR-SNIS optimization ===")
        print(f"initial particles: {n_particles}")
        print(f"iterations: {n_iterations}")
        print(f"pool size: {pool_size}")
        print(f"proposal std: {proposal_std}")
        print(f"proposal type: {proposal_type}")
        print(f"inverse temperature: {inverse_temp}")

        init_particles = self.initialize_particles(n_particles, custom_positions)
        init_scores = self._reward_score(init_particles, constraint_penalty, min_ap_separation)
        init_best_idx = init_scores.argmax().item()
        current = init_particles[init_best_idx : init_best_idx + 1].clone()
        initial_particles = init_particles.clone()

        history = OptimizationBase.initialize_optimization_history()
        best_coverage, best_position, _ = OptimizationBase.initialize_best_tracking()
        best_ray_coverage = None
        recycled_samples = []

        initial_cov = self.predict_coverage(init_particles).squeeze()
        mean_cov, std_cov, max_cov, max_idx, best_pos = OptimizationBase.compute_iteration_statistics(
            init_particles, initial_cov
        )
        best_coverage, best_position, _ = OptimizationBase.update_best_result(
            init_particles,
            max_cov,
            best_pos,
            max_idx,
            best_coverage,
            best_position,
            self._validate_particle_in_indoor_space,
            -1,
        )
        init_weights = torch.softmax(inverse_temp * init_scores, dim=0).cpu().numpy()
        OptimizationBase.record_iteration_history(
            history,
            0,
            max_cov,
            mean_cov,
            std_cov,
            best_pos,
            init_particles,
            init_weights,
            best_position,
            best_coverage,
        )
        recycled_samples.append(init_particles.cpu().numpy())

        for iteration in range(n_iterations):
            if proposal_type == "langevin":
                proposals = self._langevin_proposals(
                    current, pool_size - 1, proposal_std, gradient_weight
                )
            else:
                proposals = self._gaussian_proposals(current, pool_size - 1, proposal_std)

            candidate_pool = torch.cat([current, proposals], dim=0)
            candidate_pool = self._canonicalize_particles(candidate_pool)
            reward_scores = self._reward_score(
                candidate_pool, constraint_penalty, min_ap_separation
            )
            log_weights = inverse_temp * reward_scores
            weights = torch.softmax(log_weights - log_weights.max(), dim=0)

            coverage_values = self.predict_coverage(candidate_pool).squeeze()
            mean_cov, std_cov, max_cov, max_idx, best_pos = OptimizationBase.compute_iteration_statistics(
                candidate_pool, coverage_values
            )
            best_coverage, best_position, _ = OptimizationBase.update_best_result(
                candidate_pool,
                max_cov,
                best_pos,
                max_idx,
                best_coverage,
                best_position,
                self._validate_particle_in_indoor_space,
                iteration,
            )

            weights_np = weights.detach().cpu().numpy()
            OptimizationBase.record_iteration_history(
                history,
                iteration,
                max_cov,
                mean_cov,
                std_cov,
                best_pos,
                candidate_pool,
                weights_np,
                best_position,
                best_coverage,
            )
            recycled_samples.append(candidate_pool.detach().cpu().numpy())

            chosen_idx = torch.multinomial(weights, 1).item()
            current = candidate_pool[chosen_idx : chosen_idx + 1].clone()

            raytracer_coverage = None
            if target_coverage is not None:
                raytracer_coverage = self._evaluate_with_raytracer(best_pos, threshold=self.threshold)
                history.setdefault("raytracer_coverage", []).append(raytracer_coverage)
                if raytracer_coverage is not None:
                    if best_ray_coverage is None or raytracer_coverage > best_ray_coverage:
                        best_ray_coverage = raytracer_coverage
                    if raytracer_coverage >= target_coverage:
                        print(f"Target reached at iteration {iteration + 1}")
                        break

            if iteration % 5 == 0 or iteration == 0:
                msg = (
                    f"BR-SNIS iter {iteration + 1:3d}: best={max_cov:.4f}, "
                    f"mean={mean_cov:.4f}, std={std_cov:.4f}"
                )
                if raytracer_coverage is not None:
                    msg += f", ray={raytracer_coverage:.4f}"
                print(msg)

        final_particles = torch.tensor(
            np.concatenate(recycled_samples, axis=0), dtype=torch.float32, device=self.device
        )
        final_particles = self._canonicalize_particles(final_particles)
        converged = (
            target_coverage is not None
            and best_ray_coverage is not None
            and best_ray_coverage >= target_coverage
        )
        results = OptimizationBase.build_final_results(
            final_particles,
            initial_particles,
            history,
            len(history["iterations"]),
            converged,
            self.predict_coverage,
            best_position,
            best_coverage,
        )
        optimization_time = time.time() - start_time
        results["optimization_time_seconds"] = optimization_time
        results["optimization_time_formatted"] = (
            f"{int(optimization_time // 60)}m {int(optimization_time % 60)}s"
        )
        results["target_coverage"] = target_coverage
        results["target_reached"] = converged
        results["raytracer_best_coverage"] = best_ray_coverage
        results["pool_size"] = pool_size
        results["proposal_type"] = proposal_type
        results["inverse_temp"] = inverse_temp
        results["constraint_penalty"] = constraint_penalty
        return results


DEFAULT_BUILDING_NAME = "B2"
DEFAULT_AP_MODE = "2ap"
DEFAULT_N_PARTICLES = 8
DEFAULT_N_ITERATIONS = 100
DEFAULT_POOL_SIZE = 32
DEFAULT_PROPOSAL_STD = 0.05
DEFAULT_PROPOSAL_TYPE = "gaussian"
DEFAULT_INVERSE_TEMP = 20.0
DEFAULT_TARGET_COVERAGE = 0.5
DEFAULT_THRESHOLD = 80.0
DEFAULT_N_RUNS = 10
DEFAULT_OUTPUT_DIR = "building_analysis/results"
DEFAULT_DEVICE = "auto"


def main():
    parser = argparse.ArgumentParser(description="BR-SNIS baseline for AP placement")
    parser.add_argument("--building_name", type=str, default=DEFAULT_BUILDING_NAME)
    parser.add_argument("--ap_mode", type=str, default=DEFAULT_AP_MODE)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--n_particles", type=int, default=DEFAULT_N_PARTICLES)
    parser.add_argument("--n_iterations", type=int, default=DEFAULT_N_ITERATIONS)
    parser.add_argument("--pool_size", type=int, default=DEFAULT_POOL_SIZE)
    parser.add_argument("--proposal_std", type=float, default=DEFAULT_PROPOSAL_STD)
    parser.add_argument(
        "--proposal_type",
        type=str,
        default=DEFAULT_PROPOSAL_TYPE,
        choices=["gaussian", "langevin"],
    )
    parser.add_argument("--inverse_temp", type=float, default=DEFAULT_INVERSE_TEMP)
    parser.add_argument("--target_coverage", type=float, default=DEFAULT_TARGET_COVERAGE)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--n_runs", type=int, default=DEFAULT_N_RUNS)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument("--gradient_weight", type=float, default=0.3)
    parser.add_argument("--constraint_penalty", type=float, default=10.0)
    parser.add_argument("--min_ap_separation", type=float, default=0.0)
    parser.add_argument("--custom_positions", type=str, default="")
    args = parser.parse_args()

    data_root = args.data_root or os.path.join(
        "building_analysis", "datasets", args.ap_mode, args.building_name
    )
    model_path = args.model_path or os.path.join(
        "building_analysis",
        "models",
        f"{args.building_name}_{args.ap_mode}",
        "coverage_regressor.pt",
    )
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    model = load_model(model_path, device=device)
    indoor_space_df = load_indoor_space_data(data_root)
    optimizer = BRSNISOptimizer(
        model,
        indoor_space_df,
        building_name=args.building_name,
        device=device,
        threshold=args.threshold,
    )

    custom_positions = None
    if args.custom_positions.strip():
        custom_positions = []
        for pair in args.custom_positions.split(";"):
            x_str, y_str = pair.split(",")
            custom_positions.append([float(x_str), float(y_str)])

    date_str = datetime.now().strftime("%Y%m%d")
    base_dir = os.path.join(
        args.output_dir, f"{args.building_name}_{date_str}_{optimizer.num_ap}ap"
    )
    os.makedirs(base_dir, exist_ok=True)

    all_results = []
    print(f"\n{'=' * 60}")
    print(f"开始运行 {args.n_runs} 次 BR-SNIS 实验")
    print(f"{'=' * 60}")

    for run_idx in range(args.n_runs):
        print(f"\n=== BR-SNIS Run {run_idx + 1}/{args.n_runs} ===")

        # 自动序号目录，避免覆盖历史结果
        existing_dirs = []
        if os.path.exists(base_dir):
            for item in os.listdir(base_dir):
                item_path = os.path.join(base_dir, item)
                if os.path.isdir(item_path) and item.startswith("br_snis_"):
                    try:
                        seq_num = int(item.split("_")[2])  # br_snis_01_xxx
                        existing_dirs.append(seq_num)
                    except (ValueError, IndexError):
                        continue
        next_seq = max(existing_dirs) + 1 if existing_dirs else 1
        method_dir = os.path.join(
            base_dir,
            f"br_snis_{next_seq:02d}_{args.proposal_type}_{optimizer.num_ap}ap",
        )
        os.makedirs(method_dir, exist_ok=True)
        print(f"结果目录: {method_dir}")

        results = optimizer.optimize(
            n_particles=args.n_particles,
            n_iterations=args.n_iterations,
            pool_size=args.pool_size,
            proposal_std=args.proposal_std,
            proposal_type=args.proposal_type,
            inverse_temp=args.inverse_temp,
            custom_positions=custom_positions if run_idx == 0 else None,
            constraint_penalty=args.constraint_penalty,
            gradient_weight=args.gradient_weight,
            min_ap_separation=args.min_ap_separation,
            target_coverage=args.target_coverage,
        )

        optimizer.save_results(results, os.path.join(method_dir, "br_snis_results.json"))
        optimizer.generate_verification_report(
            results, os.path.join(method_dir, "verification_report.txt")
        )
        optimizer.save_final_ap_data(
            results, args.building_name, os.path.join(method_dir, "final_best_ap_data.json")
        )
        optimizer.plot_iteration_best_trajectory(
            results, os.path.join(method_dir, "iteration_best_trajectory.png")
        )

        all_results.append(
            {
                "run": run_idx + 1,
                "best_coverage": results.get("best_coverage"),
                "raytracer_best_coverage": results.get("raytracer_best_coverage"),
                "best_position": results.get("best_position"),
                "optimization_time": results.get("optimization_time_seconds", 0.0),
                "target_reached": results.get("target_reached", False),
            }
        )

    if args.n_runs > 1 and all_results:
        coverages = [r["best_coverage"] for r in all_results if r["best_coverage"] is not None]
        ray_coverages = [
            r["raytracer_best_coverage"] for r in all_results if r["raytracer_best_coverage"] is not None
        ]
        times = [r["optimization_time"] for r in all_results]

        print(f"\n{'=' * 60}")
        print("BR-SNIS 多次实验汇总")
        print(f"{'=' * 60}")
        if coverages:
            print(
                f"模型预测覆盖率: 最高={max(coverages):.4f}, 最低={min(coverages):.4f}, "
                f"平均={np.mean(coverages):.4f}, 标准差={np.std(coverages):.4f}"
            )
        if ray_coverages:
            print(
                f"Raytracer真实覆盖率: 最高={max(ray_coverages):.4f}, 最低={min(ray_coverages):.4f}, "
                f"平均={np.mean(ray_coverages):.4f}, 标准差={np.std(ray_coverages):.4f}"
            )
        if times:
            print(
                f"优化时间: 最长={max(times):.2f}秒, 最短={min(times):.2f}秒, 平均={np.mean(times):.2f}秒"
            )
        print(f"目标达成次数（基于真实覆盖率）: {sum(1 for r in all_results if r['target_reached'])}/{args.n_runs}")


if __name__ == "__main__":
    main()
