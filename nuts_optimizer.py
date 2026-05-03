#!/usr/bin/env python3
"""
NUTS baseline for AP deployment optimization on a reward-induced target.
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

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


class RewardNUTSOptimizer(SMCOptimizer):
    MIN_STEP_SIZE = 1e-3
    MAX_STEP_SIZE = 1.0

    def _latent_to_position(self, z: torch.Tensor) -> torch.Tensor:
        x = torch.sigmoid(z)
        return torch.clamp(x, 1e-4, 1.0 - 1e-4)

    def _project_for_eval(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.add_noise(x, 0.0)
        return self._canonicalize_particles(projected)

    def _reward_terms(
        self,
        x: torch.Tensor,
        constraint_penalty: float,
        min_ap_separation: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        coverage = self.predict_coverage(x).squeeze()
        coords = x.view(-1, self.num_ap, 2)
        expanded = self.indoor_coords.unsqueeze(0).expand(coords.size(0), -1, -1)
        dists = torch.cdist(coords, expanded)
        indoor_penalty = (dists.min(dim=-1).values ** 2).sum(dim=1)
        separation_penalty = torch.zeros(x.size(0), device=x.device)
        if self.num_ap > 1 and min_ap_separation > 0:
            for i in range(self.num_ap):
                for j in range(i + 1, self.num_ap):
                    pair_dist = torch.norm(coords[:, i] - coords[:, j], dim=1)
                    separation_penalty = separation_penalty + torch.relu(
                        min_ap_separation - pair_dist
                    ) ** 2
        penalty = indoor_penalty + separation_penalty
        reward = coverage - constraint_penalty * penalty
        return reward, coverage

    def _log_prob_and_grad(
        self,
        z: torch.Tensor,
        inverse_temp: float,
        constraint_penalty: float,
        min_ap_separation: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_var = z.clone().detach().requires_grad_(True)
        x = self._latent_to_position(z_var).unsqueeze(0)
        reward, coverage = self._reward_terms(x, constraint_penalty, min_ap_separation)
        log_prob = inverse_temp * reward.sum()
        grad = torch.autograd.grad(log_prob, z_var)[0]
        return log_prob.detach(), grad.detach(), coverage.detach()

    def _joint_log_prob(
        self,
        z: torch.Tensor,
        r: torch.Tensor,
        inverse_temp: float,
        constraint_penalty: float,
        min_ap_separation: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_prob, grad, coverage = self._log_prob_and_grad(
            z, inverse_temp, constraint_penalty, min_ap_separation
        )
        joint = log_prob - 0.5 * torch.dot(r, r)
        return joint, grad, coverage

    def _leapfrog(
        self,
        z: torch.Tensor,
        r: torch.Tensor,
        grad: torch.Tensor,
        step_size: float,
        inverse_temp: float,
        constraint_penalty: float,
        min_ap_separation: float,
    ):
        r_half = r + 0.5 * step_size * grad
        z_new = z + step_size * r_half
        log_prob_new, grad_new, coverage_new = self._log_prob_and_grad(
            z_new, inverse_temp, constraint_penalty, min_ap_separation
        )
        r_new = r_half + 0.5 * step_size * grad_new
        joint_new = log_prob_new - 0.5 * torch.dot(r_new, r_new)
        return z_new, r_new, grad_new, joint_new, coverage_new

    def _stop_criterion(
        self,
        z_minus: torch.Tensor,
        z_plus: torch.Tensor,
        r_minus: torch.Tensor,
        r_plus: torch.Tensor,
    ) -> bool:
        delta = z_plus - z_minus
        return (torch.dot(delta, r_minus) >= 0) and (torch.dot(delta, r_plus) >= 0)

    def _find_reasonable_step_size(
        self,
        z: torch.Tensor,
        inverse_temp: float,
        constraint_penalty: float,
        min_ap_separation: float,
    ) -> float:
        step_size = 1.0
        r = torch.randn_like(z)
        joint, grad, _ = self._joint_log_prob(
            z, r, inverse_temp, constraint_penalty, min_ap_separation
        )
        _, _, _, joint_new, _ = self._leapfrog(
            z, r, grad, step_size, inverse_temp, constraint_penalty, min_ap_separation
        )
        direction = 1.0 if (joint_new - joint).item() > math.log(0.5) else -1.0
        while True:
            step_size = step_size * (2.0 ** direction)
            _, _, _, joint_new, _ = self._leapfrog(
                z, r, grad, step_size, inverse_temp, constraint_penalty, min_ap_separation
            )
            log_accept_ratio = (joint_new - joint).item()
            if (direction == 1.0 and log_accept_ratio < math.log(0.5)) or (
                direction == -1.0 and log_accept_ratio > math.log(0.5)
            ):
                break
            if step_size < 1e-4 or step_size > 1e2:
                break
        step_size = min(max(step_size, self.MIN_STEP_SIZE), self.MAX_STEP_SIZE)
        return float(step_size)

    def _build_tree(
        self,
        z: torch.Tensor,
        r: torch.Tensor,
        grad: torch.Tensor,
        log_u: float,
        direction: int,
        depth: int,
        step_size: float,
        joint0: float,
        inverse_temp: float,
        constraint_penalty: float,
        min_ap_separation: float,
        delta_max: float = 1000.0,
    ):
        if depth == 0:
            z1, r1, grad1, joint1, coverage1 = self._leapfrog(
                z,
                r,
                grad,
                direction * step_size,
                inverse_temp,
                constraint_penalty,
                min_ap_separation,
            )
            joint1_val = joint1.item()
            n1 = int(log_u <= joint1_val)
            s1 = int(log_u < joint1_val + delta_max)
            alpha = min(1.0, math.exp(joint1_val - joint0))
            return z1, r1, grad1, z1, r1, grad1, z1, grad1, coverage1, n1, s1, alpha, 1

        (
            z_minus,
            r_minus,
            grad_minus,
            z_plus,
            r_plus,
            grad_plus,
            z_prime,
            grad_prime,
            coverage_prime,
            n_prime,
            s_prime,
            alpha,
            n_alpha,
        ) = self._build_tree(
            z,
            r,
            grad,
            log_u,
            direction,
            depth - 1,
            step_size,
            joint0,
            inverse_temp,
            constraint_penalty,
            min_ap_separation,
            delta_max,
        )
        if s_prime == 1:
            if direction == -1:
                (
                    z_minus,
                    r_minus,
                    grad_minus,
                    _,
                    _,
                    _,
                    z_second,
                    grad_second,
                    coverage_second,
                    n_second,
                    s_second,
                    alpha_second,
                    n_alpha_second,
                ) = self._build_tree(
                    z_minus,
                    r_minus,
                    grad_minus,
                    log_u,
                    direction,
                    depth - 1,
                    step_size,
                    joint0,
                    inverse_temp,
                    constraint_penalty,
                    min_ap_separation,
                    delta_max,
                )
            else:
                (
                    _,
                    _,
                    _,
                    z_plus,
                    r_plus,
                    grad_plus,
                    z_second,
                    grad_second,
                    coverage_second,
                    n_second,
                    s_second,
                    alpha_second,
                    n_alpha_second,
                ) = self._build_tree(
                    z_plus,
                    r_plus,
                    grad_plus,
                    log_u,
                    direction,
                    depth - 1,
                    step_size,
                    joint0,
                    inverse_temp,
                    constraint_penalty,
                    min_ap_separation,
                    delta_max,
                )
            if n_prime + n_second > 0 and np.random.rand() < (
                n_second / max(n_prime + n_second, 1)
            ):
                z_prime = z_second
                grad_prime = grad_second
                coverage_prime = coverage_second
            n_prime += n_second
            s_prime = s_second and self._stop_criterion(
                z_minus, z_plus, r_minus, r_plus
            )
            alpha += alpha_second
            n_alpha += n_alpha_second
        return (
            z_minus,
            r_minus,
            grad_minus,
            z_plus,
            r_plus,
            grad_plus,
            z_prime,
            grad_prime,
            coverage_prime,
            n_prime,
            s_prime,
            alpha,
            n_alpha,
        )

    def optimize(
        self,
        n_particles: int = 8,
        n_samples: int = 200,
        n_warmup: int = 100,
        max_depth: int = 6,
        inverse_temp: float = 20.0,
        custom_positions: Optional[List[List[float]]] = None,
        constraint_penalty: float = 10.0,
        min_ap_separation: float = 0.0,
        target_accept: float = 0.8,
        target_coverage: Optional[float] = None,
    ) -> Dict:
        start_time = time.time()
        print("\n=== Starting Reward-NUTS optimization ===")
        print(f"samples: {n_samples}, warmup: {n_warmup}, max_depth: {max_depth}")
        print(f"inverse temperature: {inverse_temp}, target accept: {target_accept}")

        init_particles = self.initialize_particles(n_particles, custom_positions)
        init_cov = self.predict_coverage(init_particles).squeeze()
        init_best_idx = init_cov.argmax().item()
        current_x = init_particles[init_best_idx : init_best_idx + 1].clone()
        current_z = torch.logit(torch.clamp(current_x.squeeze(0), 1e-4, 1.0 - 1e-4))
        initial_particles = init_particles.clone()

        history = OptimizationBase.initialize_optimization_history()
        best_coverage, best_position, _ = OptimizationBase.initialize_best_tracking()
        best_ray_coverage = None

        mean_cov, std_cov, max_cov, max_idx, best_pos = OptimizationBase.compute_iteration_statistics(
            init_particles, init_cov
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
        OptimizationBase.record_iteration_history(
            history,
            0,
            max_cov,
            mean_cov,
            std_cov,
            best_pos,
            init_particles,
            np.ones(init_particles.size(0)) / init_particles.size(0),
            best_position,
            best_coverage,
        )

        step_size = self._find_reasonable_step_size(
            current_z, inverse_temp, constraint_penalty, min_ap_separation
        )
        mu = math.log(10.0 * step_size)
        step_size_bar = 1.0
        h_bar = 0.0
        gamma = 0.05
        t0 = 10.0
        kappa = 0.75
        total_iters = n_warmup + n_samples
        collected = []
        accept_rates = []

        for iteration in range(total_iters):
            r0 = torch.randn_like(current_z)
            joint0, grad0, _ = self._joint_log_prob(
                current_z, r0, inverse_temp, constraint_penalty, min_ap_separation
            )
            log_u = joint0.item() - np.random.exponential(1.0)
            z_minus = current_z.clone()
            z_plus = current_z.clone()
            r_minus = r0.clone()
            r_plus = r0.clone()
            grad_minus = grad0.clone()
            grad_plus = grad0.clone()
            z_proposal = current_z.clone()
            n = 1
            s = 1
            depth = 0
            alpha = 0.0
            n_alpha = 0

            while s == 1 and depth < max_depth:
                direction = 1 if np.random.rand() < 0.5 else -1
                if direction == -1:
                    (
                        z_minus,
                        r_minus,
                        grad_minus,
                        _,
                        _,
                        _,
                        z_candidate,
                        _,
                        _,
                        n_candidate,
                        s_candidate,
                        alpha_candidate,
                        n_alpha_candidate,
                    ) = self._build_tree(
                        z_minus,
                        r_minus,
                        grad_minus,
                        log_u,
                        direction,
                        depth,
                        step_size,
                        joint0.item(),
                        inverse_temp,
                        constraint_penalty,
                        min_ap_separation,
                    )
                else:
                    (
                        _,
                        _,
                        _,
                        z_plus,
                        r_plus,
                        grad_plus,
                        z_candidate,
                        _,
                        _,
                        n_candidate,
                        s_candidate,
                        alpha_candidate,
                        n_alpha_candidate,
                    ) = self._build_tree(
                        z_plus,
                        r_plus,
                        grad_plus,
                        log_u,
                        direction,
                        depth,
                        step_size,
                        joint0.item(),
                        inverse_temp,
                        constraint_penalty,
                        min_ap_separation,
                    )
                if s_candidate == 1 and n + n_candidate > 0 and np.random.rand() < (
                    n_candidate / (n + n_candidate)
                ):
                    z_proposal = z_candidate.clone()
                n += n_candidate
                s = s_candidate and self._stop_criterion(
                    z_minus, z_plus, r_minus, r_plus
                )
                depth += 1
                alpha += alpha_candidate
                n_alpha += n_alpha_candidate

            accept_rate = alpha / max(n_alpha, 1)
            accept_rates.append(accept_rate)

            if iteration < n_warmup:
                h_bar = (1.0 - 1.0 / (iteration + t0 + 1.0)) * h_bar + (
                    1.0 / (iteration + t0 + 1.0)
                ) * (target_accept - accept_rate)
                log_step = mu - math.sqrt(iteration + 1.0) / gamma * h_bar
                step_size = math.exp(log_step)
                step_size = min(max(step_size, self.MIN_STEP_SIZE), self.MAX_STEP_SIZE)
                eta = (iteration + 1.0) ** (-kappa)
                step_size_bar = math.exp(
                    eta * log_step + (1.0 - eta) * math.log(step_size_bar)
                )
                step_size_bar = min(
                    max(step_size_bar, self.MIN_STEP_SIZE), self.MAX_STEP_SIZE
                )
            else:
                step_size = min(
                    max(step_size_bar, self.MIN_STEP_SIZE), self.MAX_STEP_SIZE
                )

            current_z = z_proposal.clone()
            current_eval = self._project_for_eval(
                self._latent_to_position(current_z).unsqueeze(0)
            )
            coverage_values = self.predict_coverage(current_eval).squeeze().reshape(1)
            mean_cov, std_cov, max_cov, max_idx, best_pos = OptimizationBase.compute_iteration_statistics(
                current_eval, coverage_values
            )
            best_coverage, best_position, _ = OptimizationBase.update_best_result(
                current_eval,
                max_cov,
                best_pos,
                max_idx,
                best_coverage,
                best_position,
                self._validate_particle_in_indoor_space,
                iteration,
            )
            OptimizationBase.record_iteration_history(
                history,
                iteration,
                max_cov,
                mean_cov,
                std_cov,
                best_pos,
                current_eval,
                np.array([1.0]),
                best_position,
                best_coverage,
            )

            if iteration >= n_warmup:
                collected.append(current_eval.squeeze(0).detach().cpu().numpy())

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

            if iteration % 10 == 0 or iteration == 0:
                phase = "warmup" if iteration < n_warmup else "sample"
                msg = (
                    f"NUTS {phase} iter {iteration + 1:3d}: best={max_cov:.4f}, "
                    f"accept={accept_rate:.3f}, step={step_size:.4f}"
                )
                if raytracer_coverage is not None:
                    msg += f", ray={raytracer_coverage:.4f}"
                print(msg)

        if collected:
            final_particles = torch.tensor(
                np.stack(collected), dtype=torch.float32, device=self.device
            )
        else:
            final_particles = current_eval.clone()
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
        results["acceptance_rate_mean"] = (
            float(np.mean(accept_rates)) if accept_rates else 0.0
        )
        results["step_size_final"] = float(step_size)
        results["n_warmup"] = n_warmup
        results["n_samples"] = len(collected)
        return results


DEFAULT_BUILDING_NAME = "B2"
DEFAULT_AP_MODE = "2ap"
DEFAULT_N_PARTICLES = 8
DEFAULT_N_SAMPLES = 200
DEFAULT_N_WARMUP = 100
DEFAULT_MAX_DEPTH = 6
DEFAULT_INVERSE_TEMP = 20.0
DEFAULT_TARGET_COVERAGE = 0.5
DEFAULT_THRESHOLD = 80.0
DEFAULT_N_RUNS = 5
DEFAULT_OUTPUT_DIR = "building_analysis/results"
DEFAULT_DEVICE = "auto"


def main():
    parser = argparse.ArgumentParser(description="Reward-NUTS baseline for AP placement")
    parser.add_argument("--building_name", type=str, default=DEFAULT_BUILDING_NAME)
    parser.add_argument("--ap_mode", type=str, default=DEFAULT_AP_MODE)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--n_particles", type=int, default=DEFAULT_N_PARTICLES)
    parser.add_argument("--n_samples", type=int, default=DEFAULT_N_SAMPLES)
    parser.add_argument("--n_warmup", type=int, default=DEFAULT_N_WARMUP)
    parser.add_argument("--max_depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--inverse_temp", type=float, default=DEFAULT_INVERSE_TEMP)
    parser.add_argument("--target_coverage", type=float, default=DEFAULT_TARGET_COVERAGE)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--n_runs", type=int, default=DEFAULT_N_RUNS)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument("--constraint_penalty", type=float, default=10.0)
    parser.add_argument("--min_ap_separation", type=float, default=0.0)
    parser.add_argument("--target_accept", type=float, default=0.8)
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
    optimizer = RewardNUTSOptimizer(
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
        args.output_dir, f"{args.building_name}_{date_str}_{args.ap_mode}"
    )
    all_results = []

    for run_idx in range(args.n_runs):
        print(f"\n{'=' * 60}")
        print(f"Reward-NUTS Run {run_idx + 1}/{args.n_runs}")
        print(f"{'=' * 60}")

        results = optimizer.optimize(
            n_particles=args.n_particles,
            n_samples=args.n_samples,
            n_warmup=args.n_warmup,
            max_depth=args.max_depth,
            inverse_temp=args.inverse_temp,
            custom_positions=custom_positions,
            constraint_penalty=args.constraint_penalty,
            min_ap_separation=args.min_ap_separation,
            target_accept=args.target_accept,
            target_coverage=args.target_coverage,
        )

        method_dir = os.path.join(base_dir, f"nuts_{run_idx + 1:02d}_{optimizer.num_ap}ap")
        os.makedirs(method_dir, exist_ok=True)

        optimizer.save_results(results, os.path.join(method_dir, "nuts_results.json"))
        stats = optimizer.generate_verification_report(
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
                "best_coverage": results["best_coverage"],
                "best_position": results["best_position"],
                "optimization_time": results.get("optimization_time_seconds", 0.0),
                "target_reached": results.get("target_reached", False),
                "relative_improvement": stats["improvement"]["relative_improvement"],
                "save_dir": method_dir,
            }
        )

    if args.n_runs > 1:
        coverages = [r["best_coverage"] for r in all_results]
        times = [r["optimization_time"] for r in all_results]
        reached = sum(1 for r in all_results if r["target_reached"])
        print(f"\n{'=' * 60}")
        print(f"Reward-NUTS {args.n_runs} runs summary")
        print(f"{'=' * 60}")
        for result in all_results:
            print(
                f"run {result['run']}: best={result['best_coverage']:.4f}, "
                f"time={result['optimization_time']:.2f}s, "
                f"target_reached={'yes' if result['target_reached'] else 'no'}"
            )
        print(
            f"coverage mean={np.mean(coverages):.4f}, std={np.std(coverages):.4f}, "
            f"min={np.min(coverages):.4f}, max={np.max(coverages):.4f}"
        )
        print(
            f"time mean={np.mean(times):.2f}s, std={np.std(times):.2f}s, "
            f"target reached {reached}/{args.n_runs}"
        )


if __name__ == "__main__":
    main()
