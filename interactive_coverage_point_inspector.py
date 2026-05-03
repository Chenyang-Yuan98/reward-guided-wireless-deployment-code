#!/usr/bin/env python3
"""
交互式查看 coverage landscape（2D）。

功能：
- 从 ap_analysis_results.csv 加载 (X_physical, Y_physical, coverage_rate)
- 画 2D scatter（颜色=coverage_rate）
- 鼠标点击/点选某个点后，显示该点的 (x,y) 与 coverage_rate，并在控制台打印
- 按 ESC 清除选中标记/注释
- 2D 模式支持“在图上直接画点”（Ctrl+左键添加 / 右键删除最近一个 / S 保存 / U 撤销 / C 清空）
- 3D 模式支持“在图上直接画点”（Ctrl+点选散点添加 / U 撤销 / C 清空 / S 保存）

用法（在仓库根目录 D:\\LMCOALL 下）：
  python building_analysis/interactive_coverage_point_inspector.py --building_name B18

说明：
- 你现在看到的 landscape 本质上就是“读取数据集里的 coverage_rate 数值，用 colormap 映射成颜色”绘制的散点图。
"""

import os
import sys
import argparse
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from mpl_toolkits.mplot3d import proj3d

# 兼容从绝对路径运行：确保项目根目录在 sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import building_analysis.plot_coverage_landscape as pcl


# ===== 字体/字号（可直接在这里调大）=====
# 轴标签（X/Y/Z）字号
AXIS_LABEL_FONTSIZE = 13
# 标题字号
TITLE_FONTSIZE = 13
# 刻度数字字号（X/Y/Z 的 tick labels）
TICK_LABEL_FONTSIZE = 12
# colorbar 标签与刻度字号
CBAR_LABEL_FONTSIZE = 13
CBAR_TICK_FONTSIZE = 12


def _load_cov_df(building_name: str, outputs_base: Optional[str]):
    df = pcl.load_building_data(building_name, base_path=outputs_base)
    if df is None:
        raise FileNotFoundError(
            f"找不到 {building_name} 的 coverage landscape 数据。"
            f"请检查 outputs_base={outputs_base} 下是否存在 csv/ap_analysis_results.csv"
        )
    x = df["X_physical"].to_numpy(dtype=float)
    y = df["Y_physical"].to_numpy(dtype=float)
    z = df["coverage_rate"].to_numpy(dtype=float)
    return x, y, z


def interactive_inspect(
    building_name: str,
    outputs_base: Optional[str],
    mode: str = "2d",
    snap_radius_m: float = 0.6,
    point_size: float = 10.0,
    alpha: float = 0.95,
    highlight_size: float = 140.0,
    enable_draw: bool = True,
    draw_snap_to_dataset: bool = True,
    draw_points_out: Optional[str] = None,
    show_indoor_floor: bool = True,
    save_path: Optional[str] = None,
    show: bool = True,
):
    mode = (mode or "2d").strip().lower()
    if mode not in {"2d", "3d"}:
        raise ValueError(f"--mode 仅支持 2d/3d，当前: {mode}")

    x, y, z = _load_cov_df(building_name, outputs_base)

    cmap = pcl._get_cmap()
    norm = mcolors.Normalize(vmin=float(np.nanmin(z)), vmax=float(np.nanmax(z)))

    if mode == "2d":
        fig, ax = plt.subplots(figsize=(9, 6.8))
        ax.set_title(
            f"{building_name} coverage inspector (2D)  |  click: show value  |  Ctrl+click: draw point  |  S:save  U:undo  C:clear  ESC:clear select",
            fontsize=int(TITLE_FONTSIZE),
        )
        ax.set_xlabel("X Physical Coordinate (m)", fontsize=int(AXIS_LABEL_FONTSIZE))
        ax.set_ylabel("Y Physical Coordinate (m)", fontsize=int(AXIS_LABEL_FONTSIZE))
        ax.grid(False)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(axis="both", which="major", labelsize=int(TICK_LABEL_FONTSIZE))

        sc = ax.scatter(
            x,
            y,
            c=z,
            cmap=cmap,
            norm=norm,
            s=float(point_size),
            alpha=float(alpha),
            edgecolors="none",
            marker="o",
            zorder=2,
            picker=True,  # enable pick
            pickradius=6,  # px
        )

        cbar = fig.colorbar(sc, ax=ax, shrink=0.88, aspect=30, pad=0.02)
        cbar.set_label("Coverage Rate", fontsize=int(CBAR_LABEL_FONTSIZE))
        try:
            cbar.ax.tick_params(labelsize=int(CBAR_TICK_FONTSIZE))
        except Exception:
            pass

        # 选中点高亮（红色空心圈）
        sel = ax.scatter(
            [],
            [],
            s=float(highlight_size),
            facecolors="none",
            edgecolors="#ff2d2d",
            linewidths=2.2,
            zorder=10,
        )

        ann = ax.annotate(
            "",
            xy=(0.0, 0.0),
            xytext=(12, 12),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#333333", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
            fontsize=9,
            zorder=11,
        )
        ann.set_visible(False)

        snap_r2 = float(snap_radius_m) ** 2

        # ===== “在图上画点” =====
        drawn_points: list[tuple[float, float, float, float]] = []  # (x,y,coverage,dist_m)
        draw_sc = ax.scatter(
            [],
            [],
            s=90,
            c="#ff2d2d",
            marker="o",
            edgecolors="white",
            linewidths=1.8,
            alpha=0.98,
            zorder=20,
        )
        draw_line, = ax.plot([], [], color="#ff2d2d", linewidth=2.2, alpha=0.9, zorder=19)

        def _refresh_drawn():
            if not drawn_points:
                draw_sc.set_offsets(np.empty((0, 2), dtype=float))
                draw_line.set_data([], [])
                fig.canvas.draw_idle()
                return
            xs = np.array([p[0] for p in drawn_points], dtype=float)
            ys = np.array([p[1] for p in drawn_points], dtype=float)
            draw_sc.set_offsets(np.stack([xs, ys], axis=1))
            draw_line.set_data(xs, ys)
            fig.canvas.draw_idle()

        def _snap_to_dataset(px: float, py: float):
            d2 = (x - px) ** 2 + (y - py) ** 2
            idx = int(np.argmin(d2))
            dist = float(np.sqrt(float(d2[idx])))
            return idx, dist

        def _add_draw_point(px: float, py: float):
            if not enable_draw:
                return
            if draw_snap_to_dataset:
                idx, dist = _snap_to_dataset(px, py)
                # 允许一定吸附半径（和选择一致）
                if dist > float(snap_radius_m):
                    return
                xi, yi, zi = float(x[idx]), float(y[idx]), float(z[idx])
                drawn_points.append((xi, yi, zi, dist))
                print(f"[draw add] idx={len(drawn_points)-1}  x={xi:.6f}  y={yi:.6f}  coverage_rate={zi:.6f}  dist_m={dist:.3f}")
            else:
                # 不吸附：直接记录点击坐标；coverage 用最近邻估计
                idx, dist = _snap_to_dataset(px, py)
                zi = float(z[idx])
                drawn_points.append((float(px), float(py), zi, dist))
                print(f"[draw add] idx={len(drawn_points)-1}  x={px:.6f}  y={py:.6f}  coverage_rate~={zi:.6f}  dist_m={dist:.3f}")
            _refresh_drawn()

        def _remove_nearest_draw_point(px: float, py: float):
            if not drawn_points:
                return
            xs = np.array([p[0] for p in drawn_points], dtype=float)
            ys = np.array([p[1] for p in drawn_points], dtype=float)
            d2 = (xs - px) ** 2 + (ys - py) ** 2
            j = int(np.argmin(d2))
            removed = drawn_points.pop(j)
            print(f"[draw remove] removed_idx={j}  x={removed[0]:.6f}  y={removed[1]:.6f}  coverage={removed[2]:.6f}")
            _refresh_drawn()

        def _save_draw_points(path: Optional[str]):
            if not path:
                print("[draw save] 未提供输出路径（用 --draw_points_out 指定）")
                return
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write("X_physical,Y_physical,coverage_rate,dist_m,idx\n")
                for i, (xi, yi, zi, dist) in enumerate(drawn_points):
                    f.write(f"{xi},{yi},{zi},{dist},{i}\n")
            print(f"[draw save] Saved: {path}  (N={len(drawn_points)})")

        def _set_selection(idx: int):
            xi = float(x[idx])
            yi = float(y[idx])
            zi = float(z[idx])
            sel.set_offsets(np.array([[xi, yi]], dtype=float))
            ann.xy = (xi, yi)
            ann.set_text(f"x={xi:.3f} m\\ny={yi:.3f} m\\ncoverage={zi:.4f}")
            ann.set_visible(True)
            print(f"[selected] idx={idx}  x={xi:.6f}  y={yi:.6f}  coverage_rate={zi:.6f}")
            fig.canvas.draw_idle()

        def _clear_selection():
            sel.set_offsets(np.empty((0, 2), dtype=float))
            ann.set_visible(False)
            fig.canvas.draw_idle()

        def on_pick(event):
            if event.artist is not sc:
                return
            ind = getattr(event, "ind", None)
            if ind is None or len(ind) == 0:
                return
            idx = int(event.ind[0])
            _set_selection(idx)

        def on_click(event):
            if event.inaxes is not ax:
                return
            if event.xdata is None or event.ydata is None:
                return
            px = float(event.xdata)
            py = float(event.ydata)
            # Ctrl+左键：添加绘点
            if enable_draw and bool(getattr(event, "key", None)) and str(event.key).lower() in {"control", "ctrl"}:
                if int(getattr(event, "button", 1)) == 1:
                    _add_draw_point(px, py)
                    return
            # 右键：删除最近一个绘点
            if enable_draw and int(getattr(event, "button", 1)) == 3:
                _remove_nearest_draw_point(px, py)
                return

            d2 = (x - px) ** 2 + (y - py) ** 2
            idx = int(np.argmin(d2))
            if float(d2[idx]) <= snap_r2:
                _set_selection(idx)

        def on_key(event):
            k = (event.key or "").lower()
            if k in {"escape", "esc"}:
                _clear_selection()
            if enable_draw and k == "u":
                if drawn_points:
                    removed = drawn_points.pop(-1)
                    print(f"[draw undo] x={removed[0]:.6f}  y={removed[1]:.6f}  coverage={removed[2]:.6f}")
                    _refresh_drawn()
            if enable_draw and k == "c":
                if drawn_points:
                    drawn_points.clear()
                    print("[draw clear] cleared")
                    _refresh_drawn()
            if enable_draw and k == "s":
                _save_draw_points(draw_points_out)

        fig.canvas.mpl_connect("pick_event", on_pick)
        fig.canvas.mpl_connect("button_press_event", on_click)
        fig.canvas.mpl_connect("key_press_event", on_key)
        # 3D + overlay axes 与 tight_layout 不兼容（会有警告），改用手动布局
        fig.subplots_adjust(left=0.02, right=0.90, bottom=0.05, top=0.93)
    else:
        # 3D 模式：
        # - pick: 高亮数据集点
        # - Ctrl+pick: 把数据集点加入“画点/连线”
        # - Shift+左键（空白处也可）：在空间里选择任意 (x,y)（射线与地面相交），并给出 coverage 近邻估计
        # 尺寸比例/视角参考 plot_coverage_landscape.py
        fig = plt.figure(figsize=(8.5, 6.5))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        ax.set_title(
            f"{building_name} coverage inspector (3D)  |  pick: highlight  |  Ctrl+pick: draw  |  Shift+click: free pick  |  S:save  U:undo  C:clear  ESC:clear",
            fontsize=int(TITLE_FONTSIZE),
        )
        ax.set_xlabel("X Physical Coordinate (m)", fontsize=int(AXIS_LABEL_FONTSIZE))
        ax.set_ylabel("Y Physical Coordinate (m)", fontsize=int(AXIS_LABEL_FONTSIZE))
        ax.set_zlabel("Coverage Rate", fontsize=int(AXIS_LABEL_FONTSIZE))
        ax.view_init(elev=30, azim=45)
        # 关闭 3D 网格线（兼容不同 matplotlib 版本）
        try:
            pcl._disable_3d_grid(ax)
        except Exception:
            ax.grid(False)

        # 关键：让 zorder 生效（否则 3D 会按深度自动排序，红点/红线可能被遮挡）
        # 关闭自动计算 zorder 后，我们可以用更大的 zorder 强制红点/红线永远画在最后。
        if hasattr(ax, "computed_zorder"):
            try:
                ax.computed_zorder = False
            except Exception:
                pass

        # 底部室内点（建筑结构“底图”）
        if bool(show_indoor_floor) and getattr(pcl, "PLOT_INDOOR_FLOOR_POINTS", False):
            indoor_x, indoor_y = pcl.get_indoor_points_physical_coords(building_name)
            if indoor_x is not None and indoor_y is not None and len(indoor_x) > 0:
                ax.scatter(
                    indoor_x,
                    indoor_y,
                    np.full_like(indoor_x, float(getattr(pcl, "INDOOR_FLOOR_Z", 0.0))),
                    c=str(getattr(pcl, "INDOOR_POINT_COLOR", "#7a7a7a")),
                    s=float(getattr(pcl, "INDOOR_POINT_SIZE", 2.4)),
                    alpha=float(getattr(pcl, "INDOOR_POINT_ALPHA", 0.78)),
                    edgecolors="none",
                    marker=".",
                    zorder=0,
                )

        sc = ax.scatter(
            x,
            y,
            z,
            c=z,
            cmap=cmap,
            norm=norm,
            s=float(point_size),
            alpha=float(alpha),
            edgecolors="none",
            marker="o",
            depthshade=True,
            picker=True,
            pickradius=6,
            zorder=1,
        )
        cbar = fig.colorbar(sc, ax=ax, shrink=0.78, aspect=28, pad=0.03)
        cbar.set_label("Coverage Rate", fontsize=int(CBAR_LABEL_FONTSIZE))
        try:
            cbar.ax.tick_params(labelsize=int(CBAR_TICK_FONTSIZE))
        except Exception:
            pass

        # 3D tick label 字号（matplotlib 的 3D axis 需要分别设置）
        try:
            ax.tick_params(axis="x", which="major", labelsize=int(TICK_LABEL_FONTSIZE))
            ax.tick_params(axis="y", which="major", labelsize=int(TICK_LABEL_FONTSIZE))
            ax.tick_params(axis="z", which="major", labelsize=int(TICK_LABEL_FONTSIZE))
        except Exception:
            pass

        # 让 3D 尺寸比例更接近 2D（每单位一致），并把刻度密度调得更舒服
        try:
            pcl._apply_tick_spacing(ax, pcl.XY_TICK_STEP_M, pcl.XY_TICK_STEP_M, getattr(pcl, "Z_TICK_STEP", None))
            if getattr(pcl, "Z_TICK_STEP", None) is None:
                pcl._apply_z_tick_density_match_xy(ax, x, y, pcl.XY_TICK_STEP_M, pcl.XY_TICK_STEP_M)
            pcl._set_equal_xy_unit_scale(ax, x, y, z)
        except Exception:
            pass

        # 高亮点（红色实心点 + 白边），并稍微抬高一点 z
        z_range = float(np.nanmax(z) - np.nanmin(z)) + 1e-9
        z_eps = float(max(0.01 * z_range, 0.01))
        sel3d = ax.scatter(
            [],
            [],
            [],
            c="#ff2d2d",
            s=float(highlight_size) * 1.2,
            marker="o",
            edgecolors="white",
            linewidths=1.8,
            alpha=1.0,
            depthshade=False,
            zorder=60,
        )

        # ===== 3D “在图上画点”：只能通过 pick 已有点来添加（3D 空白点击无法得到深度） =====
        drawn_points_3d: list[tuple[float, float, float, int]] = []  # (x,y,z, dataset_idx)
        draw_sc3d = ax.scatter(
            [],
            [],
            [],
            c="#ff2d2d",
            s=80,
            marker="o",
            edgecolors="white",
            linewidths=1.6,
            alpha=0.98,
            depthshade=False,
            zorder=55,
        )
        (draw_line3d,) = ax.plot([], [], [], color="#ff2d2d", linewidth=2.2, alpha=0.9, zorder=50)

        def _refresh_drawn_3d():
            if not drawn_points_3d:
                draw_sc3d._offsets3d = (np.array([]), np.array([]), np.array([]))
                draw_line3d.set_data([], [])
                draw_line3d.set_3d_properties([])
                fig.canvas.draw_idle()
                return
            xs = np.array([p[0] for p in drawn_points_3d], dtype=float)
            ys = np.array([p[1] for p in drawn_points_3d], dtype=float)
            zs = np.array([p[2] for p in drawn_points_3d], dtype=float) + z_eps
            draw_sc3d._offsets3d = (xs, ys, zs)
            draw_line3d.set_data(xs, ys)
            draw_line3d.set_3d_properties(zs)
            fig.canvas.draw_idle()

        def _save_draw_points_3d(path: Optional[str]):
            if not path:
                print("[draw save] 未提供输出路径（用 --draw_points_out 指定）")
                return
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write("X_physical,Y_physical,coverage_rate,dataset_idx,order\n")
                for order, (xi, yi, zi, didx) in enumerate(drawn_points_3d):
                    f.write(f"{xi},{yi},{zi},{didx},{order}\n")
            print(f"[draw save] Saved: {path}  (N={len(drawn_points_3d)})")

        info = ax.text2D(
            0.02,
            0.98,
            "",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#333333", alpha=0.92),
        )
        info.set_visible(False)

        def _estimate_coverage(px: float, py: float, k: int = 6):
            """用最近邻/加权近邻估计指定 (x,y) 的 coverage，用于 free pick。"""
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2.size == 0:
                return float("nan"), float("nan")
            k = int(max(1, min(int(k), int(d2.size))))
            idxs = np.argpartition(d2, kth=k - 1)[:k]
            dd = np.sqrt(np.maximum(d2[idxs], 1e-12))
            w = 1.0 / dd
            z_est = float(np.sum(w * z[idxs]) / np.sum(w))
            return z_est, float(np.min(dd))

        def _ray_to_plane_xy(event, plane_z: float):
            """
            将鼠标像素位置转为 3D 视线，并与 z=plane_z 平面求交，返回 (x,y)。
            仅在点击发生在 axes 区域内时返回。
            """
            # event.x/y 是像素坐标；先转为 axes 坐标系 (0..1)
            ax_xy = ax.transAxes.inverted().transform((event.x, event.y))
            ax_x, ax_y = float(ax_xy[0]), float(ax_xy[1])
            if not (0.0 <= ax_x <= 1.0 and 0.0 <= ax_y <= 1.0):
                return None
            x_ndc = ax_x * 2.0 - 1.0
            y_ndc = ax_y * 2.0 - 1.0
            # 取 near/far 两个点，反投影回数据坐标系，得到一条射线
            x1, y1, z1 = proj3d.inv_transform(x_ndc, y_ndc, -1.0, ax.get_proj())
            x2, y2, z2 = proj3d.inv_transform(x_ndc, y_ndc, 1.0, ax.get_proj())
            p1 = np.array([x1, y1, z1], dtype=float)
            p2 = np.array([x2, y2, z2], dtype=float)
            dz = float(p2[2] - p1[2])
            if abs(dz) < 1e-12:
                return None
            t = (float(plane_z) - float(p1[2])) / dz
            p = p1 + t * (p2 - p1)
            return float(p[0]), float(p[1])

        def _set_selection(idx: int):
            xi = float(x[idx])
            yi = float(y[idx])
            zi = float(z[idx])
            # 3D scatter offsets: use _offsets3d
            sel3d._offsets3d = (np.array([xi]), np.array([yi]), np.array([zi + z_eps]))
            info.set_text(f"idx={idx}\\nx={xi:.3f} m\\ny={yi:.3f} m\\ncoverage={zi:.4f}")
            info.set_visible(True)
            print(f"[selected] idx={idx}  x={xi:.6f}  y={yi:.6f}  coverage_rate={zi:.6f}")
            fig.canvas.draw_idle()

        def _add_draw_point_3d(idx: int):
            if not enable_draw:
                return
            xi = float(x[idx])
            yi = float(y[idx])
            zi = float(z[idx])
            drawn_points_3d.append((xi, yi, zi, int(idx)))
            print(f"[draw add] order={len(drawn_points_3d)-1}  dataset_idx={idx}  x={xi:.6f}  y={yi:.6f}  coverage_rate={zi:.6f}")
            _refresh_drawn_3d()

        def _set_free_pick(px: float, py: float):
            # 地面平面 z=INDOOR_FLOOR_Z，显示用 coverage 估计 z（更像“在空间里选点”）
            z_est, dist = _estimate_coverage(px, py, k=6)
            zi = z_est
            sel3d._offsets3d = (np.array([px]), np.array([py]), np.array([zi + z_eps]))
            info.set_text(f"free pick\\nx={px:.3f} m\\ny={py:.3f} m\\ncoverage~={zi:.4f}\\n(nn dist={dist:.2f}m)")
            info.set_visible(True)
            print(f"[free pick] x={px:.6f}  y={py:.6f}  coverage_est={zi:.6f}  nn_dist_m={dist:.3f}")
            fig.canvas.draw_idle()

        def _undo_draw_3d():
            if not drawn_points_3d:
                return
            removed = drawn_points_3d.pop(-1)
            print(f"[draw undo] x={removed[0]:.6f}  y={removed[1]:.6f}  coverage={removed[2]:.6f}")
            _refresh_drawn_3d()

        def _clear_draw_3d():
            if not drawn_points_3d:
                return
            drawn_points_3d.clear()
            print("[draw clear] cleared")
            _refresh_drawn_3d()

        def _clear_selection():
            sel3d._offsets3d = (np.array([]), np.array([]), np.array([]))
            info.set_visible(False)
            fig.canvas.draw_idle()

        def on_pick(event):
            if event.artist is not sc:
                return
            ind = getattr(event, "ind", None)
            if ind is None or len(ind) == 0:
                return
            idx = int(ind[0])
            # Ctrl+pick：加入“画点”路径；普通 pick：仅高亮查看
            key = (getattr(getattr(event, "mouseevent", None), "key", "") or "").lower()
            if enable_draw and key in {"control", "ctrl"}:
                _add_draw_point_3d(idx)
            else:
                _set_selection(idx)

        def on_click(event):
            # Shift+左键：free pick（不依赖 pick）
            if event.inaxes is not ax:
                return
            if int(getattr(event, "button", 0) or 0) != 1:
                return
            key = (getattr(event, "key", "") or "").lower()
            if key not in {"shift"}:
                return
            plane_z = float(getattr(pcl, "INDOOR_FLOOR_Z", 0.0))
            xy = _ray_to_plane_xy(event, plane_z=plane_z)
            if xy is None:
                return
            px, py = xy
            _set_free_pick(px, py)

        def on_key(event):
            k = (event.key or "").lower()
            if k in {"escape", "esc"}:
                _clear_selection()
            if enable_draw and k == "u":
                _undo_draw_3d()
            if enable_draw and k == "c":
                _clear_draw_3d()
            if enable_draw and k == "s":
                _save_draw_points_3d(draw_points_out)

        fig.canvas.mpl_connect("pick_event", on_pick)
        fig.canvas.mpl_connect("button_press_event", on_click)
        fig.canvas.mpl_connect("key_press_event", on_key)
        # 3D + overlay axes 与 tight_layout 不兼容（会有警告），用手动布局
        fig.subplots_adjust(left=0.02, right=0.90, bottom=0.05, top=0.93)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="交互式查看 coverage scatter：点击点显示坐标与 coverage_rate")
    p.add_argument("--building_name", type=str, default="B5", help="例如 B18 / B5")
    p.add_argument("--mode", type=str, default="2d", choices=["2d", "3d"], help="交互模式：2d / 3d")
    p.add_argument(
        "--outputs_base",
        type=str,
        default=None,
        help="coverage landscape 的 base_path（默认使用 plot_coverage_landscape.py 的默认值：building_analysis/outputs/1ap）",
    )
    p.add_argument("--snap_radius_m", type=float, default=0.6, help="点击吸附半径（米），默认 0.6m")
    p.add_argument("--point_size", type=float, default=10.0, help="背景点大小")
    p.add_argument("--alpha", type=float, default=0.95, help="背景点透明度")
    p.add_argument("--highlight_size", type=float, default=140.0, help="被选中点的高亮大小")
    p.add_argument("--show_indoor_floor", action="store_true", default=True, help="3D 模式显示建筑底层室内点（z=0，默认 True）")
    p.add_argument("--no_indoor_floor", action="store_false", dest="show_indoor_floor", help="3D 模式不显示建筑底层室内点")
    p.add_argument("--no_draw", action="store_true", help="禁用 2D 画点功能")
    p.add_argument("--draw_no_snap", action="store_true", help="2D 画点时不吸附到数据集点（默认吸附）")
    p.add_argument("--draw_points_out", type=str, default="", help="2D 画点保存 CSV 路径（按 S 保存时使用）")
    p.add_argument("--save_path", type=str, default="", help="可选：保存一张静态 png（不影响交互）")
    p.add_argument("--show", action="store_true", default=True, help="弹窗显示（默认 True）")
    p.add_argument("--no_show", action="store_false", dest="show", help="不弹窗（用于测试/只保存）")
    args = p.parse_args()

    save_path = (args.save_path or "").strip() or None
    interactive_inspect(
        building_name=str(args.building_name),
        outputs_base=args.outputs_base,
        mode=str(args.mode),
        snap_radius_m=float(args.snap_radius_m),
        point_size=float(args.point_size),
        alpha=float(args.alpha),
        highlight_size=float(args.highlight_size),
        enable_draw=not bool(args.no_draw),
        draw_snap_to_dataset=not bool(args.draw_no_snap),
        draw_points_out=((args.draw_points_out or "").strip() or None),
        # 3D 底图开关
        show_indoor_floor=bool(args.show_indoor_floor),
        save_path=save_path,
        show=bool(args.show),
    )


if __name__ == "__main__":
    main()


