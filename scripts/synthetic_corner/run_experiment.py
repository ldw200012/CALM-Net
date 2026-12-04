"""Task A: synthetic ray-casting experiment on dihedral corners.

Compares angular (ray-casting) sampling against uniform surface sampling at
matched point counts, so that the sparsity effect and the angular-bias effect
can be separated.

Usage:
    export CUDA_VISIBLE_DEVICES=3
    python scripts/synthetic_corner/run_experiment.py
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gpu_utils import log_gpu_state, pin_gpu3  # noqa: E402

pin_gpu3()  # must happen before any torch / CUDA-backed import

import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402
import pandas as pd  # noqa: E402

from geom_utils import local_descriptors, radius_descriptors  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "synthetic_corner"

THETAS_DEG = (60.0, 90.0, 120.0)
RANGES_M = (2.0, 5.0, 10.0, 20.0, 40.0)
# elevation spacing of the common Velodyne configurations
BEAM_PRESETS = {16: 2.0, 32: 1.0, 64: 0.5}
AZIMUTH_RES_DEG = 0.2  # typical spinning-LiDAR azimuth spacing (0.1-0.4 deg)
K_NEIGHBORS = 10


def make_dihedral_corner(theta_deg: float, size: float = 1.0) -> o3d.geometry.TriangleMesh:
    """Two square faces meeting along a vertical edge at an interior angle theta.

    The shared edge (the "corner") is the vertical segment through the local
    origin; both faces recede along +x, so a sensor placed on the -x side sees
    the corner apex as the closest structure with both faces visible.
    """
    half = np.deg2rad(theta_deg) / 2.0
    h = size / 2.0
    d1 = np.array([np.cos(half), np.sin(half), 0.0])
    d2 = np.array([np.cos(half), -np.sin(half), 0.0])
    z = np.array([0.0, 0.0, 1.0])

    vertices = np.array(
        [
            -h * z,
            +h * z,
            size * d1 - h * z,
            size * d1 + h * z,
            size * d2 - h * z,
            size * d2 + h * z,
        ]
    )
    triangles = np.array([[0, 2, 3], [0, 3, 1], [0, 1, 5], [0, 5, 4]])

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles)
    )
    mesh.compute_vertex_normals()
    return mesh


def _translate(mesh: o3d.geometry.TriangleMesh, offset: np.ndarray) -> o3d.geometry.TriangleMesh:
    out = o3d.geometry.TriangleMesh(mesh)
    out.translate(offset, relative=True)
    return out


def raycast_sample(
    mesh: o3d.geometry.TriangleMesh,
    origin: np.ndarray,
    azimuth_res_deg: float,
    elevation_res_deg: float,
    az_range: tuple[float, float] = (-30.0, 30.0),
    el_range: tuple[float, float] = (-15.0, 15.0),
    az_phase: float = 0.0,
    el_phase: float = 0.0,
) -> np.ndarray:
    """Intersections of a fixed angular ray grid with the mesh -> (N, 3).

    ``az_phase`` / ``el_phase`` shift the grid within one angular step; they let
    us repeat a configuration without relying on a lucky alignment between the
    beam pattern and the corner apex.
    """
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    az = np.deg2rad(
        np.arange(az_range[0], az_range[1] + 1e-9, azimuth_res_deg) + az_phase * azimuth_res_deg
    )
    el = np.deg2rad(
        np.arange(el_range[0], el_range[1] + 1e-9, elevation_res_deg)
        + el_phase * elevation_res_deg
    )
    az_grid, el_grid = np.meshgrid(az, el, indexing="ij")
    dirs = np.stack(
        [
            np.cos(el_grid) * np.cos(az_grid),
            np.cos(el_grid) * np.sin(az_grid),
            np.sin(el_grid),
        ],
        axis=-1,
    ).reshape(-1, 3)

    rays = np.concatenate(
        [np.broadcast_to(origin.reshape(1, 3), dirs.shape), dirs], axis=1
    ).astype(np.float32)
    hits = scene.cast_rays(o3d.core.Tensor(rays))
    t_hit = hits["t_hit"].numpy()
    valid = np.isfinite(t_hit)
    if not valid.any():
        return np.zeros((0, 3), dtype=np.float64)
    return origin.reshape(1, 3) + dirs[valid] * t_hit[valid, None]


def uniform_sample(mesh: o3d.geometry.TriangleMesh, n_points: int, seed: int = 0) -> np.ndarray:
    """Uniform-density random sampling of the mesh surface (no angular bias)."""
    if n_points < 1:
        return np.zeros((0, 3), dtype=np.float64)
    o3d.utility.random.seed(seed)
    pcd = mesh.sample_points_uniformly(number_of_points=int(n_points), use_triangle_normal=False)
    return np.asarray(pcd.points)


def _radius_columns(points: np.ndarray, apex: np.ndarray, radius: float) -> dict:
    d = radius_descriptors(points, apex, radius)
    return {
        "radius_m": radius,
        "radius_planarity": d["planarity"],
        "radius_surface_variation": d["surface_variation"],
        "radius_n_points": d["n_neighbors_used"],
    }


def run(size: float, n_repeat: int, seed: int, radius_frac: float, out_csv: Path) -> pd.DataFrame:
    origin = np.zeros(3)
    radius = radius_frac * size
    rows = []

    for theta_deg, range_m in itertools.product(THETAS_DEG, RANGES_M):
        base_mesh = make_dihedral_corner(theta_deg, size=size)
        mesh = _translate(base_mesh, np.array([range_m, 0.0, 0.0]))
        apex = np.array([range_m, 0.0, 0.0])  # corner vertex, closest to the sensor

        for beams, el_res in BEAM_PRESETS.items():
            for rep in range(n_repeat):
                phase = 0.0 if n_repeat == 1 else rep / n_repeat
                pts = raycast_sample(
                    mesh,
                    origin,
                    azimuth_res_deg=AZIMUTH_RES_DEG,
                    elevation_res_deg=el_res,
                    az_phase=phase,
                    el_phase=phase,
                )
                desc = local_descriptors(pts, apex, k=K_NEIGHBORS)
                rows.append(
                    dict(
                        sampling_type="raycast",
                        theta_deg=theta_deg,
                        resolution_or_npoints=beams,
                        beams=beams,
                        elevation_res_deg=el_res,
                        azimuth_res_deg=AZIMUTH_RES_DEG,
                        range_m=range_m,
                        n_points_total=int(pts.shape[0]),
                        repeat=rep,
                        **desc,
                        **_radius_columns(pts, apex, radius),
                    )
                )

                # matched-count control: same number of points, no angular bias
                n_matched = int(pts.shape[0])
                u_pts = uniform_sample(mesh, n_matched, seed=seed + 1000 * rep + beams)
                u_desc = local_descriptors(u_pts, apex, k=K_NEIGHBORS)
                rows.append(
                    dict(
                        sampling_type="uniform",
                        theta_deg=theta_deg,
                        resolution_or_npoints=n_matched,
                        beams=beams,
                        elevation_res_deg=np.nan,
                        azimuth_res_deg=np.nan,
                        range_m=range_m,
                        n_points_total=int(u_pts.shape[0]),
                        repeat=rep,
                        **u_desc,
                        **_radius_columns(u_pts, apex, radius),
                    )
                )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def _range_delta_table(df: pd.DataFrame, value_col: str) -> list[str]:
    ray = df[df.sampling_type == "raycast"]
    piv = ray.pivot_table(
        index=["theta_deg", "beams"], columns="range_m", values=value_col, aggfunc="mean"
    )
    lines = [
        "| theta_deg | beams | "
        + " | ".join(f"r={c:g} m" for c in piv.columns)
        + " | delta (r=40 - r=2) |",
        "|" + "---|" * (len(piv.columns) + 3),
    ]
    for (theta, beams), row in piv.iterrows():
        lo, hi = row[min(piv.columns)], row[max(piv.columns)]
        delta = "n/a" if (np.isnan(lo) or np.isnan(hi)) else f"{hi - lo:+.4f}"
        cells = " | ".join("n/a" if np.isnan(v) else f"{v:.4f}" for v in row.values)
        lines.append(f"| {theta:g} | {beams} | {cells} | {delta} |")
    return lines


def _matched_table(df: pd.DataFrame, planarity_col: str, sv_col: str, n_col: str) -> list[str]:
    lines = [
        "| theta_deg | beams | range_m | n_points raycast | planarity raycast | "
        "planarity uniform | diff | surf.var raycast | surf.var uniform | diff |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    grp = df.groupby(["theta_deg", "beams", "range_m", "sampling_type"]).agg(
        planarity=(planarity_col, "mean"), sv=(sv_col, "mean"), n=(n_col, "mean")
    )
    keys = sorted({(a, b, c) for a, b, c, _ in grp.index})
    for theta, beams, rng in keys:
        try:
            r, u = grp.loc[(theta, beams, rng, "raycast")], grp.loc[(theta, beams, rng, "uniform")]
        except KeyError:
            continue

        def f(v):
            return "n/a" if np.isnan(v) else f"{v:.4f}"

        def d(a, b):
            return "n/a" if (np.isnan(a) or np.isnan(b)) else f"{a - b:+.4f}"

        lines.append(
            f"| {theta:g} | {beams} | {rng:g} | {r['n']:.1f} | {f(r['planarity'])} | "
            f"{f(u['planarity'])} | {d(r['planarity'], u['planarity'])} | "
            f"{f(r['sv'])} | {f(u['sv'])} | {d(r['sv'], u['sv'])} |"
        )
    return lines


def write_summary(df: pd.DataFrame, out_md: Path) -> None:
    """Numbers only: interpretation is left to the authors."""
    radius = df["radius_m"].iloc[0]
    lines = [
        "# Task A - Synthetic dihedral-corner sampling experiment",
        "",
        "Numbers only; no interpretation (to be written by the authors).",
        "",
        f"Setup: corner size {df.attrs.get('size', 'n/a')} m, azimuth resolution "
        f"{AZIMUTH_RES_DEG} deg, elevation resolution per beam preset "
        f"({', '.join(f'{b}-beam={r} deg' for b, r in BEAM_PRESETS.items())}), "
        f"{df['repeat'].nunique()} repeats per configuration (angular-grid phase shifts). "
        "`uniform` rows are matched to the point count of the corresponding `raycast` row.",
        "",
        "Two neighbourhood definitions are reported around the corner apex:",
        "",
        f"- **k-NN (k = {K_NEIGHBORS})**: as in paper eq. (1)-(3). Under angular sampling this "
        "neighbourhood shrinks proportionally to the range, so the sampled pattern is "
        "self-similar and the descriptor is range-invariant until the whole object carries "
        f"fewer than {K_NEIGHBORS} points.",
        f"- **fixed metric radius ({radius:g} m)**: keeps the analysed corner at a constant "
        "physical scale across ranges, so the growing physical point spacing enters the "
        "descriptor.",
        "",
        "## 1a. Ray-cast planarity vs range, k-NN neighbourhood",
        "",
        *_range_delta_table(df.dropna(subset=["planarity"]), "planarity"),
        "",
        "## 1b. Ray-cast planarity vs range, fixed metric radius",
        "",
        *_range_delta_table(df, "radius_planarity"),
        "",
        "## 1c. Ray-cast surface_variation vs range, fixed metric radius",
        "",
        *_range_delta_table(df, "radius_surface_variation"),
        "",
        "## 1d. Point counts (mean over repeats)",
        "",
    ]

    ray = df[df.sampling_type == "raycast"]
    for label, col in (
        ("total points on the corner", "n_points_total"),
        (f"points within the {radius:g} m apex ball", "radius_n_points"),
    ):
        cnt = ray.pivot_table(
            index=["theta_deg", "beams"], columns="range_m", values=col, aggfunc="mean"
        )
        lines += [
            f"Ray-cast {label}:",
            "",
            "| theta_deg | beams | " + " | ".join(f"r={c:g} m" for c in cnt.columns) + " |",
            "|" + "---|" * (len(cnt.columns) + 2),
        ]
        for (theta, beams), row in cnt.iterrows():
            lines.append(
                f"| {theta:g} | {beams} | " + " | ".join(f"{v:.1f}" for v in row.values) + " |"
            )
        lines.append("")

    lines += [
        "## 2a. Ray-cast minus uniform at matched point counts, k-NN neighbourhood",
        "",
        *_matched_table(
            df.dropna(subset=["planarity"]), "planarity", "surface_variation", "n_points_total"
        ),
        "",
        "## 2b. Ray-cast minus uniform at matched point counts, fixed metric radius",
        "",
        *_matched_table(df, "radius_planarity", "radius_surface_variation", "radius_n_points"),
    ]

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=float, default=1.0)
    parser.add_argument("--n-repeat", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--radius-frac",
        type=float,
        default=0.25,
        help="fixed metric neighbourhood radius as a fraction of the corner size",
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    gpu_log = args.output_dir / "gpu_log.txt"
    log_gpu_state(gpu_log, "task A start", torch_check=True)
    try:
        df = run(
            args.size,
            args.n_repeat,
            args.seed,
            args.radius_frac,
            args.output_dir / "raw_results.csv",
        )
        df.attrs["size"] = args.size
        write_summary(df, args.output_dir / "summary.md")
        print(f"wrote {len(df)} rows to {args.output_dir / 'raw_results.csv'}")
    finally:
        log_gpu_state(gpu_log, "task A end", torch_check=True)


if __name__ == "__main__":
    main()
