"""Task B step 1-3: per-observation metadata and corner-region eigen features.

The observation set is the union of the observations that appear in the test-set
pair list used for the reported RTMM accuracy (parsed from the cached
per-pair prediction CSVs in ``outputs/test_predictions/``), so the geometry
computed here joins row-for-row onto the accuracy analysis in
``accuracy_by_bin.py``.

Note on range: the benchmark preprocessing stores object-centric point clouds
and its ``nums_to_distance`` field is an observation index, not a distance, so no
sensor-to-object range is available on disk. We therefore estimate the range
from the measured point spacing, which is the quantity the angular-sampling
argument actually depends on (spacing grows linearly with range for a fixed
angular resolution); see ``estimate_range_m``.

Usage:
    export CUDA_VISIBLE_DEVICES=3
    python scripts/range_analysis/extract_metadata.py
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gpu_utils import log_gpu_state, pin_gpu3  # noqa: E402

pin_gpu3()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from geom_utils import local_descriptors, radius_descriptors  # noqa: E402

DEFAULT_DATA_ROOT = Path(
    "/mnt/0578ea01-61ee-40b7-84ae-4a44f210c570/Dongwook/Datasets/NuScenes-ReID/data/lstk/"
    "sparse-trainval-det-both"
)
PRED_DIR = REPO_ROOT / "outputs" / "test_predictions"
RESULTS_DIR = REPO_ROOT / "results" / "range_analysis"

K_NEIGHBORS = 10
CORNER_RADIUS_M = 0.25  # same fixed metric scale as the synthetic experiment (Task A)
# nuScenes uses a 32-beam Velodyne HDL-32E at 20 Hz: ~1085 azimuth steps per ring
# (~35k points / 32 rings), i.e. ~0.33 deg azimuth spacing. The nearest neighbour
# of a return is its in-ring neighbour, so the azimuth step (not the 1.29 deg
# elevation step) sets the median nearest-neighbour distance.
NUSCENES_AZIMUTH_RES_DEG = 360.0 / 1085.0

POS_RE = re.compile(r"^POS_((?:FP_)?[0-9a-fA-F]+)_(\d+)_(\d+)$")
NEG_RE = re.compile(r"^NEG_((?:FP_)?[0-9a-fA-F]+)_(\d+)_((?:FP_)?[0-9a-fA-F]+)_(\d+)$")

_OBJ_INFOS: dict = {}
_DATA_ROOT = DEFAULT_DATA_ROOT


def parse_pair_id(pair_id: str) -> list[tuple[str, int]]:
    """Observations referenced by a pair id -> [(object_token, frame_num), ...]."""
    m = POS_RE.match(pair_id)
    if m:
        tok, f1, f2 = m.group(1), int(m.group(2)), int(m.group(3))
        return [(tok, f1), (tok, f2)]
    m = NEG_RE.match(pair_id)
    if m:
        return [(m.group(1), int(m.group(2))), (m.group(3), int(m.group(4)))]
    raise ValueError(f"unparseable pair_id: {pair_id!r}")


def collect_observations(pred_dir: Path, models: list[str]) -> tuple[list[tuple[str, int]], dict]:
    """Unique observations plus the per-model pair tables they came from."""
    pair_tables = {}
    observations: dict[tuple[str, int], None] = {}
    for model in models:
        csv_path = pred_dir / f"{model}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"{csv_path} is missing. Produce it first with the existing inference "
                f"pipeline (tools/run_mcnemar_analysis.py) on GPU 3."
            )
        df = pd.read_csv(csv_path)
        pair_tables[model] = df
        for pid in df.pair_id:
            for obs in parse_pair_id(pid):
                observations.setdefault(obs, None)
    return list(observations), pair_tables


def estimate_range_m(point_spacing_m: float) -> float:
    """Range implied by an observed point spacing under fixed angular sampling.

    For an angular resolution ``d`` (radians), neighbouring returns on a surface
    at distance r are ~ r * d apart, so r ~ spacing / d. This inverts that
    relation with the nuScenes azimuth resolution and is therefore a *relative*
    range estimate: it is monotone in the true range but absorbs incidence
    angle, occlusion and multi-sweep accumulation into its absolute value.
    """
    if not np.isfinite(point_spacing_m) or point_spacing_m <= 0:
        return np.nan
    return float(point_spacing_m / np.tan(np.deg2rad(NUSCENES_AZIMUTH_RES_DEG)))


def median_nn_distance(xyz: np.ndarray, max_points: int = 512, seed: int = 0) -> float:
    """Median nearest-neighbour distance = measured physical point spacing."""
    n = xyz.shape[0]
    if n < 2:
        return np.nan
    if n > max_points:
        idx = np.random.default_rng(seed).choice(n, max_points, replace=False)
    else:
        idx = np.arange(n)
    sub = xyz[idx]
    d2 = ((sub[:, None, :] - xyz[None, :, :]) ** 2).sum(-1)
    d2[np.arange(idx.size), idx] = np.inf  # exclude self-distances
    nn = np.sqrt(d2.min(axis=1))
    return float(np.median(nn))


def corner_region(xyz: np.ndarray) -> tuple[np.ndarray, int]:
    """Approximate corner region: the AABB vertex best supported by real points.

    This is deliberately an approximation of "the area that structurally
    corresponds to an edge/corner of the object", not a rigorous corner
    detector: we take the 8 vertices of the axis-aligned bounding box, find the
    observed point closest to each vertex, and keep the vertex whose closest
    point is nearest to it (i.e. the box corner the point cloud actually
    supports). The eigen analysis is then anchored on that observed point.
    """
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    d2 = ((xyz[:, None, :] - corners[None, :, :]) ** 2).sum(-1)  # (N, 8)
    nearest_pt_per_corner = d2.argmin(axis=0)
    best_corner = int(d2[nearest_pt_per_corner, np.arange(8)].argmin())
    anchor_idx = int(nearest_pt_per_corner[best_corner])
    return xyz[anchor_idx], best_corner


def _init_worker(obj_infos: dict, data_root: Path) -> None:
    global _OBJ_INFOS, _DATA_ROOT
    _OBJ_INFOS, _DATA_ROOT = obj_infos, data_root


def process_observation(obs: tuple[str, int]) -> dict | None:
    obj_token, frame = obs
    info = _OBJ_INFOS.get(obj_token)
    if info is None:
        return None
    path = _DATA_ROOT / str(info["path"]) / str(frame) / f"pts_xyz_eigen_{K_NEIGHBORS}.bin"
    if not path.exists():
        return None
    arr = np.fromfile(path, dtype=np.float32).reshape(-1, 6).astype(np.float64)
    xyz = arr[:, :3]
    if xyz.shape[0] < 3:
        return None

    spacing = median_nn_distance(xyz)
    anchor, corner_idx = corner_region(xyz)
    knn = local_descriptors(xyz, anchor, k=K_NEIGHBORS)
    rad = radius_descriptors(xyz, anchor, CORNER_RADIUS_M)
    extent = xyz.max(axis=0) - xyz.min(axis=0)
    size = np.asarray(info.get("size", [np.nan] * 3), dtype=np.float64)

    return dict(
        object_token=obj_token,
        instance_id=info["id"],
        is_fp=str(info["id"]).startswith("FP_"),
        class_name=info["class_name"],
        frame=frame,
        num_points=int(xyz.shape[0]),
        num_points_metadata=int(info["num_pts"].get(frame, -1)),
        visibility=info.get("visibility", {}).get(frame),
        point_spacing_m=spacing,
        est_range_m=estimate_range_m(spacing),
        centroid_norm_m=float(np.linalg.norm(xyz.mean(axis=0))),
        extent_x=extent[0],
        extent_y=extent[1],
        extent_z=extent[2],
        box_size_w=size[0],
        box_size_l=size[1],
        box_size_h=size[2],
        corner_vertex_idx=corner_idx,
        lambda1=knn["lambda1"],
        lambda2=knn["lambda2"],
        lambda3=knn["lambda3"],
        planarity=knn["planarity"],
        surface_variation=knn["surface_variation"],
        n_neighbors_used=knn["n_neighbors_used"],
        radius_m=CORNER_RADIUS_M,
        radius_planarity=rad["planarity"],
        radius_surface_variation=rad["surface_variation"],
        radius_n_points=rad["n_neighbors_used"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--predictions-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--models", type=str, default="calm_net,dgcnn")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--limit", type=int, default=0, help="debug: cap observations")
    args = parser.parse_args()

    models = [m for m in args.models.split(",") if m.strip()]
    gpu_log = args.output_dir / "gpu_log.txt"
    log_gpu_state(gpu_log, "task B extract_metadata start", torch_check=True)

    try:
        observations, _ = collect_observations(args.predictions_dir, models)
        if args.limit:
            observations = observations[: args.limit]
        print(f"{len(observations)} unique observations from {models}")

        metadata_path = args.data_root / "metadata" / "metadata.pkl"
        print(f"loading {metadata_path} ...")
        with metadata_path.open("rb") as fh:
            obj_infos = pickle.load(fh)["obj_infos"]
        needed = {tok for tok, _ in observations}
        obj_infos = {
            k: {
                "id": v["id"],
                "class_name": v["class_name"],
                "size": np.asarray(v["size"]),
                "path": str(v["path"]),
                "num_pts": v["num_pts"],
                "visibility": v.get("visibility", {}),
            }
            for k, v in obj_infos.items()
            if k in needed
        }
        print(f"kept metadata for {len(obj_infos)} objects")

        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker, initargs=(obj_infos, args.data_root)
        ) as pool:
            rows = [r for r in pool.map(process_observation, observations, chunksize=64) if r]

        df = pd.DataFrame(rows).sort_values(["instance_id", "frame"]).reset_index(drop=True)
        out_csv = args.output_dir / "observation_metadata.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f"wrote {len(df)} observations to {out_csv}")
        print(df[["num_points", "point_spacing_m", "est_range_m", "planarity"]].describe())
    finally:
        log_gpu_state(gpu_log, "task B extract_metadata end")


if __name__ == "__main__":
    main()
