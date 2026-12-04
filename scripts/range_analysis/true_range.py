#!/usr/bin/env python3
"""Sensor-to-object range for every test observation, from the recorded poses.

The benchmark metadata stores, per scene frame, the global pose of the LiDAR
(`frame_infos[fid]['ego_pose']`, 4x4) and of every object present
(`frame_infos[fid]['obj_poses'][token]`). An observation (token, frame_number)
indexes `scene_infos[scene]['frame_ids'][frame_number]`, so the range is simply
the distance between the two translations. This replaces the point-spacing
proxy of the first revision.

  python scripts/range_analysis/true_range.py
"""
import pickle
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
META = REPO / 'Datasets/NuScenes-ReID/data/lstk/sparse-trainval-det-both/metadata/metadata.pkl'
OBS_CSV = REPO / 'revision/results/v2-newCALMNet/range_analysis/observation_metadata.csv'
OUT = REPO / 'revision/results/v3/range/observation_metadata_truerange.csv'


def main():
    obs = pd.read_csv(OBS_CSV)
    m = pickle.load(open(META, 'rb'))
    fi, si = m['frame_infos'], m['scene_infos']
    tok2scene = {}
    for fid, fr in fi.items():
        for tok in fr['obj_poses']:
            tok2scene.setdefault(tok, fr['scene_id'])
    rng, hrng, n_missing = [], [], 0
    for tok, frame in zip(obs.object_token, obs.frame):
        sid = tok2scene.get(tok)
        r = hr = np.nan
        if sid is not None:
            fids = si[sid]['frame_ids']
            if 0 <= frame < len(fids):
                fr = fi[fids[frame]]
                if tok in fr['obj_poses']:
                    d = fr['obj_poses'][tok][:3, 3] - fr['ego_pose'][:3, 3]
                    r = float(np.linalg.norm(d)); hr = float(np.linalg.norm(d[:2]))
        if np.isnan(r):
            n_missing += 1
        rng.append(r); hrng.append(hr)
    obs['true_range_m'] = rng
    obs['true_range_xy_m'] = hrng
    OUT.parent.mkdir(parents=True, exist_ok=True)
    obs.to_csv(OUT, index=False)
    ok = obs.true_range_m.notna()
    print(f'{len(obs)} observations, {n_missing} without pose')
    print(obs.loc[ok, ['true_range_m', 'est_range_m', 'num_points']].describe())
    from scipy.stats import spearmanr, pearsonr
    print('spearman(true, proxy)=%.3f  pearson=%.3f' % (spearmanr(obs.true_range_m[ok], obs.est_range_m[ok])[0],
                                                       pearsonr(obs.true_range_m[ok], obs.est_range_m[ok])[0]))
    print('spearman(true, num_points)=%.3f' % spearmanr(obs.true_range_m[ok], obs.num_points[ok])[0])


if __name__ == '__main__':
    main()
