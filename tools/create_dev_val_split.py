#!/usr/bin/env python3
"""Create or inspect the fixed nuScenes dev-val scene split."""

import argparse
import json
import os.path as osp

from mmdet3d.datasets.utils import get_or_create_nuscenes_dev_val_split


def main():
    parser = argparse.ArgumentParser(
        description='Create or inspect the deterministic nuScenes dev-val split.'
    )
    parser.add_argument(
        '--version',
        default='v1.0-trainval',
        help='nuScenes version key used in ds_name_to_scene_token.pkl',
    )
    parser.add_argument(
        '--fraction',
        type=float,
        default=0.15,
        help='Fraction of official train scenes reserved for dev-val',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Seed for deterministic scene assignment',
    )
    parser.add_argument(
        '--splits-dir',
        default='Datasets/NuScenes-ReID/data/lstk/splits',
        help='Directory where split files are saved',
    )
    args = parser.parse_args()

    split_info = get_or_create_nuscenes_dev_val_split(
        version=args.version,
        filepath=args.splits_dir,
        dev_val_fraction=args.fraction,
        seed=args.seed,
    )

    version_tag = args.version.replace('.', '_')
    pkl_path = osp.join(args.splits_dir, f'dev_val_split_{version_tag}.pkl')
    json_path = pkl_path.replace('.pkl', '.json')

    print('\nDev-val split summary')
    print('=' * 60)
    print(f'Version:                 {split_info["version"]}')
    print(f'Official train scenes:   {split_info["num_official_train_scenes"]}')
    print(f'Train-proper scenes:     {split_info["num_train_proper_scenes"]}')
    print(f'Dev-val scenes:          {split_info["num_dev_val_scenes"]}')
    print(f'Dev-val fraction:        {split_info["dev_val_fraction"]}')
    print(f'Seed:                    {split_info["seed"]}')
    print(f'PKL path:                {pkl_path}')
    print(f'JSON path:               {json_path}')
    print('\nFirst 10 dev-val scene names:')
    for name in split_info['dev_val_scene_names'][:10]:
        print(f'  - {name}')
    if len(split_info['dev_val_scene_names']) > 10:
        print(f'  ... ({len(split_info["dev_val_scene_names"]) - 10} more)')

    if osp.isfile(json_path):
        print(f'\nHuman-readable split file: {json_path}')


if __name__ == '__main__':
    main()
