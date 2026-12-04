import argparse
import copy
import os
import random
import time
import datetime

import os.path as osp
import numpy as np
import torch

# from mmcv import Config
from mmengine.config import Config

from torchpack import distributed as dist
from torchpack.environ import auto_set_run_dir, set_run_dir
from torchpack.utils.config import configs

from mmdet3d.apis import train_model
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import get_root_logger, convert_sync_batchnorm, recursive_eval

from tools.utils import setup_tensorboard_logger
from tools.tqdm_progress_hook import TQDMProgressBarHook

def _print_eval_dataset_info(dataset, cfg, dataloader_kwargs, label, export_pairs=False, output_dir='.'):
    """Print stats for a fixed-pair evaluation dataset."""
    print(f"\n📊 {label}:")
    print("-" * 50)
    print(f"  • Total samples: {len(dataset):,}")
    print(f"  • Dataset class: {dataset.__class__.__name__}")

    if hasattr(dataset, 'sparse_loader') and hasattr(dataset.sparse_loader, 'obj_infos'):
        total_frames = 0
        total_objects = len(dataset.sparse_loader.obj_infos)
        print(f"  • Total objects: {total_objects}")
        for obj_info in dataset.sparse_loader.obj_infos.values():
            total_frames += len(obj_info['num_pts'])
        print(f"  • Total frames across all objects: {total_frames:,}")

    val_kwargs = dataloader_kwargs.get('val', {})
    val_samples_per_gpu = cfg.data.get("val_samples_per_gpu", 1)
    print(f"  • Batch size: {val_samples_per_gpu}")
    print(f"  • Workers: {cfg.data.workers_per_gpu}")
    print(f"  • Prefetch factor: {val_kwargs.get('prefetch_factor', 'N/A')}")
    print(f"  • Shuffle: {val_kwargs.get('shuffle', 'N/A')}")
    print(f"  • Persistent workers: {val_kwargs.get('persistent_workers', 'N/A')}")

    if hasattr(dataset, 'val_positives') and hasattr(dataset, 'val_negatives'):
        print(f"  • Number of positive pairs: {len(dataset.val_positives)}")
        print(f"  • Number of negative pairs: {len(dataset.val_negatives)}")
        if export_pairs:
            export_val_pairs(dataset, output_dir=output_dir)


def print_dataset_info(datasets, cfg, dataloader_kwargs):
    """Print detailed information about training and validation datasets."""
    print("\n" + "="*80)
    print("DATASET INFORMATION")
    print("="*80)
    
    # Training dataset info
    print("\n📊 TRAINING DATASET:")
    print("-" * 50)
    for i, dataset in enumerate(datasets):
        print(f"Dataset {i+1}: {type(dataset).__name__}")
        print(f"  • Total samples: {len(dataset):,}")
        print(f"  • Dataset class: {dataset.__class__.__name__}")
        
        # Print detailed frame information
        if hasattr(dataset, 'sparse_loader') and hasattr(dataset.sparse_loader, 'obj_infos'):
            total_frames = 0
            total_objects = len(dataset.sparse_loader.obj_infos)
            print(f"  • Total objects: {total_objects}")
            # print(f"  • Frame counts per object:")
            for obj_id, obj_info in dataset.sparse_loader.obj_infos.items():
                frame_count = len(obj_info['num_pts'])
                total_frames += frame_count
                # print(f"    - {obj_id}: {frame_count} frames")
            print(f"  • Total frames across all objects: {total_frames:,}")
        
        # Print dataset attributes if available
        if hasattr(dataset, 'dataset'):
            print(f"  • Base dataset: {type(dataset.dataset).__name__}")
            if hasattr(dataset.dataset, 'ann_file'):
                print(f"  • Annotation file: {dataset.dataset.ann_file}")
        
        # Print data loading configuration
        train_kwargs = dataloader_kwargs.get('train', {})
        print(f"  • Batch size: {cfg.data.samples_per_gpu}")
        print(f"  • Workers: {cfg.data.workers_per_gpu}")
        print(f"  • Prefetch factor: {train_kwargs.get('prefetch_factor', 'N/A')}")
        print(f"  • Shuffle: {train_kwargs.get('shuffle', 'N/A')}")
        print(f"  • Drop last: {train_kwargs.get('drop_last', 'N/A')}")
        print(f"  • Persistent workers: {train_kwargs.get('persistent_workers', 'N/A')}")
        
        # Print training pair information
        if hasattr(dataset, 'idx') and hasattr(dataset, 'classes'):
            print(f"  • Training objects: {len(dataset.idx)}")
            print(f"  • Training pairs per epoch: {len(dataset.idx)} (1 pair per object per epoch)")
            
            # Calculate total possible positive pairs
            total_possible_pos_pairs = 0
            for obj_idx in dataset.idx:
                obj_tok = dataset.obj_tokens[obj_idx]
                num_frames = len(dataset.sparse_loader.obj_id_to_nums[obj_tok])
                if num_frames >= 2:
                    total_possible_pos_pairs += (num_frames * (num_frames - 1)) // 2
            
            print(f"  • Total possible positive pairs: {total_possible_pos_pairs:,}")
            print(f"  • Estimated total pairs per epoch: {len(dataset.idx) * 2} (including both positive and negative)")
            
            # Count objects per class
            unique_classes, class_counts = np.unique(dataset.classes, return_counts=True)
            print(f"  • Objects per class:")
            for cls_id, count in zip(unique_classes, class_counts):
                cls_name = dataset.idx_to_cls.get(cls_id, f"Class_{cls_id}")
                print(f"    - {cls_name}: {count} objects")
    
    # Split protocol
    print("\n📂 SPLIT PROTOCOL:")
    print("-" * 50)
    print("  • train      -> train_proper scenes (official train minus dev-val)")
    print("  • val        -> dev_val scenes (early stopping, fixed pairs)")
    if 'test' in cfg.data:
        print("  • test       -> official val scenes (held-out final evaluation)")
    dev_val_fraction = cfg.get('dev_val_fraction', 'N/A')
    dev_val_seed = cfg.get('dev_val_seed', 'N/A')
    max_combinations = cfg.get('max_combinations', 'N/A')
    print(f"  • dev_val_fraction: {dev_val_fraction}")
    print(f"  • dev_val_seed: {dev_val_seed}")
    print(f"  • max_combinations: {max_combinations}")

    eval_only = cfg.model.get('eval_only', False)
    if eval_only and 'test' in cfg.data:
        print("  • Runtime eval split: test (eval_only=True)")
    else:
        print("  • Runtime eval split: dev_val (training / early stopping)")

    # Dev-val and test dataset info
    if cfg.validate or eval_only:
        if 'val' in cfg.data:
            try:
                dev_val_dataset = build_dataset(cfg.data.val, dict(test_mode=True))
                _print_eval_dataset_info(
                    dev_val_dataset, cfg, dataloader_kwargs, 'DEV-VAL DATASET',
                    export_pairs=not eval_only, output_dir=cfg.run_dir)
            except Exception as e:
                print(f"\n📊 DEV-VAL DATASET:\n  • Error building dataset: {e}")

        if 'test' in cfg.data:
            try:
                test_dataset = build_dataset(cfg.data.test, dict(test_mode=True))
                _print_eval_dataset_info(
                    test_dataset, cfg, dataloader_kwargs, 'TEST DATASET',
                    export_pairs=eval_only, output_dir=cfg.run_dir)
            except Exception as e:
                print(f"\n📊 TEST DATASET:\n  • Error building dataset: {e}")
    
    # Model configuration
    print("\n🤖 MODEL CONFIGURATION:")
    print("-" * 50)
    print(f"  • Eval only: {cfg.model.get('eval_only', 'N/A')}")
    print(f"  • Triplet sample num: {cfg.model.get('triplet_sample_num', 'N/A')}")
    
    # Evaluation configuration
    print("\n📈 EVALUATION CONFIGURATION:")
    print("-" * 50)
    eval_cfg = cfg.get("evaluation", {})
    print(f"  • Interval: {eval_cfg.get('interval', 'N/A')}")
    print(f"  • Start epoch: {eval_cfg.get('start', 'N/A')}")
    print(f"  • Pipeline: {eval_cfg.get('pipeline', 'N/A')}")
    
    # Training configuration
    print("\n⚙️ TRAINING CONFIGURATION:")
    print("-" * 50)
    print(f"  • Total epochs: {cfg.runner.get('max_epochs', 'N/A')}")
    print(f"  • Learning rate: {cfg.optimizer.get('lr', 'N/A')}")
    print(f"  • Optimizer: {cfg.optimizer.get('type', 'N/A')}")
    print(f"  • Seed: {cfg.seed}")
    print(f"  • Deterministic: {cfg.deterministic}")
    
    print("\n" + "="*80)
    print()

def apply_dataset_overrides(cfg, load_dims=None, val_subsample_mode=None,
                            recompute_eigen_onthefly=False):
    """Override dataset load_dims and val_subsample_mode from CLI."""
    if load_dims is None and val_subsample_mode is None and not recompute_eigen_onthefly:
        return

    load_dims_list = [load_dims] if load_dims is not None else None
    load_feats = None
    if load_dims_list is not None:
        load_feats = ['xyz_eigen'] if load_dims_list[0] == 6 else ['xyz']
        if hasattr(cfg, 'load_dims'):
            cfg.load_dims = load_dims_list
        if hasattr(cfg, 'load_feats'):
            cfg.load_feats = load_feats

    for split in ('train', 'val', 'test'):
        if split not in cfg.data:
            continue
        split_cfg = cfg.data[split]
        if load_dims_list is not None:
            split_cfg.load_dims = load_dims_list
            if 'sparse_loader' in split_cfg:
                split_cfg.sparse_loader.load_dims = load_dims_list
                split_cfg.sparse_loader.load_feats = load_feats
        if val_subsample_mode is not None:
            split_cfg.val_subsample_mode = val_subsample_mode
        if recompute_eigen_onthefly:
            split_cfg.recompute_eigen_onthefly = True


def export_val_pairs(val_dataset, output_dir="."):
    now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"val_pairs_{now}.txt")
    with open(output_path, "w") as f:
        # Positive pairs
        if hasattr(val_dataset, 'val_positives'):
            for sample in val_dataset.val_positives:
                obj = sample['tok']
                frame1 = sample['o1']
                frame2 = sample['o2']
                cls = sample['cls']
                npts1 = val_dataset.sparse_loader.obj_infos[obj]['num_pts'][frame1]
                npts2 = val_dataset.sparse_loader.obj_infos[obj]['num_pts'][frame2]
                f.write(f"POS\t{obj}\t{frame1}\t{npts1}\t{frame2}\t{npts2}\tclass:{cls}\n")
        # Negative pairs
        if hasattr(val_dataset, 'val_negatives'):
            for sample in val_dataset.val_negatives:
                obj1 = sample['tok1']
                frame1 = sample['o1']
                obj2 = sample['tok2']
                frame2 = sample['o2']
                cls1 = sample['cls1']
                cls2 = sample['cls2']
                npts1 = val_dataset.sparse_loader.obj_infos[obj1]['num_pts'][frame1]
                npts2 = val_dataset.sparse_loader.obj_infos[obj2]['num_pts'][frame2]
                f.write(f"NEG\t{obj1}\t{frame1}\t{npts1}\t{obj2}\t{frame2}\t{npts2}\tclass1:{cls1}\tclass2:{cls2}\n")
    print(f"Validation pairs exported to {output_path}")

def main():

    # Suppress NCCL verbose output
    os.environ['NCCL_DEBUG'] = 'WARN'
    os.environ['NCCL_DEBUG_SUBSYS'] = 'WARN'
    
    # Suppress MMCV debug output
    os.environ['MMCV_LOG_LEVEL'] = 'WARNING'
    os.environ['MMCV_DISABLE_HOOK_DEBUG'] = '1'

    # Suppress PyTorch deprecation warnings
    import warnings
    warnings.filterwarnings("ignore", message=".*size_average.*")
    warnings.filterwarnings("ignore", message=".*reduce.*")

    dist.init()

    parser = argparse.ArgumentParser()
    parser.add_argument("config", metavar="FILE", help="config file")
    parser.add_argument("--run-dir", metavar="DIR", help="run directory")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help='the checkpoint file for evaluation',
    )
    parser.add_argument(
        "--tensorboard-prefix",
        type=str,
        default=None,
        help='prefix for tensorboard logging',
    )
    parser.add_argument(
        "--load-dims",
        type=int,
        choices=[3, 6],
        default=None,
        help="Point cloud dimensions to load (3=xyz, 6=xyz+eigenvalues)",
    )
    parser.add_argument(
        "--val-subsample-mode",
        type=str,
        choices=["random", "fps", "rand_crop"],
        default=None,
        help="Validation subsample mode",
    )
    parser.add_argument(
        "--recompute-eigen-onthefly",
        action="store_true",
        help="E2: load xyz only and recompute the covariance spectrum on the subsampled "
             "cloud on the fly (use with --load-dims 3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for Python/NumPy/PyTorch and DataLoader workers",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic cuDNN behavior (slower but reproducible)",
    )
    args, opts = parser.parse_known_args()

    if 'configs_reid' in args.config.split('/')[0]:
        print("Loading config from configs_reid: ", args.config)
        cfg = Config.fromfile(args.config)
        apply_dataset_overrides(cfg, args.load_dims, args.val_subsample_mode,
                                recompute_eigen_onthefly=args.recompute_eigen_onthefly)
        if args.seed is not None:
            cfg.seed = args.seed
        if args.deterministic:
            cfg.deterministic = True
        cfg = setup_tensorboard_logger(cfg, args, args.tensorboard_prefix, args.checkpoint)
        dataloader_kwargs=cfg.dataloader_kwargs
    else:
        configs.load(args.config, recursive=True)
        configs.update(opts)
        cfg = Config(recursive_eval(configs), filename=args.config)
        dataloader_kwargs=dict(shuffle=True, prefetch_factor=4)
    
    if args.checkpoint is not None:
        print("loading from checkpoint:", args.checkpoint)
        cfg.load_from = args.checkpoint

    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.cuda.set_device(dist.local_rank())

    print("\n\n")
    print("###############################################################################################")
    print("Setting local rank to {}".format(dist.local_rank()))
    print("###############################################################################################")
    print("\n\n")
    time.sleep(0.2)

    if args.run_dir is None:
        args.run_dir = auto_set_run_dir()
    else:
        set_run_dir(args.run_dir)
    cfg.run_dir = args.run_dir

    # dump config
    cfg.dump(os.path.join(cfg.run_dir, "configs.yaml"))

    # init the logger before other steps
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = os.path.join(cfg.run_dir, f"{timestamp}.log")
    logger = get_root_logger(log_file=log_file)

    # log some basic info
    # logger.info(f"Config:\n{cfg.pretty_text}")

    # set random seeds
    if cfg.seed is not None:
        # logger.info(
        #     f"Set random seed to {cfg.seed}, "
        #     f"deterministic mode: {cfg.deterministic}"
        # )
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if cfg.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    # print("CFG_DATA_TRAIN: ", cfg.data.train)
    datasets = [build_dataset(cfg.data.train)]

    # Print dataset information
    print_dataset_info(datasets, cfg, dataloader_kwargs)

    model = build_model(cfg.model)
    model.init_weights()
    if cfg.get("sync_bn", None):
        if not isinstance(cfg["sync_bn"], dict):
            cfg["sync_bn"] = dict(exclude=[])
        model = convert_sync_batchnorm(model, exclude=cfg["sync_bn"]["exclude"])

    # logger.info(f"Model:\n{model}")
    train_model(
        model,
        datasets,
        cfg,
        distributed=True,
        validate=cfg.validate,
        timestamp=timestamp,
        dataloader_kwargs=dataloader_kwargs,
    )


if __name__ == "__main__":
    main()
