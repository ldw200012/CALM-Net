tracking_classes = {
    'vehicle.bicycle':'bicycle',
    'vehicle.bus.bendy':'bus',
    'vehicle.bus.rigid':'bus',
    'vehicle.car':'car',
    'vehicle.motorcycle':'motorcycle',
    'human.pedestrian.adult':'pedestrian',
    'human.pedestrian.child':'pedestrian',
    'human.pedestrian.construction_worker':'pedestrian',
    'human.pedestrian.police_officer':'pedestrian',
    'vehicle.trailer':'trailer',
    'vehicle.truck':'truck',
    'bicycle':'bicycle',
    'truck':'truck',
    'car':'car',
    'trailer':'trailer',
    'bus':'bus',
    'motorcycle':'motorcycle',
    'pedestrian':'pedestrian'
}
                    
tracking_classes_fp = {
    'bicycle':'bicycle',
    'truck':'truck',
    'car':'car',
    'trailer':'trailer',
    'bus':'bus',
    'motorcycle':'motorcycle',
    'pedestrian':'pedestrian'
}

cls_to_idx = {
    'none_key':-1,
    'car':0, 'truck':1, 
    'construction_vehicle':2, 'bus':3, 
    'trailer':4, 'barrier':5, 
    'motorcycle':6, 'bicycle':7, 
    'pedestrian':8, 'traffic_cone':9
}

cls_to_idx_fp = {
    'none_key':-1,
    'car':0, 
    'truck':1, 
    'construction_vehicle':2, 
    'bus':3, 
    'trailer':4, 
    'barrier':5, 
    'motorcycle':6, 
    'bicycle':7, 
    'pedestrian':8, 
    'traffic_cone':9,
    'FP_car':10, 
    'FP_truck':11, 
    'FP_construction_vehicle':12, 
    'FP_bus':13, 
    'FP_trailer':14, 
    'FP_barrier':15, 
    'FP_motorcycle':16, 
    'FP_bicycle':17, 
    'FP_pedestrian':18, 
    'FP_traffic_cone':19
}

CLASSES = ['car','truck', 'construction_vehicle', 'bus', 'trailer','barrier', 'motorcycle','bicycle','pedestrian', 'traffic_cone',]

version = 'trainval'
train_metadata_version = 'trainval-det-both'
test_metadata_version = 'trainval-det-both'
resume_from = None

#################### CUSTOMIZE HERE ####################
# Defaults; override via tools/bash/train.sh or test.sh (--load-dims, --val-subsample-mode)
load_dims = [6]       # [3] / [6]
val_subsample_mode = "fps"  # "random" / "fps" / "rand_crop"
eigen_knn_size = 10
load_feats = ['xyz_eigen'] if load_dims[0] == 6 else ['xyz']

# Scene-level split protocol:
#   train_proper -> official train scenes minus dev-val (training)
#   dev_val      -> fixed subset of official train scenes (early stopping)
#   test         -> official val scenes (held-out final evaluation)
dev_val_fraction = 0.15
dev_val_seed = 0
validation_seed = 0
max_combinations = 15
splits_filepath = 'Datasets/NuScenes-ReID/data/lstk/splits'
#################### CUSTOMIZE HERE ####################

_metadata_path = 'Datasets/NuScenes-ReID/data/lstk/sparse-{}/metadata/metadata.pkl'.format(train_metadata_version)
_data_root = 'Datasets/NuScenes-ReID/data/lstk/sparse-{}'.format(train_metadata_version)
_nuscenes_version = 'v1.0-{}'.format(version)

_sparse_loader_common = dict(
    type='ObjectLoaderSparseNuscenes',
    version=_nuscenes_version,
    tracking_classes=tracking_classes,
    metadata_path=_metadata_path,
    data_root=_data_root,
    min_points=128,
    load_scene=True,
    load_objects=True,
    load_feats=load_feats,
    load_dims=load_dims,
    dev_val_fraction=dev_val_fraction,
    dev_val_seed=dev_val_seed,
    splits_filepath=splits_filepath,
)

_eval_dataset_common = dict(
    type='ReIDDatasetNuscenesFPValEven',
    cls_to_idx=cls_to_idx,
    cls_to_idx_fp=cls_to_idx_fp,
    tracking_classes=tracking_classes,
    tracking_classes_fp=tracking_classes_fp,
    subsample_sparse=128,
    subsample_mode="random",
    val_subsample_mode=val_subsample_mode,
    CLASSES=CLASSES,
    return_mode='dict',
    verbose=False,
    validation_seed=validation_seed,
    max_combinations=max_combinations,
    load_dims=load_dims,
    eigen_knn_size=eigen_knn_size,
)

data = dict(
    samples_per_gpu=192,
    val_samples_per_gpu=256,
    workers_per_gpu=4,
    train=dict(
        type='ReIDDatasetNuscenesFP',
        cls_to_idx=cls_to_idx,
        cls_to_idx_fp=cls_to_idx_fp,
        tracking_classes=tracking_classes,
        tracking_classes_fp=tracking_classes_fp,
        subsample_sparse=128,
        subsample_mode="random",
        val_subsample_mode=val_subsample_mode,
        CLASSES=CLASSES,
        return_mode='dict',
        verbose=False,
        validation_seed=validation_seed,
        load_dims=load_dims,
        eigen_knn_size=eigen_knn_size,
        sparse_loader=dict(
            **_sparse_loader_common,
            split='train_proper',
        ),
    ),
    val=dict(
        **_eval_dataset_common,
        sparse_loader=dict(
            **_sparse_loader_common,
            split='dev_val',
        ),
    ),
    test=dict(
        **_eval_dataset_common,
        sparse_loader=dict(
            **_sparse_loader_common,
            split='test',
        ),
    ),
)
