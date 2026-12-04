# <p align="center">CALM-Net</p>

<b>C</b>urvature-<b>A</b>ware <b>L</b>iDAR point cloud-based <b>M</b>ulti-branch <b>N</b>etwork <b>(CALM-Net)</b> is a LiDAR point cloud-based 3D object re-identification model, powered by the aggregation of multiple feature vectors extracted using various sub-network structures.

## 🚀 BUILD REPOSITORY
1. Clone the CALM-Net git repository (Main Workspace)
```
git clone https://github.com/ldw200012/CALM-Net.git
```
2. Clone LAMTK git repository (Lamtk Library)
```
cd CALM-Net/
git clone https://github.com/c7huang/lamtk
```

## ⚙️ ENVIRONMENT SETUP
1. Pull docker image (the image is with CUDA-11.3)
```
docker pull daldidan/mpfan:latest
```
2. Run docker container. You need to fix the parameters in run_docker.py
```
python3 tools/run_docker.py
```
3. (In docker container) Setup the dependencies
```
cd /mpfan
python setup.py develop --user

cd /mpfan/lamtk
pip install -e .
```

## 📥 GET PRETRAINED WEIGHTS
We provide you the pretrained weights for the following models: PointNet, PointNeXt, DGCNN, DeepGCN, Point Transformer, CALM-Net.

| Model          | Trained Epoch | # Params | Download  |
| -------------- | ------------- | -------- | --------- |
| PointNeXt      | 500           | -        | [LINK](#) |
| DGCNN          | 500           | -        | [LINK](#) |
| DeepGCN        | 500           | -        | [LINK](#) |
| Point Transformer | 500        | -        | [LINK](#) |
| CALM-Net          | 500           | -        | [LINK](https://drive.usercontent.google.com/download?id=1pGCarCGP6N-qt4nYr8WU7YqgYSuvEJUT) |

## 🎯 TRAIN
```
bash tools/bash/train.sh {GPU-ID} {model_name} {dataset_name}
```

## 🧪 TEST
```
bash tools/bash/test.sh {GPU-ID} {model_name} {checkpoint_name} {dataset_name}
```

## 📁 REPOSITORY LAYOUT
| Path | Contents |
| ---- | -------- |
| `configs_reid/` | Dataset, model, and train/test configs |
| `mmdet3d/` | Models (`models/backbone/dualreidnet.py`, `curv_embed.py`), Re-ID head (`models/reidentifier/ReIDNet.py`), data loading |
| `openpoints/`, `lamtk/` | Third-party point-cloud backbones and nuScenes toolkit |
| `tools/` | `train.py`, `bash/train.sh`, `bash/test.sh`, `run_docker.py`; deterministic evaluation (`eval_reid_predictions.py`), statistics, and latency/parameter benchmarks (`benchmark_*.py`, `count_inference_params.py`) |
| `scripts/` | Sensor analyses: synthetic ray-casting corners and range-stratified evaluation |
| `runs/` | Training outputs (git-ignored) |

## 🙏 ACKNOWLEDGEMENTS
Out repository is based on <a href="https://github.com/bentherien/point-cloud-reid.git">point-cloud-reid</a>, <a href="https://github.com/open-mmlab/mmdetection3d.git">mmdetection3d</a>, and <a href="https://github.com/guochengqian/openpoints.git">openpoints</a>.

<!-- ## CITE OUR WORK -->