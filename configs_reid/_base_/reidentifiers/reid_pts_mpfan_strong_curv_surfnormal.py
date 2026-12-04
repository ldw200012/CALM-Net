# Revision ablation variant 'curv_surfnormal' of CALM-Net (ED_DualReID_Strong fusion head kept fixed).
_base_ = ['./reid_pts_mpfan.py']

model = dict(
    backbone=dict(type='ED_DualReID_Strong', curv_embed_mode='surf_normal', knn_size=10),
)
