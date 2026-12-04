_base_ = ['./reid_pts_mpfan.py']

model = dict(
    backbone=dict(
        type='ED_DualReID',
        ED_conv_out=4,
        curv_embed_mode='surf_normal',
        knn_size=10,
    ),
)
