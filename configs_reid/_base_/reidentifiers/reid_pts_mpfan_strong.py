_base_ = ['./reid_pts_mpfan.py']

model = dict(
    backbone=dict(
        type='ED_DualReID_Strong',
        SA_conv_out=128,
        conv_out=128,
        nsample=[16, 16, 16],
        ED_conv_out=32,
        curv_embed_mode='raw_eig',
    ),
)
