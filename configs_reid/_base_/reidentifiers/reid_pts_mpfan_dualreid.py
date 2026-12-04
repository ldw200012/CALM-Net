_base_ = ['./reid_pts_mpfan.py']

model = dict(
    backbone=dict(type='DualReID'),
)
