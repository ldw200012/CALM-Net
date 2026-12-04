# Revision ablation variant 'abl_direct6c' of CALM-Net (ED_DualReID_Strong fusion head kept fixed).
_base_ = ['./reid_pts_mpfan.py']

model = dict(
    backbone=dict(type='ED_DualReID_Strong', use_curv=False, direct_6c=True),
)
