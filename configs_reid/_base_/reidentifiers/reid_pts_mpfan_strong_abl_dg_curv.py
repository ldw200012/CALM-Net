# Revision ablation variant 'abl_dg_curv' of CALM-Net (ED_DualReID_Strong fusion head kept fixed).
_base_ = ['./reid_pts_mpfan.py']

model = dict(
    backbone=dict(type='ED_DualReID_Strong', use_pt=False),
)
