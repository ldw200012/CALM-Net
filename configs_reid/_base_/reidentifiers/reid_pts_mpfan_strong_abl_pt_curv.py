# Revision ablation variant 'abl_pt_curv' of CALM-Net (ED_DualReID_Strong fusion head kept fixed).
_base_ = ['./reid_pts_mpfan.py']

model = dict(
    backbone=dict(type='ED_DualReID_Strong', use_dg=False),
)
