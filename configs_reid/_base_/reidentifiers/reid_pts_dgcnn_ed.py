num_classes  = 10 * 2
ng = 16

output_feat_size = 64
# output_feat_size = 128

hidden_size = output_feat_size * 2
hidden_size_match = output_feat_size * 2

downsample_dim = 64
downsample_input = 1024

model = dict(
    losses_to_use=dict(kl=False,match=True,cls=False,shape=False,fp=False,triplet=False),
    alpha=dict(kl=0,match=1,cls=1,shape=1,fp=1,vis=0,triplet=1,),

    triplet_margin=10,
    triplet_p=2,
    triplet_sample_num=128,
    use_o=False,

    type='ReIDNet',
    numpoints=[128,64,32],
    output_feat_size=output_feat_size,
    num_classes=num_classes,
    use_dgcnn=True,

    backbone=dict(type='ED_DGCNN', emb_dims=downsample_input, ED_conv_out=8),

    cls_head=[dict(type='LinearRes', n_in=hidden_size, n_out=hidden_size, norm='GN',ng=ng),
              dict(type='Linear', in_features=hidden_size, out_features=num_classes)],
    fp_head=[dict(type='LinearRes', n_in=hidden_size, n_out=hidden_size, norm='GN',ng=ng),
              dict(type='Linear', in_features=hidden_size, out_features=1)],
    match_head=[dict(type='LinearRes', n_in=hidden_size_match, n_out=hidden_size_match, norm='GN',ng=ng),
                dict(type='Linear', in_features=hidden_size_match, out_features=1)],
    shape_head=[
        dict(type='Conv1d', in_channels=hidden_size, out_channels=1024, kernel_size=output_feat_size//2),
        dict(type='BatchNorm1d', num_features=1024),
        dict(type='ReLU'),
        dict(type='Conv1d', in_channels=1024, out_channels=2048, kernel_size=output_feat_size//4),
        dict(type='BatchNorm1d', num_features=2048),
        dict(type='ReLU'),
        dict(type='Conv1d', in_channels=2048, out_channels=2048, kernel_size=output_feat_size//4),
    ],
    downsample=[dict(type='LinearRes', n_in=downsample_input, n_out=512, norm='GN',ng=64),
                dict(type='LinearRes', n_in=512, n_out=128, norm='GN',ng=16),
                dict(type='Linear', in_features=128, out_features=downsample_dim)],
    cross_stage1=dict(type='cross_attention',d_model=output_feat_size,nhead=2,attention='linear'),
    cross_stage2=dict(type='cross_attention',d_model=output_feat_size,nhead=2,attention='linear'),
    local_stage1=dict(),
    local_stage2=dict(),
)


                 