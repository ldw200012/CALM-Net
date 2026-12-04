#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Author: Yue Wang
@Contact: yuewangx@mit.edu
@File: model.py
@Time: 2018/10/13 6:35 PM
code below this line is taken/modified from https://github.com/WangYueFt/dgcnn/blob/master/pytorch/model.py
"""


import os
import sys
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet3d.models.layers.pointnet2_utils import knn_point


def knn(x, k):
    inner = -2*torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
 
    idx = pairwise_distance.topk(k=k, dim=-1)[1]   # (batch_size, num_points, k)
    return idx


def get_graph_feature(x, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    # print("Graph X Shape: ", x.shape) # delete-print
    if idx is None:
        idx = knn(x, k=k)   # (batch_size, num_points, k)
    device = torch.device('cuda')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points

    idx = idx + idx_base

    idx = idx.view(-1)
 
    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()   # (batch_size, num_points, num_dims)  -> (batch_size*num_points, num_dims) #   batch_size * num_points * k + range(0, batch_size*num_points)
    feature = x.view(batch_size*num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims) 
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    
    feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 1, 2).contiguous()
  
    return feature


def get_graph_feature_6c(xyz, features, k=20, idx=None):
    """
    Custom graph feature function for 6-channel data.
    Uses xyz coordinates for KNN but processes full 6-channel features.
    
    Args:
        xyz: (B, 3, N) - xyz coordinates for KNN computation
        features: (B, 6, N) - full 6-channel features
        k: number of neighbors
        idx: pre-computed neighbor indices
    """
    batch_size = xyz.size(0)
    num_points = xyz.size(2)
    
    if idx is None:
        idx = knn(xyz, k=k)   # (batch_size, num_points, k)
    
    device = torch.device('cuda')
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points
    idx = idx + idx_base
    idx = idx.view(-1)
 
    # Process full 6-channel features
    features_trans = features.transpose(2, 1).contiguous()  # (B, N, 6)
    grouped_features = features_trans.view(batch_size*num_points, -1)[idx, :]
    grouped_features = grouped_features.view(batch_size, num_points, k, -1)  # (B, N, k, 6)
    
    # Repeat center features
    center_features = features_trans.view(batch_size, num_points, 1, -1).repeat(1, 1, k, 1)  # (B, N, k, 6)
    
    # Concatenate relative and absolute features
    graph_features = torch.cat((grouped_features - center_features, center_features), dim=3)  # (B, N, k, 12)
    graph_features = graph_features.permute(0, 3, 1, 2).contiguous()  # (B, 12, N, k)
  
    return graph_features


class PointNet(nn.Module):
    def __init__(self, args, output_channels=40):
        super(PointNet, self).__init__()
        self.args = args
        self.conv1 = nn.Conv1d(3, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.conv4 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
        self.conv5 = nn.Conv1d(128, args.emb_dims, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(args.emb_dims)
        self.linear1 = nn.Linear(args.emb_dims, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout()
        self.linear2 = nn.Linear(512, output_channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.adaptive_max_pool1d(x, 1).squeeze()
        x = F.relu(self.bn6(self.linear1(x)))
        x = self.dp1(x)
        x = self.linear2(x)
        return x


class DGCNN(nn.Module):
    def __init__(self,dropout=0.5,emb_dims=1024, k=20, output_channels=40):
        super(DGCNN, self).__init__()
        print("\033[91mDGCNN Created\033[0m")

        self.k = k
        
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(emb_dims)

        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64*2, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64*2, 128, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(128*2, 256, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, emb_dims, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))

        # self.linear1 = nn.Linear(emb_dims*2, 512, bias=False)
        # self.bn6 = nn.BatchNorm1d(512)
        # self.dp1 = nn.Dropout(p=dropout)
        # self.linear2 = nn.Linear(512, 256)
        # self.bn7 = nn.BatchNorm1d(256)
        # self.dp2 = nn.Dropout(p=dropout)
        # self.linear3 = nn.Linear(256, output_channels)

    def forward(self, xyz, backbone_list):

        batch_size = xyz.size(0)
        x = get_graph_feature(xyz, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)

        feats = self.conv5(x)

        return xyz, feats
        
        # x1 = F.adaptive_max_pool1d(feats, 1).view(batch_size, -1)
        # x2 = F.adaptive_avg_pool1d(feats, 1).view(batch_size, -1)
        # x = torch.cat((x1, x2), 1)

        # x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)
        # x = self.dp1(x)
        # x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)
        # x = self.dp2(x)
        # x = self.linear3(x)
        # return x, feats

class DGCNN_6C(nn.Module):
    def __init__(self, dropout=0.5, emb_dims=1024, k=20, output_channels=40):
        super(DGCNN_6C, self).__init__()
        print("\033[91mDGCNN_6C Created\033[0m")

        self.k = k
        
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(emb_dims)

        # For 6-channel input, we need to adjust the first conv layer
        input_channels = 12  # 6 channels * 2 (feature-x, x) = 12
        self.conv1 = nn.Sequential(nn.Conv2d(input_channels, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64*2, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64*2, 128, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(128*2, 256, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, emb_dims, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))

    def forward(self, xyz, backbone_list):
        # Use pre-computed 6-channel data (x, y, z, eig1, eig2, eig3)
        # Input xyz has shape [B, 6, N] with eigenvalues included
        
        # Extract xyz coordinates for KNN computation
        xyz_coords = xyz[:, :3, :]  # [B, 3, N]
        
        batch_size = xyz.size(0)
        
        # Use custom graph feature function for 6-channel data
        x = get_graph_feature_6c(xyz_coords, xyz, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)
        feats = self.conv5(x)

        # Return only 3D coordinates for attention layers
        return xyz_coords, feats
    
from mmdet3d.models.backbone.curv_embed import CurvEmbed


class ED_DGCNN(nn.Module):
    def __init__(
        self,
        dropout=0.5,
        emb_dims=1024,
        k=20,
        output_channels=40,
        ED_conv_out=8,
        curv_embed_mode="raw_eig",
        num_freqs=6,
        knn_size=10,
    ):
        super(ED_DGCNN, self).__init__()
        print(
            f"\033[91mED_DGCNN Created (curv_embed_mode={curv_embed_mode})\033[0m"
        )

        self.k = k
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(emb_dims)

        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64*2, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64*2, 128, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(128*2, 256, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, emb_dims, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))

        self.ED_conv_out = ED_conv_out
        self.curv_embed_mode = curv_embed_mode
        self.sub3_ED = CurvEmbed(
            mode=curv_embed_mode,
            hidden_dim=ED_conv_out,
            num_freqs=num_freqs,
            knn_size=knn_size,
        )
        
        self.conv_final = nn.Conv1d(emb_dims + ED_conv_out, emb_dims, 1)
        self.bn_final = nn.BatchNorm1d(emb_dims)

    def _break_up_pc(self, pc):
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].contiguous()
        return xyz, features

    def forward(self, xyz, backbone_list):
        # print("XYZ SHAPE: ", xyz.shape) # [B, C, N]

        xyz, eigenvalues = self._break_up_pc(xyz.permute(0,2,1))
        xyz_permuted = xyz.permute(0,2,1)

        batch_size = xyz_permuted.size(0)
        x = get_graph_feature(xyz_permuted, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)

        feats = self.conv5(x)

        eigen_feature = self.sub3_ED(xyz, eigenvalues)

        # Final ###############################################################################################################
        z = torch.cat((feats, eigen_feature.permute(0,2,1)), dim=1)
        z = F.relu(self.bn_final(self.conv_final(z)))

        return xyz_permuted, z