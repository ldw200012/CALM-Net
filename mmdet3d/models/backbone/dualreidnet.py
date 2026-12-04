import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet3d.models.layers.pointnet2_utils import knn_point

from mmdet3d.models.backbone.pointnet import PointNet, PointNet_6C, ED_PointNet
from mmdet3d.models.backbone.pointnext import PointNeXt, ED_PointNeXt
from mmdet3d.models.backbone.dgcnn_orig import DGCNN, DGCNN_6C, ED_DGCNN
from mmdet3d.models.backbone.deepgcn import DeepGCN, DeepGCN_6C, ED_DeepGCN
from mmdet3d.models.backbone.pointtransformer_backbone import PointTransformerBackbone, PointTransformerBackbone_6C, ED_PointTransformerBackbone
from mmdet3d.models.backbone.spotr import SPoTr, SPoTr_6C, ED_SPoTr
from mmdet3d.models.backbone.curv_embed import CurvEmbed

######################################################
# DualReID(DGCNN) ==> DGCloneXt
######################################################

class DualReID(nn.Module):
    def __init__(self, SA_conv_out=128, conv_out=128, nsample=[16,16,16]):
        super(DualReID, self).__init__()
        # torch.cuda.synchronize()

        self.sub1_SA = PointTransformerBackbone(input_channels=0, use_xyz=True, conv_out=SA_conv_out, nsample=nsample)
        self.sub2_DG = DGCNN(dropout=0.5,emb_dims=1024, k=20, output_channels=40) # output = emb_dims = 1024

         # 1024 to 32 for DGCNN
        self.DG_conv1 = nn.Conv1d(1024, 256, 1)
        self.DG_conv2 = nn.Conv1d(256, 64, 1)
        self.DG_conv3 = nn.Conv1d(64, int(SA_conv_out/4), 1)

        self.DG_bn1 = nn.BatchNorm1d(256)
        self.DG_bn2 = nn.BatchNorm1d(64)
        self.DG_bn3 = nn.BatchNorm1d(int(SA_conv_out/4))

        self.conv1 = nn.Conv1d(SA_conv_out + int(SA_conv_out/4), 512, 1)
        self.conv2 = nn.Conv1d(512, 256, 1)
        self.conv3 = nn.Conv1d(256, conv_out, 1)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(conv_out)

    def _break_up_pc(self, pc):
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].transpose(1, 2).contiguous() if pc.size(-1) > 3 else None
        return xyz, features

    def forward(self, pointcloud, numpoints):
        xyz, features = self._break_up_pc(pointcloud)  # xyz: (B, N, C)

        # Clone 1 through Self-Attention
        out1, h1 = self.sub1_SA(xyz, numpoints)     # h1 shape = [B, conv_out, N]
        
        # Clone 2 through DGCNN
        out2, h2 = self.sub2_DG(xyz.permute(0,2,1), numpoints)
        h2_ =  F.relu(self.DG_bn1(self.DG_conv1(h2)))
        h2_ =  F.relu(self.DG_bn2(self.DG_conv2(h2_)))
        h2_ =  F.relu(self.DG_bn3(self.DG_conv3(h2_)))

        # out2 = out2.permute(0,2,1)
        z = torch.cat((h1, h2_), dim=1)

        z_ = F.relu(self.bn1(self.conv1(z)))
        z_ = F.relu(self.bn2(self.conv2(z_)))
        z_ = F.relu(self.bn3(self.conv3(z_)))
        
        return xyz, z_ # [B, N/2, 3], [B, conv_out=64, N/2]

class DualReID_6C(nn.Module):
    def __init__(self, SA_conv_out=128, conv_out=128, nsample=[16,16,16]):
        super(DualReID_6C, self).__init__()
        # torch.cuda.synchronize()

        self.sub1_SA = PointTransformerBackbone_6C(input_channels=0, use_xyz=True, conv_out=SA_conv_out, nsample=nsample)
        self.sub2_DG = DGCNN_6C(dropout=0.5,emb_dims=1024, k=20, output_channels=40) # output = emb_dims = 1024

        # 1024 to 32 for DGCNN
        # self.DG_conv1 = nn.Conv1d(1024, 256, 1)
        # self.DG_conv2 = nn.Conv1d(256, 64, 1)
        # self.DG_conv3 = nn.Conv1d(64, int(SA_conv_out/4), 1)

        # self.DG_bn1 = nn.BatchNorm1d(256)
        # self.DG_bn2 = nn.BatchNorm1d(64)
        # self.DG_bn3 = nn.BatchNorm1d(int(SA_conv_out/4))

        # self.conv1 = nn.Conv1d(SA_conv_out + int(SA_conv_out/4), 512, 1)
        # self.conv2 = nn.Conv1d(512, 256, 1)
        # self.conv3 = nn.Conv1d(256, conv_out, 1)

        self.DG_conv1 = nn.Conv1d(1024, 512, 1)
        self.DG_conv2 = nn.Conv1d(512, 256, 1)
        self.DG_conv3 = nn.Conv1d(256, 128, 1)
        
        self.DG_bn1 = nn.BatchNorm1d(512)
        self.DG_bn2 = nn.BatchNorm1d(256)
        self.DG_bn3 = nn.BatchNorm1d(128)

        self.conv = nn.Conv1d(256, conv_out, 1)
        self.bn = nn.BatchNorm1d(conv_out)

    def _break_up_pc(self, pc):
        xyz = pc[..., 0:3].contiguous()
        features = None
        return xyz, features

    def forward(self, pointcloud, numpoints):
        # Clone 1 through Self-Attention
        out1, h1 = self.sub1_SA(pointcloud, numpoints)     # h1 shape = [B, conv_out, N]
        
        # Clone 2 through DGCNN
        out2, h2 = self.sub2_DG(pointcloud.permute(0,2,1), numpoints)
        h2_ =  F.relu(self.DG_bn1(self.DG_conv1(h2)))
        h2_ =  F.relu(self.DG_bn2(self.DG_conv2(h2_)))
        h2_ =  F.relu(self.DG_bn3(self.DG_conv3(h2_)))

        # out2 = out2.permute(0,2,1)
        z = torch.cat((h1, h2_), dim=1)

        # z_ = F.relu(self.bn1(self.conv1(z)))
        # z_ = F.relu(self.bn2(self.conv2(z_)))
        # z_ = F.relu(self.bn3(self.conv3(z_)))
        z_ = F.relu(self.bn(self.conv(z)))
        
        xyz, features = self._break_up_pc(pointcloud)  # xyz: (B, N, C)

        return xyz, z_ # [B, N/2, 3], [B, conv_out=64, N/2]

######################################################
# DualReID(DGCNN)-Eigen
######################################################

class ED_DualReID(nn.Module):
    def __init__(
        self,
        SA_conv_out=128,
        conv_out=128,
        nsample=[16,16,16],
        ED_conv_out=4,
        curv_embed_mode="raw_eig",
        num_freqs=6,
        knn_size=10,
    ):
        super(ED_DualReID, self).__init__()
        # torch.cuda.synchronize()

        print(
            f"\033[91mED_DualReID Created (curv_embed_mode={curv_embed_mode})\033[0m"
        )

        self.sub1_SA = PointTransformerBackbone(input_channels=0, use_xyz=True, conv_out=SA_conv_out, nsample=nsample)
        self.sub2_DG = DGCNN(dropout=0.5,emb_dims=1024, k=20, output_channels=40) # output = emb_dims = 1024

        # 1024 to 32 for DGCNN
        self.DG_conv1 = nn.Conv1d(1024, 256, 1)
        self.DG_conv2 = nn.Conv1d(256, 64, 1)
        self.DG_conv3 = nn.Conv1d(64, int(SA_conv_out/4), 1)

        self.DG_bn1 = nn.BatchNorm1d(256)
        self.DG_bn2 = nn.BatchNorm1d(64)
        self.DG_bn3 = nn.BatchNorm1d(int(SA_conv_out/4))

        self.conv1 = nn.Conv1d(SA_conv_out + int(SA_conv_out/4), 512, 1)
        self.conv2 = nn.Conv1d(512, 256, 1)
        self.conv3 = nn.Conv1d(256, conv_out, 1)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(conv_out)

        # self.DG_conv1 = nn.Conv1d(1024, 512, 1)
        # self.DG_conv2 = nn.Conv1d(512, 256, 1)
        # self.DG_conv3 = nn.Conv1d(256, 128, 1)
        
        # self.DG_bn1 = nn.BatchNorm1d(512)
        # self.DG_bn2 = nn.BatchNorm1d(256)
        # self.DG_bn3 = nn.BatchNorm1d(128)

        # self.conv = nn.Conv1d(256, conv_out, 1)
        # self.bn = nn.BatchNorm1d(conv_out)

        # Eigen / geometry embedding #######################################################################################
        self.ED_conv_out = ED_conv_out
        self.curv_embed_mode = curv_embed_mode
        self.sub3_ED = CurvEmbed(
            mode=curv_embed_mode,
            hidden_dim=ED_conv_out,
            num_freqs=num_freqs,
            knn_size=knn_size,
        )
        
        # Final ###############################################################################################################
        self.conv_final = nn.Conv1d(128 + ED_conv_out, 128, 1)
        self.bn_final = nn.BatchNorm1d(128)

    def _break_up_pc(self, pc):
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].contiguous()
        return xyz, features

    def forward(self, pointcloud, numpoints):
        xyz, eigenvalues = self._break_up_pc(pointcloud)  # xyz: (B, N, C)

        # Clone 1 through Self-Attention
        out1, h1 = self.sub1_SA(xyz, numpoints)     # h1 shape = [B, conv_out, N]
        
        # Clone 2 through DGCNN
        out2, h2 = self.sub2_DG(xyz.permute(0,2,1), numpoints)
        h2_ =  F.relu(self.DG_bn1(self.DG_conv1(h2)))
        h2_ =  F.relu(self.DG_bn2(self.DG_conv2(h2_)))
        h2_ =  F.relu(self.DG_bn3(self.DG_conv3(h2_)))

        # out2 = out2.permute(0,2,1)
        f = torch.cat((h1, h2_), dim=1)

        f_ = F.relu(self.bn1(self.conv1(f)))
        f_ = F.relu(self.bn2(self.conv2(f_)))
        f_ = F.relu(self.bn3(self.conv3(f_)))
        # f_ = F.relu(self.bn(self.conv(f)))

        eigen_feature = self.sub3_ED(xyz, eigenvalues)

        # print("eigen_feature: {}".format(eigen_feature.shape))

        # Final ###############################################################################################################
        z = torch.cat((f_, eigen_feature.permute(0,2,1)), dim=1)
        z_ = F.relu(self.bn_final(self.conv_final(z)))
        
        # return xyz, z_, h1, h2_, eigen_feature.permute(0,2,1) # [B, N/2, 3], [B, 128, N/2]
        
        return xyz, z_ # [B, N/2, 3], [B, conv_out=64, N/2]

class ED_DualReID_Strong(nn.Module):
    """Strengthened variant of ED_DualReID.

    Three changes over ED_DualReID (the ``raw_eig`` curvature mode is kept):
      1. The DGCNN branch is kept at ``SA_conv_out`` channels
         (1024 -> 512 -> 256 -> 128) instead of being crushed to
         ``SA_conv_out/4`` (=32), so it is balanced with the PointTransformer
         branch at fusion time.
      2. The curvature branch is given real capacity (``ED_conv_out`` defaults
         to 32 rather than 4), so it is no longer a vestigial ~3% of the fused
         vector.
      3. Fusion uses an SE channel-gate plus a residual onto the main branch
         instead of a plain concat -> conv.

    Ablation switches (revision): every switch keeps the remaining modules and
    their parameter names identical to the full model, so the same fusion head
    is compared across rows.
      use_pt / use_dg : drop one of the two learned backbones (the fusion
                        convs then take a single SA_conv_out-channel input).
      use_curv        : drop the curvature branch, SE gate and residual mixer
                        (output is the PT--DGCNN fusion f_).
      direct_6c       : "Direct" integration -- eigenvalues are appended to
                        XYZ as six-channel input to BOTH learned backbones;
                        normally combined with use_curv=False.
      curv_shuffle    : capacity control -- the per-point eigenvalues are
                        permuted across the points of each observation before
                        CurvEmbed (same marginal distribution, no
                        point-geometry correspondence).
    """

    def __init__(
        self,
        SA_conv_out=128,
        conv_out=128,
        nsample=[16, 16, 16],
        ED_conv_out=32,
        curv_embed_mode="raw_eig",
        num_freqs=6,
        knn_size=10,
        use_pt=True,
        use_dg=True,
        use_curv=True,
        direct_6c=False,
        curv_shuffle=False,
    ):
        super(ED_DualReID_Strong, self).__init__()

        assert use_pt or use_dg, "at least one learned backbone is required"
        self.use_pt, self.use_dg, self.use_curv = use_pt, use_dg, use_curv
        self.direct_6c, self.curv_shuffle = direct_6c, curv_shuffle

        print(
            f"\033[91mED_DualReID_Strong Created (curv_embed_mode={curv_embed_mode}, "
            f"pt={use_pt}, dg={use_dg}, curv={use_curv}, direct_6c={direct_6c}, "
            f"curv_shuffle={curv_shuffle})\033[0m"
        )

        if use_pt:
            # input_channels=6 -> the SA edge feature becomes [dxyz, eig_i, deig_ij] (3+3+3)
            self.sub1_SA = PointTransformerBackbone(
                input_channels=6 if direct_6c else 0, use_xyz=True, conv_out=SA_conv_out, nsample=nsample)
        if use_dg:
            dg_cls = DGCNN_6C if direct_6c else DGCNN
            self.sub2_DG = dg_cls(dropout=0.5, emb_dims=1024, k=20, output_channels=40)  # output = emb_dims = 1024

            # (1) DGCNN compression kept at SA_conv_out channels: 1024 -> 512 -> 256 -> 128
            self.DG_conv1 = nn.Conv1d(1024, 512, 1)
            self.DG_conv2 = nn.Conv1d(512, 256, 1)
            self.DG_conv3 = nn.Conv1d(256, SA_conv_out, 1)

            self.DG_bn1 = nn.BatchNorm1d(512)
            self.DG_bn2 = nn.BatchNorm1d(256)
            self.DG_bn3 = nn.BatchNorm1d(SA_conv_out)

        # Main fusion: concat(PT=SA_conv_out, DG=SA_conv_out) -> conv_out
        n_branches = int(use_pt) + int(use_dg)
        self.conv1 = nn.Conv1d(SA_conv_out * n_branches, 256, 1)
        self.conv2 = nn.Conv1d(256, conv_out, 1)

        self.bn1 = nn.BatchNorm1d(256)
        self.bn2 = nn.BatchNorm1d(conv_out)

        self.ED_conv_out = ED_conv_out
        self.curv_embed_mode = curv_embed_mode
        if use_curv:
            # (2) Eigen / curvature embedding with real capacity ##########################################################
            self.sub3_ED = CurvEmbed(
                mode=curv_embed_mode,
                hidden_dim=ED_conv_out,
                num_freqs=num_freqs,
                knn_size=knn_size,
            )

            # (3) SE channel-gate + residual fusion ######################################################################
            fused_dim = conv_out + ED_conv_out
            reduction = max(fused_dim // 4, 1)
            self.gate = nn.Sequential(
                nn.Linear(fused_dim, reduction),
                nn.ReLU(inplace=True),
                nn.Linear(reduction, fused_dim),
                nn.Sigmoid(),
            )
            self.conv_final = nn.Conv1d(fused_dim, conv_out, 1)
            self.bn_final = nn.BatchNorm1d(conv_out)

    def _break_up_pc(self, pc):
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].contiguous()
        return xyz, features

    @staticmethod
    def _shuffle_points(features):
        """Permute the point axis of (B, N, C) independently per observation."""
        B, N, _ = features.shape
        perm = torch.argsort(torch.rand(B, N, device=features.device), dim=1)
        return torch.gather(features, 1, perm.unsqueeze(-1).expand_as(features))

    def forward_fusion(self, pointcloud, numpoints):
        """PT--DGCNN fusion feature f_ (B, conv_out, N); no curvature branch."""
        xyz, eigenvalues = self._break_up_pc(pointcloud)  # xyz: (B, N, C)
        branches = []

        if self.use_pt:
            pt_in = pointcloud if self.direct_6c else xyz
            _, h1 = self.sub1_SA(pt_in, numpoints)        # h1 shape = [B, SA_conv_out, N]
            branches.append(h1)

        if self.use_dg:
            dg_in = pointcloud if self.direct_6c else xyz
            _, h2 = self.sub2_DG(dg_in.permute(0, 2, 1), numpoints)
            h2_ = F.relu(self.DG_bn1(self.DG_conv1(h2)))
            h2_ = F.relu(self.DG_bn2(self.DG_conv2(h2_)))
            h2_ = F.relu(self.DG_bn3(self.DG_conv3(h2_)))  # [B, SA_conv_out, N]
            branches.append(h2_)

        f = torch.cat(branches, dim=1)                     # [B, n_branches*SA_conv_out, N]
        f_ = F.relu(self.bn1(self.conv1(f)))
        f_ = F.relu(self.bn2(self.conv2(f_)))              # [B, conv_out, N]
        return xyz, eigenvalues, f_

    def forward(self, pointcloud, numpoints):
        xyz, eigenvalues, f_ = self.forward_fusion(pointcloud, numpoints)
        if not self.use_curv:
            return xyz, f_

        # Curvature branch
        if self.curv_shuffle:
            eigenvalues = self._shuffle_points(eigenvalues)
        eigen_feature = self.sub3_ED(xyz, eigenvalues).permute(0, 2, 1)  # [B, ED_conv_out, N]

        # SE-gated + residual fusion ######################################################################################
        z = torch.cat((f_, eigen_feature), dim=1)          # [B, conv_out+ED_conv_out, N]
        w = self.gate(z.mean(dim=-1)).unsqueeze(-1)        # channel attention: [B, conv_out+ED_conv_out, 1]
        z = z * w
        z_ = F.relu(self.bn_final(self.conv_final(z))) + f_  # residual onto main branch

        return xyz, z_  # [B, N, 3], [B, conv_out, N]


class ED_DualReID_backup(nn.Module):
    def __init__(
        self,
        SA_conv_out=128,
        conv_out=128,
        nsample=[16,16,16],
        ED_conv_out=4,
        curv_embed_mode="raw_eig",
        num_freqs=6,
        knn_size=10,
    ):
        super(ED_DualReID, self).__init__()

        print(f"\033[91mED_DualReID Created (curv_embed_mode={curv_embed_mode})\033[0m")

        self.sub1_SA = PointTransformerBackbone(input_channels=0, use_xyz=True, conv_out=SA_conv_out, nsample=nsample)
        self.sub2_DG = DGCNN(dropout=0.5,emb_dims=1024, k=20, output_channels=40) # output = emb_dims = 1024

        # 1024 to 32 for DGCNN
        self.DG_conv1 = nn.Conv1d(1024, 256, 1)
        self.DG_conv2 = nn.Conv1d(256, 64, 1)
        self.DG_conv3 = nn.Conv1d(64, int(SA_conv_out/4), 1)

        self.DG_bn1 = nn.BatchNorm1d(256)
        self.DG_bn2 = nn.BatchNorm1d(64)
        self.DG_bn3 = nn.BatchNorm1d(int(SA_conv_out/4))

        self.conv1 = nn.Conv1d(SA_conv_out + int(SA_conv_out/4), 512, 1)
        self.conv2 = nn.Conv1d(512, 256, 1)
        self.conv3 = nn.Conv1d(256, conv_out, 1)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(conv_out)

        # Eigen / geometry embedding #########################
        self.ED_conv_out = ED_conv_out
        self.curv_embed_mode = curv_embed_mode
        self.sub3_ED = CurvEmbed(
            mode=curv_embed_mode,
            hidden_dim=ED_conv_out,
            num_freqs=num_freqs,
            knn_size=knn_size,
        )
        
        # Final ##############################################
        self.conv_final = nn.Conv1d(128 + ED_conv_out, 128, 1)
        self.bn_final = nn.BatchNorm1d(128)

    def _break_up_pc(self, pc):
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].contiguous()
        return xyz, features

    def forward(self, pointcloud, numpoints):
        xyz, eigenvalues = self._break_up_pc(pointcloud)  # xyz: (B, N, C)

        # Clone 1 through Self-Attention
        out1, h1 = self.sub1_SA(xyz, numpoints)     # h1 shape = [B, conv_out, N]
        
        # Clone 2 through DGCNN
        out2, h2 = self.sub2_DG(xyz.permute(0,2,1), numpoints)
        h2_ =  F.relu(self.DG_bn1(self.DG_conv1(h2)))
        h2_ =  F.relu(self.DG_bn2(self.DG_conv2(h2_)))
        h2_ =  F.relu(self.DG_bn3(self.DG_conv3(h2_)))

        # out2 = out2.permute(0,2,1)
        f = torch.cat((h1, h2_), dim=1)

        f_ = F.relu(self.bn1(self.conv1(f)))
        f_ = F.relu(self.bn2(self.conv2(f_)))
        f_ = F.relu(self.bn3(self.conv3(f_)))

        eigen_feature = self.sub3_ED(xyz, eigenvalues)

        # Final ################################################
        z = torch.cat((f_, eigen_feature.permute(0,2,1)), dim=1)
        z_ = F.relu(self.bn_final(self.conv_final(z)))
        
        return xyz, z_ # [B, N/2, 3], [B, conv_out=64, N/2]