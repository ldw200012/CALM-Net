import math

import torch
import torch.nn as nn

EPS = 1e-8


def compute_geometric_descriptors(eigvals):
    """Compute normalized geometric shape descriptors from eigenvalues."""
    l1 = eigvals[..., 0]
    l2 = eigvals[..., 1]
    l3 = eigvals[..., 2]

    denom = l1 + EPS
    total = l1 + l2 + l3 + EPS
    l_norm = eigvals / total.unsqueeze(-1)

    linearity = (l1 - l2) / denom
    planarity = (l2 - l3) / denom
    sphericity = l3 / denom
    anisotropy = (l1 - l3) / denom
    surface_variation = l3 / total
    omnivariance = (l1 * l2 * l3).clamp_min(0.0) ** (1.0 / 3.0)
    eigenentropy = -(l_norm * torch.log(l_norm + EPS)).sum(dim=-1)

    return torch.stack(
        [
            linearity,
            planarity,
            sphericity,
            anisotropy,
            surface_variation,
            omnivariance,
            eigenentropy,
        ],
        dim=-1,
    )


def fourier_positional_encoding(xyz, num_freqs=6):
    """Sinusoidal positional encoding for point coordinates."""
    freq_bands = (2.0 ** torch.arange(num_freqs, device=xyz.device, dtype=xyz.dtype))
    out = [xyz]
    for freq in freq_bands:
        scaled = xyz * freq * math.pi
        out.append(torch.sin(scaled))
        out.append(torch.cos(scaled))
    return torch.cat(out, dim=-1)


def estimate_surface_normals(xyz, knn_size=10):
    """Estimate per-point surface normals via local PCA on k-NN neighbourhoods.

    The normal is the eigenvector of the smallest covariance eigenvalue.
    Sign is resolved by flipping so that each normal points toward the origin
    (``n · x <= 0``), which is the usual LiDAR / object-centric convention.

    Args:
        xyz: (B, N, 3) point coordinates.
        knn_size: neighbourhood size (matches precomputed eigen k=10 by default).

    Returns:
        normals: (B, N, 3) unit surface normals.
    """
    B, N, _ = xyz.shape
    k = int(min(knn_size, N))

    dist = torch.cdist(xyz, xyz)
    _, idx = torch.topk(dist, k, dim=-1, largest=False, sorted=False)  # (B, N, k)

    batch_idx = torch.arange(B, device=xyz.device).view(B, 1, 1).expand(B, N, k)
    neighbors = xyz[batch_idx, idx]  # (B, N, k, 3)

    centered = neighbors - neighbors.mean(dim=2, keepdim=True)
    cov = centered.transpose(-1, -2) @ centered / max(k - 1, 1)  # (B, N, 3, 3)

    # torch.linalg.eigh: eigenvalues ascending → evecs[..., :, 0] is normal
    _, evecs = torch.linalg.eigh(cov)
    normals = evecs[..., 0]

    # Orient toward the origin to remove sign ambiguity.
    flip = (normals * xyz).sum(dim=-1, keepdim=True) > 0
    normals = torch.where(flip, -normals, normals)

    normals = normals / (normals.norm(dim=-1, keepdim=True) + EPS)
    return normals


class CurvEmbed(nn.Module):
    """Curvature / geometry embedding branch used by ED backbones."""

    def __init__(self, mode="raw_eig", hidden_dim=4, num_freqs=6, knn_size=10):
        super().__init__()
        self.mode = mode
        self.num_freqs = num_freqs
        self.knn_size = knn_size

        if mode == "raw_eig":
            in_dim = 3
        elif mode == "raw_xyz":
            in_dim = 3
        elif mode == "surf_normal":
            in_dim = 3
        elif mode == "norm_geo":
            in_dim = 7
        elif mode == "posenc":
            in_dim = 3 + 3 * 2 * num_freqs
        elif mode == "posenc_invariant":
            in_dim = 3 + 3 * 2 * num_freqs
        else:
            raise ValueError(f"Unsupported CurvEmbed mode: {mode}")

        self.phi1 = nn.Linear(in_dim, hidden_dim)
        self.phi2 = nn.Linear(hidden_dim, hidden_dim)

    def _build_input(self, xyz, eigenvalues):
        if self.mode == "raw_eig":
            return eigenvalues
        if self.mode == "raw_xyz":
            return xyz
        if self.mode == "surf_normal":
            return estimate_surface_normals(xyz, knn_size=self.knn_size)
        if self.mode == "norm_geo":
            return compute_geometric_descriptors(eigenvalues)
        if self.mode == "posenc":
            return fourier_positional_encoding(xyz, num_freqs=self.num_freqs)
        if self.mode == "posenc_invariant":
            radius = torch.norm(xyz, dim=-1, keepdim=True)
            elevation = torch.asin((xyz[..., 2:3] / (radius + EPS)).clamp(-1.0, 1.0))
            azimuth = torch.atan2(xyz[..., 1:2], xyz[..., 0:1])
            invariant = torch.cat([radius, elevation, azimuth], dim=-1)
            return fourier_positional_encoding(invariant, num_freqs=self.num_freqs)
        raise RuntimeError(f"Unhandled CurvEmbed mode: {self.mode}")

    def forward(self, xyz, eigenvalues):
        features = self._build_input(xyz, eigenvalues)
        return self.phi2(torch.relu(self.phi1(features)))
