#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp

try:
    from diff_gaussian_rasterization._C import fusedssim, fusedssim_backward
    FUSEDSSIM_AVAILABLE = True
except Exception:
    FUSEDSSIM_AVAILABLE = False

C1 = 0.01 ** 2
C2 = 0.03 ** 2

class FusedSSIMMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C1, C2, img1, img2):
        ssim_map = fusedssim(C1, C2, img1, img2)
        ctx.save_for_backward(img1.detach(), img2)
        ctx.C1 = C1
        ctx.C2 = C2
        return ssim_map

    @staticmethod
    def backward(ctx, opt_grad):
        img1, img2 = ctx.saved_tensors
        C1, C2 = ctx.C1, ctx.C2
        grad = fusedssim_backward(C1, C2, img1, img2, opt_grad)
        return None, None, grad, None

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1_val = 0.01 ** 2
    C2_val = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1_val) * (2 * sigma12 + C2_val)) / ((mu1_sq + mu2_sq + C1_val) * (sigma1_sq + sigma2_sq + C2_val))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def fast_ssim(img1, img2):
    if FUSEDSSIM_AVAILABLE and img1.is_cuda:
        ssim_map = FusedSSIMMap.apply(C1, C2, img1, img2)
        return ssim_map.mean()
    return ssim(img1, img2)


# ==============================================================================
# [创新点 1 (A1) & 创新点 2 (A2): 鲁棒双域深度置信度与跨尺度仿射对齐损失]
# ==============================================================================

def compute_depth_edge_mask(depth_map: torch.Tensor, threshold: float = 0.25) -> torch.Tensor:
    """
    检测单目深度图突变边缘 (安全归一化为 2D [H, W])
    """
    d_2d = depth_map.squeeze()
    if d_2d.dim() != 2:
        return torch.zeros((1, 1), device=depth_map.device)

    d_4d = d_2d.unsqueeze(0).unsqueeze(0)

    laplacian_kernel = torch.tensor(
        [[0.0, 1.0, 0.0],
         [1.0, -4.0, 1.0],
         [0.0, 1.0, 0.0]], 
        dtype=d_4d.dtype, device=d_4d.device
    ).unsqueeze(0).unsqueeze(0)

    d_min = d_4d.min()
    d_max = d_4d.max()
    d_norm = (d_4d - d_min) / (d_max - d_min + 1e-7)

    depth_edge = F.conv2d(d_norm, laplacian_kernel, padding=1).abs()
    edge_mask = (depth_edge.squeeze() > threshold).float()
    return edge_mask


def compute_robust_affine_depth_loss(
    rendered_depth: torch.Tensor, 
    depth_prior: torch.Tensor, 
    sf_mask: torch.Tensor = None, 
    edge_threshold: float = 0.25
) -> torch.Tensor:
    """
    空-频双域深度置信度加权仿射对齐损失 (A1, 包含数值溢出防护)
    """
    d_rend_2d = rendered_depth.squeeze()
    d_prior_2d = depth_prior.squeeze()

    if d_rend_2d.dim() != 2 or d_prior_2d.dim() != 2:
        return (rendered_depth * 0.0).sum()

    if d_rend_2d.shape != d_prior_2d.shape:
        d_prior_2d = F.interpolate(
            d_prior_2d.view(1, 1, *d_prior_2d.shape),
            size=d_rend_2d.shape,
            mode='bilinear',
            align_corners=False
        ).squeeze()

    depth_edge = compute_depth_edge_mask(d_prior_2d, threshold=edge_threshold)
    
    # 构造置信度掩码: 深度边缘跳变区降权 50%
    conf = 1.0 - 0.5 * depth_edge
    if sf_mask is not None:
        sf_m = sf_mask.squeeze()
        if sf_m.shape != conf.shape:
            sf_m = F.interpolate(
                sf_m.view(1, 1, *sf_m.shape), 
                size=conf.shape, 
                mode='bilinear', 
                align_corners=False
            ).squeeze()
        # 纹理高频区降权 70%
        conf = conf * (1.0 - 0.7 * torch.clamp(sf_m, 0.0, 1.0))

    valid_mask = (d_prior_2d > 1e-4) & (d_rend_2d > 1e-4) & (conf > 0.05)
    if valid_mask.sum() < 64:
        return (rendered_depth * 0.0).sum()

    d_rend = d_rend_2d[valid_mask]
    d_gt = d_prior_2d[valid_mask]
    w = conf[valid_mask]
    w_sum = w.sum() + 1e-7

    # 加权最小二乘求解尺度 alpha 与位移 beta (增加数值安全钳位)
    with torch.no_grad():
        mean_rend = (w * d_rend).sum() / w_sum
        mean_gt = (w * d_gt).sum() / w_sum
        var_rend = (w * (d_rend - mean_rend) ** 2).sum() / w_sum
        covar = (w * (d_rend - mean_rend) * (d_gt - mean_gt)).sum() / w_sum
        
        alpha = covar / (var_rend + 1e-7)
        alpha = torch.clamp(alpha, min=0.01, max=10.0)  # 防爆保护
        beta = mean_gt - alpha * mean_rend
        beta = torch.clamp(beta, min=-50.0, max=50.0)   # 防爆保护

    aligned_rend = alpha * d_rend + beta
    depth_loss = (w * torch.abs(aligned_rend - d_gt)).sum() / w_sum
    return depth_loss


def compute_multiscale_depth_loss(
    rendered_depth: torch.Tensor,
    pseudo_depth: torch.Tensor,
    sf_mask: torch.Tensor = None,
    scales: list = [1.0, 0.5, 0.25],
    edge_threshold: float = 0.25
) -> torch.Tensor:
    """
    多尺度深度几何约束 (A2)
    """
    d_rend_2d = rendered_depth.squeeze()
    d_pseu_2d = pseudo_depth.squeeze()
    if d_rend_2d.dim() != 2 or d_pseu_2d.dim() != 2:
        return (rendered_depth * 0.0).sum()

    h_rend, w_rend = d_rend_2d.shape
    rend_4d = d_rend_2d.view(1, 1, h_rend, w_rend).float()
    pseu_4d = d_pseu_2d.view(1, 1, *d_pseu_2d.shape).float()

    total_loss = torch.zeros(1, device=rendered_depth.device)
    weight_sum = 0.0

    for scale in scales:
        target_size = (max(1, int(h_rend * scale)), max(1, int(w_rend * scale)))
        if scale == 1.0:
            rend_v = d_rend_2d
            pseu_v = d_pseu_2d
            sf_v = sf_mask.squeeze() if sf_mask is not None else None
        else:
            rend_v = F.interpolate(rend_4d, size=target_size, mode='bilinear', align_corners=False).squeeze()
            pseu_v = F.interpolate(pseu_4d, size=target_size, mode='bilinear', align_corners=False).squeeze()
            if sf_mask is not None:
                sf_2d = sf_mask.squeeze()
                sf_v = F.interpolate(sf_2d.view(1, 1, *sf_2d.shape), size=target_size, mode='bilinear', align_corners=False).squeeze()
            else:
                sf_v = None

        scale_loss = compute_robust_affine_depth_loss(
            rend_v, 
            pseu_v, 
            sf_mask=sf_v, 
            edge_threshold=edge_threshold
        )
        total_loss = total_loss + scale_loss
        weight_sum += 1.0

    return (total_loss / max(1.0, weight_sum)).squeeze()