#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
import os
import json
import sys
import torch
import numpy as np
from torch import nn
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from utils.sh_utils import RGB2SH
from utils.system_utils import mkdir_p
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import (
    inverse_sigmoid,
    get_expon_lr_func,
    build_rotation,
    strip_symmetric,
    build_scaling_rotation
)
from argparse import ArgumentParser, Namespace
import torch.nn.functional as F
from tqdm import tqdm
from arguments import ModelParams, PipelineParams, OptimizationParams
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim as fast_ssim

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


# ==============================================================================
# 1. 精细化 SF-Mask (无下采样、3x3 局部微方差、98% 分位数截断归一化)
# ==============================================================================
def compute_spatial_frequency_mask(img, cutoff_ratio=0.06, power_factor=1.5):
    """
    计算高保真空-频双域结构显著性掩码：
    - 移除全局降采样与大窗口卷积，防止细微缝隙 (如松针/树枝间隙) 产生掩码膨胀 (Dilation)；
    - 引入 98% 分位数截断归一化，规避孤立镜面高光拉爆极值导致暗部叶片显著性归零。
    """
    with torch.no_grad():
        # 1. 灰度转换
        gray = 0.2989 * img[0] + 0.5870 * img[1] + 0.1140 * img[2]
        h, w = gray.shape

        # 2. 频域高通滤波 (高斯衰减)
        fft_shift = torch.fft.fftshift(torch.fft.fft2(gray))
        center_h, center_w = h // 2, w // 2
        Y, X = torch.meshgrid(
            torch.arange(h, device=img.device),
            torch.arange(w, device=img.device),
            indexing='ij'
        )
        dist = torch.sqrt((Y - center_h) ** 2 + (X - center_w) ** 2)
        d0 = max(1.0, min(h, w) * cutoff_ratio)
        high_pass = 1.0 - torch.exp(-(dist ** 2) / (2 * (d0 ** 2)))
        high_freq = torch.fft.ifft2(torch.fft.ifftshift(fft_shift * high_pass)).real.abs()

        # 3. 空域微细局部方差 (精细 3x3 窗口)
        pad = 1
        gray_4d = gray.view(1, 1, h, w)
        kernel = torch.ones((1, 1, 3, 3), device=img.device) / 9.0
        local_mean = F.conv2d(gray_4d, kernel, padding=pad)
        local_sq_mean = F.conv2d(gray_4d ** 2, kernel, padding=pad)
        local_var = (local_sq_mean - local_mean ** 2).clamp(min=1e-6)
        spatial_edge = torch.sqrt(local_var).squeeze()

        # 4. 稳健 98% 分位数截断归一化
        hf_q = torch.quantile(high_freq, 0.98)
        se_q = torch.quantile(spatial_edge, 0.98)
        hf_norm = (high_freq / (hf_q + 1e-6)).clamp(0, 1)
        se_norm = (spatial_edge / (se_q + 1e-6)).clamp(0, 1)

        # 5. 非线性加权融合
        fused_mask = 0.5 * (hf_norm ** power_factor) + 0.5 * se_norm
        return fused_mask.clamp(0, 1)


# ==============================================================================
# 2. 单目深度几何损失 (平坦区鲁棒对齐 + 高频边缘硬截断)
# ==============================================================================
def compute_multiscale_depth_loss(rendered_depth, depth_gt, sf_mask=None, scales=[1.0, 0.5], edge_threshold=0.18):
    """
    单目深度几何约束：
    - 仅使用平坦低频区域 (sf_mask < edge_threshold) 拟合尺度与位移 (scale_a, shift_b)；
    - 高频区域 (sf_mask >= edge_threshold) 实施 Hard Masking (硬截断)，完全不产生损失梯度，防止深度 bleeding 破坏微细几何。
    """
    while rendered_depth.dim() > 2:
        rendered_depth = rendered_depth.squeeze(0)
    while depth_gt.dim() > 2:
        depth_gt = depth_gt.squeeze(0)
    if sf_mask is not None:
        while sf_mask.dim() > 2:
            sf_mask = sf_mask.squeeze(0)

    total_d_loss = torch.tensor(0.0, device=rendered_depth.device)
    valid_scales = 0

    for s in scales:
        if s == 1.0:
            pred_s = rendered_depth
            gt_s = depth_gt
            mask_s = sf_mask
        else:
            pred_s = F.interpolate(
                rendered_depth.unsqueeze(0).unsqueeze(0),
                scale_factor=s,
                mode='bilinear',
                align_corners=False
            ).squeeze(0).squeeze(0)
            gt_s = F.interpolate(
                depth_gt.unsqueeze(0).unsqueeze(0),
                scale_factor=s,
                mode='bilinear',
                align_corners=False
            ).squeeze(0).squeeze(0)
            mask_s = F.interpolate(
                sf_mask.unsqueeze(0).unsqueeze(0),
                scale_factor=s,
                mode='bilinear',
                align_corners=False
            ).squeeze(0).squeeze(0) if sf_mask is not None else None

        valid_mask = (gt_s > 0) & (pred_s > 0) & (~torch.isnan(pred_s)) & (~torch.isnan(gt_s))
        if valid_mask.sum() < 64:
            continue

        # 仅挑选低频平坦区参与仿射变换拟合
        if mask_s is not None:
            flat_mask = valid_mask & (mask_s < edge_threshold)
            align_mask = flat_mask if flat_mask.sum() > 64 else valid_mask
        else:
            align_mask = valid_mask

        pred_align = pred_s[align_mask]
        gt_align = gt_s[align_mask]

        cov_xy = (pred_align * gt_align).mean() - pred_align.mean() * gt_align.mean()
        var_x = (pred_align ** 2).mean() - (pred_align.mean() ** 2)

        if var_x > 1e-6:
            scale_a = torch.clamp(cov_xy / var_x, min=1e-3, max=100.0)
            shift_b = gt_align.mean() - scale_a * pred_align.mean()
        else:
            scale_a = torch.tensor(1.0, device=pred_s.device)
            shift_b = torch.tensor(0.0, device=pred_s.device)

        aligned_pred = scale_a * pred_s + shift_b
        diff = torch.abs(aligned_pred - gt_s)

        # 硬截断：高频边缘区域置信度置为 0
        if mask_s is not None:
            supervision_mask = valid_mask & (mask_s < edge_threshold)
            if supervision_mask.sum() > 64:
                total_d_loss += diff[supervision_mask].mean()
                valid_scales += 1
        else:
            total_d_loss += diff[valid_mask].mean()
            valid_scales += 1

    return total_d_loss / max(1, valid_scales)


# ==============================================================================
# 3. 训练主循环
# ==============================================================================
def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, args):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    # 初始化全局显著性历史记录
    gaussians.max_saliency = torch.zeros(gaussians.get_xyz.shape[0], device="cuda")

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    densify_grad_thresh = getattr(args, 'custom_densify_threshold', opt.densify_grad_threshold)

    def get_densify_thresh(iteration):
        if getattr(args, 'use_threshold_annealing', False):
            progress = min(1.0, iteration / max(1, opt.densify_until_iter))
            return densify_grad_thresh * (1.0 + 0.5 * (1.0 - progress))
        return densify_grad_thresh

    # 挂载单目深度图
    depths_dir = os.path.join(dataset.source_path, "depths")
    mounted_cnt = 0
    if os.path.exists(depths_dir):
        all_cams = scene.getTrainCameras() + scene.getTestCameras()
        for cam in all_cams:
            base_name = os.path.splitext(cam.image_name)[0]
            candidates = [
                f"{base_name}.npy", f"{cam.image_name}.npy",
                f"{base_name}.pt", f"{cam.image_name}.pt",
                f"{base_name}.pth", cam.image_name
            ]
            depth_p = None
            for cand in candidates:
                p = os.path.join(depths_dir, cand)
                if os.path.exists(p):
                    depth_p = p
                    break

            if depth_p is not None:
                try:
                    if depth_p.endswith(".npy"):
                        d_array = np.load(depth_p)
                        d_tensor = torch.from_numpy(d_array).float()
                    else:
                        d_tensor = torch.load(depth_p, map_location="cpu").float()

                    while d_tensor.dim() > 2:
                        d_tensor = d_tensor.squeeze(0)

                    target_h, target_w = cam.image_height, cam.image_width
                    if d_tensor.shape[0] != target_h or d_tensor.shape[1] != target_w:
                        d_tensor = F.interpolate(
                            d_tensor.unsqueeze(0).unsqueeze(0),
                            size=(target_h, target_w),
                            mode='bilinear',
                            align_corners=False
                        ).squeeze(0).squeeze(0)

                    cam.depth_prior = d_tensor
                    mounted_cnt += 1
                except Exception as e:
                    print(f"[WARN] Failed to load depth prior for {cam.image_name}: {e}")
        print(f"Loaded {mounted_cnt} monocular depth maps from {depths_dir}")

    if getattr(args, 'use_depth_loss', False) and mounted_cnt == 0:
        raise RuntimeError(
            f"Depth supervision is enabled, but no valid depth maps were found in {depths_dir}. "
            "Generate the depth priors before training."
        )

    # 预计算 SF-Mask
    need_sf_mask = (
        getattr(args, 'use_edge_weight', False)
        or getattr(args, 'use_saliency_regrowth', False)
        or getattr(args, 'use_low_freq_sh_reg', False)
        or getattr(args, 'use_depth_loss', False)
    )
    if need_sf_mask:
        print("⚙️  正在预计算全分辨率精细空-频结构掩码 (SF-Mask)...")
        for cam in scene.getTrainCameras():
            try:
                with torch.no_grad():
                    gt_im = cam.original_image.cuda()
                    cam.base_edge_mask = compute_spatial_frequency_mask(
                        gt_im,
                        cutoff_ratio=getattr(args, 'sf_cutoff_ratio', 0.06),
                        power_factor=getattr(args, 'sf_power_factor', 1.5)
                    ).detach()
            except Exception as e:
                print(f"⚠️ 相机 {cam.image_name} SF-Mask 计算失败: {e}，跳过")
                cam.base_edge_mask = None

    densify_count = 0
    print('\n' + '=' * 75)
    print('⚙️  SFG-3DGS 训练系统 (通用自适应版本):')
    print(f"   - 基础致密化门限: {opt.densify_grad_threshold}")
    print(f"   - 有界自适应致密化 (Bounded Saliency Densify): {'[开启]' if getattr(args, 'use_saliency_regrowth', False) else '[关闭]'}")
    print(f"   - 单目深度硬截断约束: {'[开启]' if getattr(args, 'use_depth_loss', False) else '[关闭]'}")
    print(f"   - 尺度感知球谐正则 (Scale-Aware SH Reg): {'[开启]' if getattr(args, 'use_low_freq_sh_reg', False) else '[关闭]'}")
    print('=' * 75 + '\n')

    MAX_VISIBLE_FOR_SALIENCY = 100000

    for iteration in range(first_iter, opt.iterations + 1):
        iter_start.record()
        gaussians.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # 严格单视角采样 (对齐原生 3DGS 训练步态)
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(torch.randint(0, len(viewpoint_stack), (1,)).item())

        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        from gaussian_renderer import render
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"],
            render_pkg["viewspace_points"],
            render_pkg["visibility_filter"],
            render_pkg["radii"]
        )
        rendered_depth = render_pkg.get("depth", None)
        gt_image = viewpoint_cam.original_image.cuda()

        # ---------------- 1. 光度损失 ----------------
        if getattr(args, 'use_edge_weight', False) and hasattr(viewpoint_cam, 'base_edge_mask') and viewpoint_cam.base_edge_mask is not None:
            edge_progress = min(1.0, iteration / opt.iterations)
            current_multiplier = 1.5 * (1.0 - edge_progress)
            edge_weight_map = 1.0 + viewpoint_cam.base_edge_mask * current_multiplier
            edge_weight_map = torch.clamp(edge_weight_map, min=1.0, max=2.5)
            Ll1 = (torch.abs(image - gt_image) * edge_weight_map).mean()
        else:
            Ll1 = l1_loss(image, gt_image)

        loss_rgb = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - fast_ssim(image, gt_image))

        # ---------------- 2. 单目深度几何损失 (延迟介入 + 硬截断) ----------------
        loss_depth = torch.tensor(0.0, device="cuda")
        is_depth_active = False
        if getattr(args, 'use_depth_loss', False) and iteration >= getattr(args, 'depth_start_iter', 3000):
            if rendered_depth is not None and getattr(viewpoint_cam, "depth_prior", None) is not None:
                is_depth_active = True
                depth_gt_gpu = viewpoint_cam.depth_prior.cuda()
                sf_m = getattr(viewpoint_cam, 'base_edge_mask', None)
                depth_scales = [1.0, 0.5] if iteration >= 12000 else ([1.0, 0.5, 0.25] if iteration >= 5000 else [0.5, 0.25])
                loss_depth = compute_multiscale_depth_loss(
                    rendered_depth,
                    depth_gt_gpu,
                    sf_mask=sf_m,
                    scales=depth_scales,
                    edge_threshold=getattr(args, 'depth_edge_threshold', 0.18)
                )

        # ---------------- 3. 尺度感知球谐正则 (Scale-Aware SH Regularization) ----------------
        sh_start_step = getattr(args, 'sh_reg_start_iter', 20000)
        sh_reg_loss = torch.tensor(0.0, device="cuda")
        if getattr(args, 'use_low_freq_sh_reg', False) and iteration > sh_start_step:
            rel_scale_thresh = getattr(args, 'sh_scale_ratio', 0.02) * scene.cameras_extent
            max_gaussian_scales = torch.max(gaussians.get_scaling, dim=-1)[0]
            is_large_gaussian = max_gaussian_scales > rel_scale_thresh
            is_low_saliency = gaussians.max_saliency < getattr(args, 'sh_saliency_thresh', 0.2)
            
            # 仅对背景大斑块高斯施加正则，细小高斯（叶片/高光）完全豁免
            sh_target_mask = is_large_gaussian & is_low_saliency
            sh_reg_loss = gaussians.compute_sh_regularization_loss_with_mask(
                lambda_sh_reg=getattr(args, 'lambda_sh_reg', 1e-5),
                target_mask=sh_target_mask
            )

        # ---------------- 总损失与反向传播 ----------------
        if is_depth_active:
            loss = loss_rgb + args.depth_weight * loss_depth + sh_reg_loss
        else:
            loss = loss_rgb + sh_reg_loss

        loss.backward()

        # 球谐梯度抑制 (同样基于尺度与显著性筛选)
        if getattr(args, 'use_low_freq_sh_reg', False) and iteration > sh_start_step:
            gaussians.apply_sh_grad_decay_with_mask(
                target_mask=sh_target_mask,
                grad_decay=getattr(args, 'sh_grad_decay', 0.3)
            )

        # ---------------- 4. 视角显著性反投影累积 ----------------
        need_saliency = (
            getattr(args, 'use_saliency_regrowth', False)
            or getattr(args, 'use_low_freq_sh_reg', False)
        )
        if need_saliency and hasattr(viewpoint_cam, 'base_edge_mask') and viewpoint_cam.base_edge_mask is not None:
            visible_idx = torch.where(visibility_filter)[0]
            if 0 < visible_idx.shape[0] <= MAX_VISIBLE_FOR_SALIENCY:
                with torch.no_grad():
                    xyz_vis = gaussians.get_xyz[visible_idx]
                    p_homo = torch.cat([xyz_vis, torch.ones_like(xyz_vis[..., :1])], dim=-1)
                    p_proj_homo = p_homo @ viewpoint_cam.full_proj_transform.T
                    w_div = p_proj_homo[..., 3:4]
                    valid_depth = (w_div.squeeze(-1) > 0.01)
                    p_ndc = p_proj_homo[..., :3] / (w_div + 1e-7)
                    valid_ndc = (
                        valid_depth
                        & (p_ndc[..., 0] >= -1.0) & (p_ndc[..., 0] <= 1.0)
                        & (p_ndc[..., 1] >= -1.0) & (p_ndc[..., 1] <= 1.0)
                    )
                    grid = p_ndc[..., :2].unsqueeze(0).unsqueeze(0)
                    edge_mask_4d = viewpoint_cam.base_edge_mask.unsqueeze(0).unsqueeze(0)

                    sampled_edge = F.grid_sample(
                        edge_mask_4d,
                        grid,
                        mode='bilinear',
                        padding_mode='zeros',
                        align_corners=False,
                    ).view(-1) * valid_ndc.float()

                    gaussians.max_saliency[visible_idx] = torch.maximum(
                        gaussians.max_saliency[visible_idx],
                        sampled_edge.detach()
                    )

        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Pts": f"{gaussians.get_xyz.shape[0]}", "Loss": f"{ema_loss_for_log:.4f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background))
            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)

            # ---------------- 5. 有界自适应致密化与剪枝 ----------------
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    densify_count += 1
                    cur_thresh = get_densify_thresh(iteration)
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None

                    # 计算每个高斯点的独立有界自适应门限: tau_i = tau_base / (1.0 + lambda * S_i)
                    if getattr(args, 'use_saliency_regrowth', False):
                        regrowth_lambda = getattr(args, 'regrowth_weight', 0.5)
                        bounded_saliency = torch.clamp(gaussians.max_saliency, 0.0, 1.0)
                        adaptive_scale = 1.0 + regrowth_lambda * bounded_saliency
                        per_gaussian_thresh = cur_thresh / adaptive_scale
                    else:
                        per_gaussian_thresh = cur_thresh

                    gaussians.densify_and_prune(
                        per_gaussian_thresh,
                        0.005,
                        scene.cameras_extent,
                        size_threshold,
                        radii,
                        use_sf_adaptive=getattr(args, 'use_saliency_regrowth', False),
                        sf_boost_factor=None,
                        use_geo_prune=False,
                        densify_step_count=densify_count
                    )

                    # 致密化后扩容 max_saliency 向量
                    new_num = gaussians.get_xyz.shape[0]
                    old_num = gaussians.max_saliency.shape[0]
                    if new_num > old_num:
                        pad = torch.zeros(new_num - old_num, device=gaussians.max_saliency.device)
                        gaussians.max_saliency = torch.cat([gaussians.max_saliency, pad], dim=0)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                if hasattr(gaussians, 'exposure_optimizer') and gaussians.exposure_optimizer is not None:
                    gaussians.exposure_optimizer.step()
                    gaussians.exposure_optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians.capture(), iteration), scene.model_path + f"/chkpnt{iteration}.pth")


def prepare_output_and_logger(args):
    if not args.model_path:
        import uuid
        unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    tb_writer = SummaryWriter(args.model_path) if TENSORBOARD_FOUND else None
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene: Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item())
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item())
        tb_writer.add_scalar('train_loss_patches/iter_time', elapsed)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = (
            {'name': 'test', 'cameras': scene.getTestCameras()},
            {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]}
        )
        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print(f"\n[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test:.6f} PSNR {psnr_test:.6f}")
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--disable_viewer", action='store_true', default=False)
    parser.add_argument("--custom_densify_threshold", type=float, default=0.0002)
    parser.add_argument("--use_threshold_annealing", action='store_true', default=False)

    # ---------------- SF-Mask 超参数 ----------------
    parser.add_argument("--sf_cutoff_ratio", type=float, default=0.06, help="High-pass filter cutoff radius ratio")
    parser.add_argument("--sf_power_factor", type=float, default=1.5, help="Nonlinear sharpness factor for frequency response")

    # ---------------- 单目深度约束 (通用统一配置) ----------------
    parser.add_argument("--use_depth_loss", action='store_true', default=False)
    parser.add_argument("--depth_start_iter", type=int, default=3000, help="Start depth supervision after initial geometry is formed")
    parser.add_argument("--depth_weight", type=float, default=0.001, help="Depth loss balancing weight")
    parser.add_argument("--depth_edge_threshold", type=float, default=0.18, help="Hard masking threshold for fine structures")
    parser.add_argument("--use_edge_weight", action='store_true', default=False)

    # ---------------- 有界自适应致密化 ----------------
    parser.add_argument("--use_saliency_regrowth", action='store_true', default=False)
    parser.add_argument("--regrowth_weight", type=float, default=0.4, help="Lambda factor for bounded threshold scaling")

    # ---------------- 尺度感知球谐正则 ----------------
    parser.add_argument("--use_low_freq_sh_reg", action='store_true', default=False)
    parser.add_argument("--sh_reg_start_iter", type=int, default=20000, help="Delay SH regularization intervention")
    parser.add_argument("--lambda_sh_reg", type=float, default=1e-5, help="Regularization strength for background floaters")
    parser.add_argument("--sh_saliency_thresh", type=float, default=0.2, help="Saliency cutoff for flat regions")
    parser.add_argument("--sh_scale_ratio", type=float, default=0.02, help="Relative scale threshold w.r.t cameras_extent")
    parser.add_argument("--sh_grad_decay", type=float, default=0.3)

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        args
    )