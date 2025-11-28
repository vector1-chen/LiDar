import torch
import torch.nn.functional as F
import numpy as np
import cv2


from img_feature_backbone import ResNet18Backbone
from project_lidar_to_image import load_kitti_velodyne_bin, project_lidar_to_image, read_calib_cam_to_cam, read_calib_velo_to_cam

def preprocess_image_for_resnet(img_rgb):
    """
    img_rgb: (H, W, 3), uint8, [0,255]
    输出: tensor (1,3,H,W), float32, 标准化到 ImageNet 统计
    """
    img = img_rgb.astype(np.float32) / 255.0
    # HWC -> CHW
    img = np.transpose(img, (2, 0, 1))  # (3,H,W)
    img_tensor = torch.from_numpy(img).unsqueeze(0)  # (1,3,H,W)

    # ImageNet mean/std
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)

    img_tensor = (img_tensor - mean) / std
    return img_tensor


def extract_image_feature_map(img_rgb, device="cuda"):
    """
    返回 feature_map: (1, C, Hf, Wf)
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    backbone = ResNet18Backbone(pretrained=True, out_layer="layer4").to(device)
    backbone.eval()

    img_tensor = preprocess_image_for_resnet(img_rgb).to(device)  # (1,3,H,W)

    with torch.no_grad():
        feat = backbone(img_tensor)  # (1, C, Hf, Wf)
    return feat, img_tensor.shape[2:], feat.shape[2:]  # (H, W), (Hf, Wf)


def sample_img_features_for_points(feat_map, img_hw, feat_hw, uv):
    """
    feat_map: (1, C, Hf, Wf)   CNN 特征图
    img_hw: (H, W)             原图大小
    feat_hw: (Hf, Wf)          特征图大小
    uv: (N, 2)                 每个点在原图上的像素坐标 (u,v)，浮点或整数

    返回:
      point_feats: (N, C)
    """
    device = feat_map.device
    H, W = img_hw
    Hf, Wf = feat_hw

    uv = torch.from_numpy(uv).float().to(device)  # (N,2)
    u = uv[:, 0]
    v = uv[:, 1]

    # ---- 1) 原图 -> 特征图上的坐标 (u_f, v_f) ---- #
    u_f = u * (Wf - 1) / (W - 1)
    v_f = v * (Hf - 1) / (H - 1)

    # ---- 2) 特征图坐标 -> [-1,1] 归一化坐标 ---- #
    x_norm = 2.0 * u_f / (Wf - 1) - 1.0
    y_norm = 2.0 * v_f / (Hf - 1) - 1.0

    # ---- 3) 组装成 grid: (1, N, 1, 2) ---- #
    grid = torch.stack([x_norm, y_norm], dim=-1)  # (N,2)
    grid = grid.view(1, -1, 1, 2)                 # (1, N,1,2)

    # ---- 4) 调用 grid_sample ---- #
    # feat_map: (1,C,Hf,Wf)
    sampled = torch.nn.functional.grid_sample(
        feat_map, grid, mode='bilinear', padding_mode='border', align_corners=True
    )  # (1, C, N, 1)

    sampled = sampled.squeeze(0).squeeze(-1).transpose(0, 1)  # (N, C)
    return sampled  # (N, C)


def fusion_network(bin_path: str, img_path: str, num_classes: int = 512):
    # 1. 读取图像 + LiDAR + 投影像素 (u,v)

    # 假设你已经有投影后的 u, v (N_valid,) 和对应的点云 xyz (N_valid,3)
    # 这里举例：从 npy 读，或者你直接把之前的投影代码封装成函数
    # xyz: (N,3)
    # u, v: (N,)
    raw = np.fromfile(bin_path, dtype=np.float32)
    points = raw.reshape(-1, 4)          # (N,4): x,y,z,intensity
    xyz = points[:, :3]                  # (N,3)
    intensity = points[:, 3]             # (N,)

    N = xyz.shape[0]
    C = num_classes

    calib_cam2cam_path = f"/home/bug/learn_ws/LiDar/kitti/calib/calib_cam_to_cam.txt"
    calib_velo2cam_path = f"/home/bug/learn_ws/LiDar/kitti/calib/calib_velo_to_cam.txt"

    # 读图像
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 读标定
    cam_calib = read_calib_cam_to_cam(calib_cam2cam_path)
    velo_calib = read_calib_velo_to_cam(calib_velo2cam_path)
    P2 = cam_calib['P2']
    R0_rect = cam_calib['R0_rect']
    Tr_velo_to_cam = velo_calib['Tr_velo_to_cam']

    # 读 LiDAR
    points, intensity_all = load_kitti_velodyne_bin(bin_path)
    
    print(f"原始点云数量: {len(points)}")

    # 投影 (这个函数内部会过滤点,返回有效点的索引)
    u, v, pts_cam = project_lidar_to_image(points, P2, R0_rect, Tr_velo_to_cam, img_rgb.shape)
    
    print(f"投影到图像内的点数: {len(u)}")

    # 需要获取哪些点被保留了,这样才能同步过滤 intensity
    # 由于 project_lidar_to_image 内部做了两次过滤:
    # 1) in_front: pts_cam[:, 2] > 0
    # 2) valid: (u >= 0) & (u < w) & (v >= 0) & (v < h)
    # 我们需要重新执行这个逻辑来得到索引
    
    # 重新计算以获取有效索引
    N = points.shape[0]
    pts_hom = np.hstack([points, np.ones((N, 1))])
    
    Tr = np.zeros((4, 4))
    Tr[:3, :4] = Tr_velo_to_cam
    Tr[3, 3] = 1.0
    
    R0 = np.eye(4)
    R0[:3, :3] = R0_rect
    
    pts_cam_all = (R0 @ Tr @ pts_hom.T).T
    in_front = pts_cam_all[:, 2] > 0
    
    # 在前方点上计算投影
    pts_cam3 = pts_cam_all[in_front][:, :3].T
    proj = P2 @ np.vstack([pts_cam3, np.ones((1, pts_cam3.shape[1]))])
    u_all = proj[0, :] / proj[2, :]
    v_all = proj[1, :] / proj[2, :]
    
    h, w = img_rgb.shape[:2]
    valid = (u_all >= 0) & (u_all < w) & (v_all >= 0) & (v_all < h)
    
    # 计算最终的索引
    indices_front = np.where(in_front)[0]  # 前方点的原始索引
    indices_valid = indices_front[valid]   # 最终有效点的原始索引
    
    # 现在可以正确过滤 intensity
    intensity = intensity_all[indices_valid]  # (N_valid,)

    uv = np.stack([u, v], axis=-1)  # (N_valid, 2)
    xyz = pts_cam[:, :3]            # (N_valid, 3)

    # 2. 提取图像特征图
    feat_map, img_hw, feat_hw = extract_image_feature_map(img_rgb, device="cuda")
    # feat_map: (1,C,Hf,Wf)

    # 3. 在特征图上给每个 (u,v) 采样特征
    point_feats = sample_img_features_for_points(feat_map, img_hw, feat_hw, uv)
    # point_feats: (N,C)

    # 4. 融合到点云特征里
    #    假设同时有 intensity: (N,)
    intensity_t = torch.from_numpy(intensity).float().unsqueeze(-1).to(point_feats.device)  # (N,1)

    xyz_t = torch.from_numpy(xyz).float().to(point_feats.device)  # (N,3)

    # fused_feats = torch.cat([xyz_t, intensity_t, point_feats], dim=-1)  # (N, 3+1+C)
    
    # 返回 main.py 需要的三个值:
    # 1. points_xyz: (N, 3) numpy array - 点云坐标
    # 2. class_logits: (N, C) numpy array - 语义特征 (当作 logits)
    # 3. valid_mask: (N,) numpy array - 全部有效
    
    points_xyz_np = xyz_t.cpu().numpy()  # (N, 3)
    class_logits_np = point_feats.cpu().numpy()  # (N, 512)
    valid_mask_np = np.ones(len(points_xyz_np), dtype=bool)  # (N,) 全部有效

    return points_xyz_np, class_logits_np, valid_mask_np