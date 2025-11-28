import os
import glob
import numpy as np
import open3d as o3d

from semantic_voxel_map import SemanticVoxelMap3D
from fuse_cnn_lidar import fusion_network
from colorsys import hsv_to_rgb
from oxts_to_pose import load_oxts_poses, transform_lidar_to_world, read_calib_imu_to_velo


# ==============================
# 1. 主流程：构建语义体素地图
# ==============================
def main():
    # --------- 1.1 数据路径设置 ---------
    # 换成你自己 KITTI velodyne 所在路径
    Velodyne_ROOT = "./kitti/velodyne/data"
    Img_ROOT = "./kitti/image_02/data"
    oxts_dir = "./kitti/oxts/data"
    calib_imu2velo_path = f"/home/bug/learn_ws/LiDar/kitti/calib/calib_imu_to_velo.txt"


    imu_calib = read_calib_imu_to_velo(calib_imu2velo_path)
    Tr_imu_to_velo = imu_calib['Tr_imu_to_velo']
    bin_files = sorted(glob.glob(os.path.join(Velodyne_ROOT, "*.bin")))
    img_files = sorted(glob.glob(os.path.join(Img_ROOT, "*.png")))
    poses, oxts_list = load_oxts_poses(oxts_dir)

    if len(bin_files) == 0:
        print(f"[Error] 在 {Velodyne_ROOT} 下没有找到 *.bin 点云文件，请检查路径。")
        return

    # 限制一下帧数，避免太慢，可以先用 10 帧试试
    MAX_FRAMES = 2
    bin_files = bin_files[:MAX_FRAMES]
    img_files = img_files[:MAX_FRAMES]
    print(f"[Info] 将使用 {len(bin_files)} 帧点云更新语义地图。")

    # --------- 2.2 创建语义体素地图 ---------
    # 你可以根据自己场景调整范围
    voxel_size = 0.01  # 5cm 一个 voxel
    x_range = (-50.0, 50.0)  # 车辆前后方向
    y_range = (-50.0, 50.0)  # 左右
    z_range = (-50.0, 50.0)    # 高度
    num_classes = 512          # 语义类别数（和网络输出一致）

    # 自定义颜色（方便看）
    rng = np.random.RandomState(42)
    class_colors = rng.rand(num_classes, 3).astype(np.float32)
    # 为 ResNet18 layer4 的 512 维语义特征编排颜色
    # 使用 HSV 色彩空间均匀分布，避免相似颜色
    class_colors = np.array([
        hsv_to_rgb(i / num_classes, 0.7, 0.9)   
        for i in range(num_classes)
    ]).astype(np.float32)

    sem_map = SemanticVoxelMap3D(
        voxel_size=voxel_size,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
        num_classes=num_classes,
        class_colors=class_colors,
    )

    # --------- 2.3 遍历多帧点云，Bayesian 融合更新地图 ---------
    for frame_idx, bin_path in enumerate(bin_files):
        print(f"[Info] 处理第 {frame_idx} 帧: {os.path.basename(bin_path)}")

        # 这里用 fusion_network，你以后改成自己的融合网络
        points_xyz, class_logits, valid_mask = fusion_network(
            bin_path,
            img_files[frame_idx],
            num_classes=num_classes
        )

        # 反投影到世界坐标系
        pose_matrix = poses[frame_idx]
        world_points = transform_lidar_to_world(points_xyz, pose_matrix, Tr_imu_to_velo)

        # 调用语义体素地图更新（内部用 Bayesian Fusion）
        sem_map.update_with_points(
            points_xyz=world_points,
            class_scores=class_logits,
            is_logits=True,
            valid_mask=valid_mask,
        )

    # --------- 2.4 导出可视化点云（体素中心 + 颜色） ---------
    centers, colors, class_ids = sem_map.export_points_for_vis(min_obs_count=1)
    print(f"[Info] 地图中共有 {centers.shape[0]} 个有效体素。")

    if centers.shape[0] == 0:
        print("[Warning] 没有任何体素被更新，请检查数据范围与 voxel 参数。")
        return

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(centers)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # --------- 2.5 使用 Open3D 可视化 ---------
    print("[Info] 打开 Open3D 可视化窗口，可以旋转查看 3D 语义地图。")
    o3d.visualization.draw_geometries(
        [pcd],
        window_name="Semantic Voxel Map (Bayesian Fusion)",
        width=1200,
        height=800,
    )


if __name__ == "__main__":
    main()
