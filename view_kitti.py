import open3d as o3d
import numpy as np
import struct
import os
from sklearn.neighbors import NearestNeighbors

def load_kitti_velodyne_data(file_path):
    # 打开 .bin 文件
    points = np.fromfile(file_path, dtype=np.float32)
    points = points.reshape(-1, 4)  # 每个点有 x, y, z, intensity

    # 提取坐标和反射率
    coords = points[:, :3]  # x, y, z
    intensity = points[:, 3]  # intensity
    
    return coords, intensity

def main():
    # KITTI 数据文件路径
    file_path = "/home/bug/learn_ws/LiDar/kitti/velodyne/data/0000000021.bin"  # 需要替换为你下载的文件路径
    coords, intensity = load_kitti_velodyne_data(file_path)

    # 打印一下前 5 个点
    print("Last 5 points:")
    for i in range(5):
        print(f"Point {i}: x={coords[-(i+1), 0]}, y={coords[-(i+1), 1]}, z={coords[-(i+1), 2]}, intensity={intensity[-(i+1)]}")

    # 创建 Open3D 点云对象
    pcd = o3d.geometry.PointCloud()

    # 设置点云的坐标
    pcd.points = o3d.utility.Vector3dVector(coords)

    # 归一化反射率并设置点的颜色（intensity 对应 RGB）
    intensity_norm = np.clip(intensity / np.max(intensity), 0, 1)  # 归一化到 [0, 1]
    colors = np.zeros((len(intensity), 3))
    colors[:, 0] = intensity_norm  # 红色通道代表强度

    pcd.colors = o3d.utility.Vector3dVector(colors)

    # 可视化
    o3d.visualization.draw_geometries([pcd],
                                      window_name="KITTI LiDAR Data",
                                      width=800,
                                      height=600)
    

    # 计算每个点的密度（一个简单的近邻统计）
    # 设置近邻数
    k = 10
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(coords)
    distances, indices = nbrs.kneighbors(coords)

    # 使用距离的均值来表示密度
    density = np.mean(distances, axis=1)

    # 正常化密度，设置颜色
    density_norm = 1 - np.clip(density / np.max(density), 0, 1)
    colors[:, 1] = density_norm  # 将绿色通道用作密度

    # 可视化
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([pcd], window_name="LiDAR Data with Density", width=800, height=600)


if __name__ == "__main__":
    main()
