import open3d as o3d
import numpy as np


def main():
    # 读取示例点云
    pcd = o3d.io.read_point_cloud(
        o3d.data.DemoICPPointClouds().paths[0]
    )
    print(pcd)

    # 转成 numpy 数组看看
    points = np.asarray(pcd.points)
    print("Points shape:", points.shape)  # (N, 3)
    print("First 5 points:\n", points[:5])

    # 如果有颜色，也打印一下
    colors = np.asarray(pcd.colors)
    print("Colors shape:", colors.shape)  # (N, 3) or (0,)

    # 可视化
    o3d.visualization.draw_geometries([pcd],
                                      window_name="Point Cloud Demo",
                                      width=800,
                                      height=600)


if __name__ == "__main__":
    main()