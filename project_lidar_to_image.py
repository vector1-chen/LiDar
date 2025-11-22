import numpy as np
import cv2
import open3d as o3d


def read_calib_cam_to_cam(path):
    """
    读取KITTI相机标定文件
    返回P2 (相机2的投影矩阵) 和 R0_rect (统一校正旋转矩阵)
    """
    data = {}
    with open(path, 'r') as f:
        for line in f:
            if ':' not in line:
                continue
            key, value = line.split(':', 1)
            value = value.strip()
            
            # 读取相机2的校正投影矩阵 (彩色相机)
            if key == 'P_rect_02':
                data['P2'] = np.array([float(x) for x in value.split()]).reshape(3, 4)
            
            # 读取相机0的校正旋转矩阵 (作为统一的校正基准)
            elif key == 'R_rect_02':
                data['R0_rect'] = np.array([float(x) for x in value.split()]).reshape(3, 3)
    
    return data


def read_calib_velo_to_cam(path):
    """
    读取KITTI的LiDAR到相机的变换矩阵
    从 R (3x3旋转矩阵) 和 T (3x1平移向量) 组合成 Tr_velo_to_cam (3x4)
    """
    data = {}
    R = None
    T = None
    
    with open(path, 'r') as f:
        for line in f:
            if ':' not in line:
                continue
            key, value = line.split(':', 1)
            value = value.strip()
            
            # 读取旋转矩阵 R (3x3)
            if key == 'R':
                R = np.array([float(x) for x in value.split()]).reshape(3, 3)
            
            # 读取平移向量 T (3x1)
            elif key == 'T':
                T = np.array([float(x) for x in value.split()]).reshape(3, 1)
    
    # 组合 R 和 T 成 3x4 的变换矩阵
    if R is not None and T is not None:
        data['Tr_velo_to_cam'] = np.hstack([R, T])  # [R | T] -> (3, 4)
    
    return data


def load_kitti_velodyne_bin(bin_path):
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    coords = points[:, :3]
    intensity = points[:, 3]
    return coords, intensity


def project_lidar_to_image(points, P2, R0_rect, Tr_velo_to_cam, img_shape):
    """ points: (N,3) in LiDAR frame """
    # 1) 扩展为齐次坐标 (N,4)
    N = points.shape[0]
    pts_hom = np.hstack([points, np.ones((N, 1))])  # (N,4)

    # 2) LiDAR -> Camera
    Tr = np.zeros((4, 4))
    Tr[:3, :4] = Tr_velo_to_cam
    Tr[3, 3] = 1.0

    R0 = np.eye(4)
    R0[:3, :3] = R0_rect

    # 3) rectified camera coords
    pts_cam = (R0 @ Tr @ pts_hom.T).T  # (N,4)

    # 只保留在前方的点
    in_front = pts_cam[:, 2] > 0
    pts_cam = pts_cam[in_front]
    pts_hom = pts_hom[in_front]

    # 4) 投影到像素坐标
    pts_cam3 = pts_cam[:, :3].T  # (3,N')
    proj = P2 @ np.vstack([pts_cam3, np.ones((1, pts_cam3.shape[1]))])  # (3,N')

    u = proj[0, :] / proj[2, :]
    v = proj[1, :] / proj[2, :]

    # 5) 过滤在图像外的点
    h, w = img_shape[:2]
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)

    u = u[valid]
    v = v[valid]
    pts_cam_valid = pts_cam[valid]

    return u, v, pts_cam_valid


def main():
    img_path = f"/home/bug/learn_ws/LiDar/kitti/image_02/data/0000000021.png"
    bin_path = f"/home/bug/learn_ws/LiDar/kitti/velodyne/data/0000000021.bin"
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
    points, intensity = load_kitti_velodyne_bin(bin_path)

    # 投影
    u, v, pts_cam = project_lidar_to_image(points, P2, R0_rect, Tr_velo_to_cam, img_rgb.shape)

    # 打印统计信息
    print(f"总点数: {len(points)}")
    print(f"投影到图像内的点数: {len(u)}")
    print(f"图像尺寸: {img_rgb.shape[1]} x {img_rgb.shape[0]}")
    print(f"点的垂直分布 (v坐标):")
    print(f"  最小值: {v.min():.1f}")
    print(f"  最大值: {v.max():.1f}")
    print(f"  平均值: {v.mean():.1f}")
    print(f"  中位数: {np.median(v):.1f}")
    
    # 根据深度着色
    img_vis = img_rgb.copy()
    depths = pts_cam[:, 2]  # Z坐标表示深度
    
    for i in range(len(u)):
        # 深度归一化到 [0, 1], 近的点亮,远的点暗
        depth_norm = np.clip(depths[i] / 50.0, 0, 1)  # 假设最远50米
        
        # 颜色映射: 近处=红色, 远处=蓝色
        r = int(255 * (1 - depth_norm))
        b = int(255 * depth_norm)
        
        cv2.circle(img_vis, (int(u[i]), int(v[i])), 2, (r, 0, b), -1)

    img_vis = cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)
    cv2.imshow("LiDAR points on image (colored by depth)", img_vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # —— 在对齐完成后加这些 —— #

    # 取对应的像素 RGB 作为点云的“图像特征”
    u_int = u.astype(np.int32)
    v_int = v.astype(np.int32)

    img_feat = img_rgb[v_int, u_int, :]   # (N', 3)  每个 LiDAR 点对应一个 RGB

    # 构建一个带颜色的点云
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    # 用相机系下的点或者 LiDAR 点都行，这里用摄像机坐标系下的 3D 点
    pcd.points = o3d.utility.Vector3dVector(pts_cam[:, :3])  # /10 只是缩放方便看

    # 归一化 RGB 到 [0,1]
    img_feat_norm = img_feat.astype(np.float32) / 255.0
    pcd.colors = o3d.utility.Vector3dVector(img_feat_norm)

    o3d.visualization.draw_geometries([pcd],
                                      window_name="Colored LiDAR with image RGB",
                                      width=800,
                                      height=600)



if __name__ == "__main__":
    main()
