"""
OXTS 数据转位姿工具
将 KITTI OXTS (GPS/IMU) 数据转换为世界坐标系下的 4x4 位姿矩阵
以第一帧为原点构建局部 ENU (East-North-Up) 坐标系
"""

import numpy as np
from pathlib import Path


# ========================================
# 1. 标定数据读取
# ========================================

def read_calib_imu_to_velo(calib_file):
    """
    读取 IMU 到 LiDAR 的标定文件
    
    参数:
        calib_file: calib_imu_to_velo.txt 路径
    
    返回:
        dict: {'R': 3x3旋转矩阵, 'T': 3x1平移向量, 'Tr_imu_to_velo': 4x4变换矩阵}
    """
    calib = {}
    with open(calib_file, 'r') as f:
        for line in f.readlines():
            if line.strip() == '' or line.startswith('calib_time'):
                continue
            key, value = line.split(':', 1)
            key = key.strip()
            value = value.strip()
            
            if key == 'R':
                calib['R'] = np.array([float(x) for x in value.split()]).reshape(3, 3)
            elif key == 'T':
                calib['T'] = np.array([float(x) for x in value.split()])
    
    # 构造 4x4 变换矩阵
    Tr = np.eye(4)
    Tr[:3, :3] = calib['R']
    Tr[:3, 3] = calib['T']
    calib['Tr_imu_to_velo'] = Tr
    
    return calib


# ========================================
# 2. OXTS 数据读取
# ========================================

def read_oxts_file(oxts_file):
    """
    读取单个 OXTS 文件，返回字典
    
    参数:
        oxts_file: .txt 文件路径
    
    返回:
        dict: 包含所有字段的字典
    """
    with open(oxts_file, 'r') as f:
        values = [float(x) for x in f.readline().split()]
    
    return {
        'lat': values[0],      # 纬度 (度)
        'lon': values[1],      # 经度 (度)
        'alt': values[2],      # 海拔 (米)
        'roll': values[3],     # 横滚角 (弧度)
        'pitch': values[4],    # 俯仰角 (弧度)
        'yaw': values[5],      # 偏航角 (弧度)
        'vn': values[6],       # 北向速度 (m/s)
        've': values[7],       # 东向速度 (m/s)
        'vf': values[8],       # 前向速度 (m/s)
        'vl': values[9],       # 左向速度 (m/s)
        'vu': values[10],      # 上向速度 (m/s)
        'ax': values[11],      # X 加速度 (m/s^2)
        'ay': values[12],      # Y 加速度 (m/s^2)
        'az': values[13],      # Z 加速度 (m/s^2)
        'af': values[14],      # 前向加速度 (m/s^2)
        'al': values[15],      # 左向加速度 (m/s^2)
        'au': values[16],      # 上向加速度 (m/s^2)
        'wx': values[17],      # X 角速度 (rad/s)
        'wy': values[18],      # Y 角速度 (rad/s)
        'wz': values[19],      # Z 角速度 (rad/s)
        'wf': values[20],      # 前向角速度 (rad/s)
        'wl': values[21],      # 左向角速度 (rad/s)
        'wu': values[22],      # 上向角速度 (rad/s)
        'pos_accuracy': values[23],  # 位置精度 (m)
        'vel_accuracy': values[24],  # 速度精度 (m/s)
        'navstat': int(values[25]),  # 导航状态
        'numsats': int(values[26]),  # 卫星数量
        'posmode': int(values[27]),  # 位置模式
        'velmode': int(values[28]),  # 速度模式
        'orimode': int(values[29]),  # 方向模式
    }


# ========================================
# 2. 坐标系转换
# ========================================

def latlon_to_mercator(lat, lon, scale):
    """
    GPS 经纬度 -> Mercator 投影 (简化版，适用于小范围)
    
    参数:
        lat: 纬度 (度)
        lon: 经度 (度)
        scale: 缩放因子 (地球半径)
    
    返回:
        (x, y): Mercator 坐标 (米)
    """
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    
    x = scale * lon_rad
    y = scale * np.log(np.tan(np.pi / 4 + lat_rad / 2))
    
    return x, y


def rotation_matrix_from_rpy(roll, pitch, yaw):
    """
    从 Roll-Pitch-Yaw 欧拉角构造旋转矩阵
    
    参数:
        roll: 横滚角 (弧度), 绕 X 轴
        pitch: 俯仰角 (弧度), 绕 Y 轴
        yaw: 偏航角 (弧度), 绕 Z 轴
    
    返回:
        R: 3x3 旋转矩阵
    """
    # Roll (绕 X 轴)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    
    # Pitch (绕 Y 轴)
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    
    # Yaw (绕 Z 轴)
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    
    # 组合: R = Rz * Ry * Rx
    R = Rz @ Ry @ Rx
    return R


def oxts_to_pose_matrix(oxts_data, origin_oxts, scale=6378137.0):
    """
    将单帧 OXTS 数据转换为相对于原点的 4x4 位姿矩阵
    
    参数:
        oxts_data: 当前帧的 OXTS 数据字典
        origin_oxts: 原点帧 (第 0 帧) 的 OXTS 数据字典
        scale: 地球半径 (米), 默认 WGS84
    
    返回:
        T: 4x4 位姿矩阵 (从 IMU/OXTS 坐标系到世界坐标系)
    """
    # 1. 计算当前帧和原点的 Mercator 坐标
    x_origin, y_origin = latlon_to_mercator(origin_oxts['lat'], origin_oxts['lon'], scale)
    x_current, y_current = latlon_to_mercator(oxts_data['lat'], oxts_data['lon'], scale)
    
    # 2. 计算相对位移 (ENU 坐标系)
    tx = x_current - x_origin  # East
    ty = y_current - y_origin  # North
    tz = oxts_data['alt'] - origin_oxts['alt']  # Up
    
    # 3. 构造旋转矩阵 (从 IMU 姿态)
    R = rotation_matrix_from_rpy(oxts_data['roll'], oxts_data['pitch'], oxts_data['yaw'])
    
    # 4. 组装 4x4 位姿矩阵
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [tx, ty, tz]
    
    return T


# ========================================
# 3. 批量处理多帧
# ========================================

def load_oxts_poses(oxts_dir):
    """
    加载整个序列的 OXTS 数据，计算所有帧的位姿矩阵
    
    参数:
        oxts_dir: OXTS 数据目录 (如 "./kitti/oxts/data")
    
    返回:
        poses: List[np.ndarray], 每帧的 4x4 位姿矩阵
        oxts_list: List[dict], 每帧的原始 OXTS 数据
    """
    oxts_dir = Path(oxts_dir)
    oxts_files = sorted(oxts_dir.glob("*.txt"))
    
    if len(oxts_files) == 0:
        raise FileNotFoundError(f"在 {oxts_dir} 中找不到 OXTS 文件")
    
    print(f"[Info] 找到 {len(oxts_files)} 个 OXTS 文件")
    
    # 读取所有 OXTS 数据
    oxts_list = [read_oxts_file(f) for f in oxts_files]
    
    # 以第 0 帧为原点
    origin_oxts = oxts_list[0]
    
    # 计算每帧的位姿
    poses = []
    for i, oxts_data in enumerate(oxts_list):
        pose = oxts_to_pose_matrix(oxts_data, origin_oxts)
        poses.append(pose)
    
    print(f"[Info] 成功计算 {len(poses)} 个位姿矩阵")
    
    return poses, oxts_list


# ========================================
# 4. LiDAR 点云转世界坐标
# ========================================

def transform_lidar_to_world(lidar_points, pose_matrix, Tr_imu_to_velo):
    """
    将 LiDAR 点云转换到世界坐标系
    
    完整变换链:
    LiDAR 坐标系 -> IMU 坐标系 -> 世界坐标系
    
    参数:
        lidar_points: (N, 3) LiDAR 点云 (x, y, z)
        pose_matrix: (4, 4) 当前帧的 IMU 位姿矩阵（OXTS 输出）
        Tr_imu_to_velo: (4, 4) IMU 到 LiDAR 的变换
    
    返回:
        world_points: (N, 3) 世界坐标系下的点云
    """
    N = lidar_points.shape[0]
    
    # 1. 转为齐次坐标
    lidar_hom = np.hstack([lidar_points, np.ones((N, 1))])  # (N, 4)
    
    # 2. LiDAR -> IMU 坐标系
    # Tr_imu_to_velo 是 IMU->LiDAR，我们需要其逆变换 LiDAR->IMU
    Tr_velo_to_imu = np.linalg.inv(Tr_imu_to_velo)
    
    imu_hom = (Tr_velo_to_imu @ lidar_hom.T).T  # (N, 4)
    
    # 3. IMU 坐标系 -> 世界坐标系
    # pose_matrix 是 IMU 在世界坐标系中的位姿
    world_hom = (pose_matrix @ imu_hom.T).T  # (N, 4)
    
    # 4. 提取 xyz
    world_points = world_hom[:, :3]
    
    return world_points


# ========================================
# 5. 示例代码
# ========================================

def demo_transform_single_frame():
    """
    演示: 将单帧 LiDAR 点云转换到世界坐标系
    """
    print("=" * 70)
    print("演示: LiDAR 点云 -> 世界坐标系转换")
    print("=" * 70)
    
    # 1. 加载 OXTS 位姿
    oxts_dir = "./kitti/oxts/data"
    poses, oxts_list = load_oxts_poses(oxts_dir)
    
    # 2. 加载标定数据
    calib_imu2velo_path = "./kitti/calib/calib_imu_to_velo.txt"
    imu_calib = read_calib_imu_to_velo(calib_imu2velo_path)
    Tr_imu_to_velo = imu_calib['Tr_imu_to_velo']
    
    print(f"\n[Info] IMU 到 LiDAR 标定:")
    print(f"  平移: {imu_calib['T']}")
    print(f"  旋转矩阵形状: {imu_calib['R'].shape}")
    
    # 3. 加载第 5 帧的点云
    frame_idx = 5
    bin_path = f"./kitti/velodyne/data/{frame_idx:010d}.bin"
    
    raw = np.fromfile(bin_path, dtype=np.float32)
    lidar_points = raw.reshape(-1, 4)[:, :3]  # (N, 3)
    
    print(f"\n[Info] 处理第 {frame_idx} 帧")
    print(f"  LiDAR 点云数量: {lidar_points.shape[0]}")
    
    # 4. 转换到世界坐标系
    pose_matrix = poses[frame_idx]
    world_points = transform_lidar_to_world(lidar_points, pose_matrix, None, Tr_imu_to_velo)
    
    print(f"  世界坐标范围:")
    print(f"    X: [{world_points[:, 0].min():.2f}, {world_points[:, 0].max():.2f}] 米")
    print(f"    Y: [{world_points[:, 1].min():.2f}, {world_points[:, 1].max():.2f}] 米")
    print(f"    Z: [{world_points[:, 2].min():.2f}, {world_points[:, 2].max():.2f}] 米")
    
    # 5. 打印位姿信息
    print(f"\n  第 {frame_idx} 帧位姿 (相对第 0 帧):")
    print(f"    平移: [{pose_matrix[0, 3]:.2f}, {pose_matrix[1, 3]:.2f}, {pose_matrix[2, 3]:.2f}] 米")
    
    oxts = oxts_list[frame_idx]
    print(f"    姿态 (度): Roll={np.degrees(oxts['roll']):.2f}, "
          f"Pitch={np.degrees(oxts['pitch']):.2f}, "
          f"Yaw={np.degrees(oxts['yaw']):.2f}")
    print(f"    速度: {oxts['vf']:.2f} m/s (前向)")
    
    print("\n✅ 转换完成!")
    
    return world_points, pose_matrix


def demo_multi_frame_map():
    """
    演示: 多帧点云融合到世界坐标系，构建全局地图
    """
    print("\n" + "=" * 70)
    print("演示: 多帧点云融合到全局地图")
    print("=" * 70)
    
    # 1. 加载位姿
    oxts_dir = "./kitti/oxts/data"
    poses, oxts_list = load_oxts_poses(oxts_dir)
    
    # 2. 加载标定
    calib_imu2velo_path = "./kitti/calib/calib_imu_to_velo.txt"
    imu_calib = read_calib_imu_to_velo(calib_imu2velo_path)
    Tr_imu_to_velo = imu_calib['Tr_imu_to_velo']
    
    # 3. 处理多帧 (0, 5, 10, 15, 20)
    all_world_points = []
    
    for frame_idx in [0, 5, 10, 15, 20]:
        bin_path = f"./kitti/velodyne/data/{frame_idx:010d}.bin"
        
        raw = np.fromfile(bin_path, dtype=np.float32)
        lidar_points = raw.reshape(-1, 4)[:, :3]
        
        # 转换到世界坐标
        pose_matrix = poses[frame_idx]
        world_points = transform_lidar_to_world(lidar_points, pose_matrix, None, Tr_imu_to_velo)
        
        all_world_points.append(world_points)
        
        print(f"[Info] 帧 {frame_idx}: {lidar_points.shape[0]} 点 -> 世界坐标")
    
    # 4. 合并所有点
    global_map = np.vstack(all_world_points)
    
    print(f"\n✅ 全局地图构建完成!")
    print(f"  总点数: {global_map.shape[0]:,}")
    print(f"  X 范围: [{global_map[:, 0].min():.2f}, {global_map[:, 0].max():.2f}] 米")
    print(f"  Y 范围: [{global_map[:, 1].min():.2f}, {global_map[:, 1].max():.2f}] 米")
    print(f"  Z 范围: [{global_map[:, 2].min():.2f}, {global_map[:, 2].max():.2f}] 米")
    
    # 5. 可视化 (可选)
    try:
        import open3d as o3d
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(global_map)
        
        # 根据高度着色
        colors = np.zeros_like(global_map)
        z_normalized = (global_map[:, 2] - global_map[:, 2].min()) / (global_map[:, 2].max() - global_map[:, 2].min())
        colors[:, 0] = z_normalized  # R
        colors[:, 1] = 1 - z_normalized  # G
        colors[:, 2] = 0.5
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        print("\n🎨 打开 Open3D 可视化...")
        o3d.visualization.draw_geometries(
            [pcd],
            window_name="全局地图 (世界坐标系)",
            width=1200,
            height=800,
        )
    except ImportError:
        print("\n⚠️  未安装 Open3D，跳过可视化")
    
    return global_map


# ========================================
# 主函数
# ========================================

if __name__ == "__main__":
    # 运行演示
    print("\n🚀 开始演示...\n")
    
    # 演示 1: 单帧转换
    world_points, pose = demo_transform_single_frame()
    
    # 演示 2: 多帧融合
    global_map = demo_multi_frame_map()
    
    print("\n" + "=" * 70)
    print("✅ 所有演示完成!")
    print("=" * 70)
