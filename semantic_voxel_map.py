import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定的 softmax，用于把 logits 变成概率。"""
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


@dataclass
class VoxelState:
    """单个体素中保存的状态。"""
    num_classes: int
    # 语义分布：P(c)，用概率直接存（简单直观）
    class_prob: np.ndarray = field(init=False)
    # 观测次数，可以用于调节融合强度
    obs_count: int = 0

    def __post_init__(self):
        # 初始化为均匀先验：所有类别等概率
        self.class_prob = np.ones(self.num_classes, dtype=np.float32) / self.num_classes

    def bayesian_update(self, obs_prob: np.ndarray):
        """
        对该 voxel 执行一次 Bayes 融合：
        P_new(c) ∝ P_old(c) * P_obs(c)
        最后再归一化。
        obs_prob: 本次观测到的 P(c | z)
        """
        # 元素乘：相当于 P_old(c) * P_obs(c)
        posterior_unnorm = self.class_prob * obs_prob
        # 避免全 0
        s = posterior_unnorm.sum()
        if s <= 1e-9:
            # 保持原先分布（极端情况）
            return
        self.class_prob = posterior_unnorm / s
        self.obs_count += 1


class SemanticVoxelMap3D:
    """
    3D 语义体素地图：
    - 稀疏存储：只存有观测的 voxel
    - 每个 voxel 存一个 VoxelState（语义概率分布 + 观测次数）
    """

    def __init__(
        self,
        voxel_size: float,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        z_range: Tuple[float, float],
        num_classes: int,
        class_colors: Optional[np.ndarray] = None,
    ):
        """
        voxel_size: 体素边长 (m)
        x_range / y_range / z_range: (min, max)，世界坐标系下地图边界
        num_classes: 语义类别数
        class_colors: (num_classes, 3)，每类一个 RGB 颜色（0~1），用于可视化
        """
        self.voxel_size = voxel_size
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.z_min, self.z_max = z_range
        self.num_classes = num_classes

        # 用字典做稀疏体素：key = (ix, iy, iz), value = VoxelState
        self.voxels: Dict[Tuple[int, int, int], VoxelState] = {}

        # 可视化颜色映射
        if class_colors is None:
            # 简单生成一些颜色
            rng = np.random.RandomState(0)
            self.class_colors = rng.rand(num_classes, 3).astype(np.float32)
            # 让第 0 类是背景就用暗一点的颜色
            self.class_colors[0] *= 0.3
        else:
            self.class_colors = class_colors.astype(np.float32)

    # -------------------
    # 坐标转换工具
    # -------------------
    def world_to_grid(self, x: float, y: float, z: float) -> Optional[Tuple[int, int, int]]:
        """
        世界坐标 -> voxel 索引 (ix, iy, iz)
        超出范围返回 None。
        """
        if not (self.x_min <= x < self.x_max and
                self.y_min <= y < self.y_max and
                self.z_min <= z < self.z_max):
            return None

        ix = int((x - self.x_min) / self.voxel_size)
        iy = int((y - self.y_min) / self.voxel_size)
        iz = int((z - self.z_min) / self.voxel_size)
        return (ix, iy, iz)

    def grid_to_world(self, ix: int, iy: int, iz: int) -> Tuple[float, float, float]:
        """
        voxel 索引 -> 该体素中心的世界坐标 (cx, cy, cz)
        """
        cx = self.x_min + (ix + 0.5) * self.voxel_size
        cy = self.y_min + (iy + 0.5) * self.voxel_size
        cz = self.z_min + (iz + 0.5) * self.voxel_size
        return cx, cy, cz

    # -------------------
    # 地图更新（核心）
    # -------------------
    def update_with_points(
        self,
        points_xyz: np.ndarray,
        class_scores: np.ndarray,
        is_logits: bool = True,
        valid_mask: Optional[np.ndarray] = None,
    ):
        """
        用一帧点云更新语义地图（Bayesian Fusion）

        points_xyz: (N,3) 点云坐标（世界坐标系或 LiDAR 坐标系，但要跟你设的范围一致）
        class_scores: (N,C) 每个点的网络输出：
            - 如果 is_logits=True，则先 softmax -> 概率
            - 如果 is_logits=False，则认为已经是概率 P(c|z)

        valid_mask: (N,) 可选布尔向量，用来过滤无效点（例如投影出界、置信度太低）
        """
        assert points_xyz.shape[0] == class_scores.shape[0]
        N = points_xyz.shape[0]
        C = class_scores.shape[1]
        assert C == self.num_classes

        if valid_mask is None:
            valid_mask = np.ones(N, dtype=bool)
        else:
            assert valid_mask.shape[0] == N

        # 如果是 logits：转成概率
        if is_logits:
            obs_prob_all = softmax(class_scores, axis=1)
        else:
            obs_prob_all = class_scores

        for i in range(N):
            if not valid_mask[i]:
                continue

            x, y, z = points_xyz[i]
            voxel_idx = self.world_to_grid(x, y, z)
            if voxel_idx is None:
                continue  # 超出地图范围

            obs_prob = obs_prob_all[i]  # (C,)

            if voxel_idx not in self.voxels:
                # 初始化 voxel，先验为均匀分布，再做一次 Bayes 更新
                v = VoxelState(num_classes=self.num_classes)
                v.bayesian_update(obs_prob)
                self.voxels[voxel_idx] = v
            else:
                v = self.voxels[voxel_idx]
                v.bayesian_update(obs_prob)

    # -------------------
    # 导出可视化点云
    # -------------------
    def export_points_for_vis(self, min_obs_count: int = 1):
        """
        导出体素中心以及颜色，方便用 Open3D 可视化。

        min_obs_count: 最小观测次数过滤
        返回:
          centers: (M,3)
          colors: (M,3), 0~1
          class_ids: (M,)
        """
        centers = []
        colors = []
        class_ids = []

        for (ix, iy, iz), v in self.voxels.items():
            if v.obs_count < min_obs_count:
                continue

            cx, cy, cz = self.grid_to_world(ix, iy, iz)
            centers.append([cx, cy, cz])

            # 取当前最可能的语义类别
            c = int(np.argmax(v.class_prob))
            class_ids.append(c)
            colors.append(self.class_colors[c])

        if len(centers) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,), dtype=np.int32)

        return (
            np.asarray(centers, dtype=np.float32),
            np.asarray(colors, dtype=np.float32),
            np.asarray(class_ids, dtype=np.int32),
        )
