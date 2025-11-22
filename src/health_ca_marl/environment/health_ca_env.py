"""
Health Cellular Automata Multi-Agent RL Environment.

224×224 grid of pixel agents that collectively visualize health indicators
through constrained local actions and global coordination.
"""

import gymnasium as gym
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import cv2


@dataclass
class EnvConfig:
    """Environment configuration."""
    grid_size: int = 224
    action_delta: int = 10  # ±10 per RGB channel
    micro_steps_per_macro: int = 50
    neighborhood_size: int = 5
    
    # Constraint weights
    brightness_sum_weight: float = 1.0
    centroid_weight: float = 0.5
    spatial_smooth_weight: float = 0.3
    temporal_smooth_weight: float = 0.2
    entropy_bonus: float = 0.01
    
    # Centroid clustering
    n_clusters: int = 8
    cluster_method: str = 'kmeans'  # 'kmeans' or 'spatial'
    
    # Normalization
    target_sum_scale: float = 1_000_000  # RGB sum scaling constant


class HealthCAEnv(gym.Env):
    """
    Multi-agent environment for health data visualization via CA dynamics.
    
    Observation Space (per agent):
        - Local patch: (5, 5, 3) RGB values in neighborhood
        - Global features: [current_target, next_target, step_index, 
                           country_embedding[32], indicator_embedding[16]]
        Total: ~55-60 dims (flattened patch + global features)
    
    Action Space (per agent):
        - Discrete(27): All combinations of {-10, 0, +10} for R, G, B
        - Or factorized: 3 × Discrete(3) for each channel independently
    
    Reward:
        Global reward shared by all agents based on constraint satisfaction.
    """
    
    def __init__(
        self,
        config: EnvConfig,
        time_series: np.ndarray,
        country_id: int,
        indicator_id: int,
        country_embedding: Optional[np.ndarray] = None,
        indicator_embedding: Optional[np.ndarray] = None
    ):
        super().__init__()
        
        self.config = config
        self.grid_size = config.grid_size
        self.time_series = time_series  # Shape: (T,) normalized values
        self.micro_steps = config.micro_steps_per_macro
        self.total_timesteps = len(time_series)
        
        # Embeddings
        self.country_id = country_id
        self.indicator_id = indicator_id
        self.country_embedding = (
            np.asarray(country_embedding, dtype=np.float32)
            if country_embedding is not None
            else np.zeros(32, dtype=np.float32)
        )
        self.indicator_embedding = (
            np.asarray(indicator_embedding, dtype=np.float32)
            if indicator_embedding is not None
            else np.zeros(16, dtype=np.float32)
        )
        self.global_feature_dim = 3 + len(self.country_embedding) + len(self.indicator_embedding)
        
        # State
        self.grid = None  # (H, W, 3) current RGB image
        self.step_idx = 0
        self.macro_idx = 0
        self.prev_grid: Optional[np.ndarray] = None
        self.global_features = np.zeros(self.global_feature_dim, dtype=np.float32)
        
        # Agent bookkeeping
        self.agent_positions = self._compute_agent_positions()
        self.num_agents = self.agent_positions.shape[0]
        
        # Action mapping: {-delta, 0, +delta} for each channel
        delta = self.config.action_delta
        single_channel = np.array([-delta, 0, delta], dtype=np.int16)
        action_lookup = []
        for r in single_channel:
            for g in single_channel:
                for b in single_channel:
                    action_lookup.append([r, g, b])
        self.action_lookup = np.array(action_lookup, dtype=np.int16)
        
        # Define spaces
        self.observation_space = gym.spaces.Dict({
            'local_patch': gym.spaces.Box(
                low=0, high=255,
                shape=(config.neighborhood_size, config.neighborhood_size, 3),
                dtype=np.uint8
            ),
            'global_features': gym.spaces.Box(
                low=-10, high=10,
                shape=(self.global_feature_dim,),
                dtype=np.float32
            )
        })
        
        self.action_space = gym.spaces.Discrete(27)  # 3^3 combinations
        
        # Precompute cluster assignments if using spatial clustering
        self.cluster_centers = self._init_cluster_centers()
        self._warned_no_kmeans = False
    
    def _init_cluster_centers(self) -> np.ndarray:
        """Initialize spatial cluster centers for centroid constraints."""
        if self.config.cluster_method != 'spatial':
            return None
        
        n = self.config.n_clusters
        grid_rows = int(np.ceil(np.sqrt(n)))
        grid_cols = int(np.ceil(n / grid_rows))
        row_edges = np.linspace(0, self.grid_size, grid_rows + 1, dtype=int)
        col_edges = np.linspace(0, self.grid_size, grid_cols + 1, dtype=int)
        
        centers = []
        for i in range(grid_rows):
            for j in range(grid_cols):
                if len(centers) >= n:
                    break
                row_start, row_end = row_edges[i], row_edges[i + 1]
                col_start, col_end = col_edges[j], col_edges[j + 1]
                centers.append([
                    (row_start + row_end) // 2,
                    (col_start + col_end) // 2
                ])
        return np.array(centers)
    
    def _compute_agent_positions(self) -> np.ndarray:
        """Precompute agent coordinate list."""
        grid_indices = np.stack(
            np.meshgrid(np.arange(self.grid_size), np.arange(self.grid_size), indexing='ij'),
            axis=-1
        )
        return grid_indices.reshape(-1, 2)
    
    def reset(self, seed: Optional[int] = None) -> Tuple[Dict, Dict]:
        """Reset environment to initial state."""
        super().reset(seed=seed)
        
        # Initialize grid with random colors or gradient
        if seed is not None:
            np.random.seed(seed)
        
        # Start with a smooth gradient based on initial target
        initial_target = self.time_series[0]
        self.grid = self._init_grid_from_target(initial_target)
        
        self.step_idx = 0
        self.macro_idx = 0
        self.prev_grid = None
        self._update_global_features()
        
        # Get observations for all agents
        obs = self._get_all_observations()
        info = {'macro_step': self.macro_idx, 'micro_step': self.step_idx}
        
        return obs, info
    
    def _init_grid_from_target(self, target: float) -> np.ndarray:
        """Initialize grid colors based on target value."""
        # Create smooth gradient with some noise
        grid = np.zeros((self.grid_size, self.grid_size, 3), dtype=np.float32)
        
        # Base color from target (e.g., blue for low, red for high)
        base_color = self._target_to_color(target)
        
        # Add spatial gradient
        y, x = np.ogrid[:self.grid_size, :self.grid_size]
        gradient = (y + x) / (2 * self.grid_size)
        
        for c in range(3):
            grid[:, :, c] = base_color[c] * (0.7 + 0.3 * gradient)
        
        # Add noise
        noise = np.random.randn(self.grid_size, self.grid_size, 3) * 10
        grid += noise
        
        return np.clip(grid, 0, 255).astype(np.uint8)
    
    def _target_to_color(self, target: float) -> np.ndarray:
        """Map normalized target value to base RGB color."""
        # Low values -> blue, high values -> red (via HSV)
        hue = (1 - target) * 0.6  # 0.6 (blue) -> 0.0 (red)
        rgb = cv2.cvtColor(
            np.uint8([[[hue * 179, 200, 200]]]),
            cv2.COLOR_HSV2RGB
        )[0, 0]
        return rgb
    
    def step(self, actions: Dict[Tuple[int, int], int]) -> Tuple[Dict, float, bool, bool, Dict]:
        """
        Execute one micro-step.
        
        Args:
            actions: Dict mapping (i, j) position -> action index
        
        Returns:
            observations, reward, terminated, truncated, info
        """
        # Apply actions to update grid
        self._apply_actions(actions)
        
        # Compute reward
        reward = self._compute_reward()
        
        # Advance time
        self.step_idx += 1
        
        # Check if macro-step completed
        terminated = False
        truncated = False
        
        if self.step_idx >= self.micro_steps:
            self.step_idx = 0
            self.macro_idx += 1
            
            if self.macro_idx >= len(self.time_series) - 1:
                terminated = True
        
        self._update_global_features()
        
        # Get new observations
        obs = self._get_all_observations()
        info = {
            'macro_step': self.macro_idx,
            'micro_step': self.step_idx,
            'reward_components': self.last_reward_components
        }
        
        return obs, reward, terminated, truncated, info
    
    def _apply_actions(self, actions: Dict[Tuple[int, int], int]):
        """Apply actions to update pixel colors."""
        if not actions:
            return
        
        positions = np.array(list(actions.keys()), dtype=np.int32)
        action_indices = np.array(list(actions.values()), dtype=np.int32)
        action_indices = np.clip(action_indices, 0, len(self.action_lookup) - 1)
        
        deltas = self.action_lookup[action_indices]
        rows = positions[:, 0]
        cols = positions[:, 1]
        
        updated = self.grid[rows, cols].astype(np.int16) + deltas
        self.grid[rows, cols] = np.clip(updated, 0, 255).astype(np.uint8)
    
    def _build_global_feature_vector(self) -> np.ndarray:
        """Construct shared global feature vector."""
        current_target = self.time_series[self.macro_idx]
        next_target = (
            self.time_series[self.macro_idx + 1]
            if self.macro_idx < len(self.time_series) - 1
            else current_target
        )
        step_normalized = self.step_idx / max(1, self.micro_steps)
        features = np.concatenate([
            [current_target, next_target, step_normalized],
            self.country_embedding,
            self.indicator_embedding
        ])
        return features.astype(np.float32)
    
    def _update_global_features(self):
        self.global_features = self._build_global_feature_vector()
    
    def _compute_reward(self) -> float:
        """Compute global reward based on multiple constraints."""
        # Get current and next targets
        current_target = self.time_series[self.macro_idx]
        next_target = (
            self.time_series[self.macro_idx + 1] 
            if self.macro_idx < len(self.time_series) - 1
            else current_target
        )
        
        # Interpolate target for current micro-step
        alpha = self.step_idx / self.micro_steps
        interp_target = (1 - alpha) * current_target + alpha * next_target
        
        # 1. Brightness sum constraint
        r_sum = self._compute_brightness_sum_reward(interp_target)
        
        # 2. Centroid constraint
        r_centroid = self._compute_centroid_reward(interp_target)
        
        # 3. Spatial smoothness
        r_smooth = self._compute_spatial_smoothness_reward()
        
        # 4. Temporal smoothness (if not first step)
        r_temporal = (
            self._compute_temporal_smoothness_reward() 
            if self.prev_grid is not None else 0.0
        )
        
        # Store current grid for next step
        self.prev_grid = self.grid.copy()
        
        # Combine rewards
        total_reward = (
            self.config.brightness_sum_weight * r_sum +
            self.config.centroid_weight * r_centroid +
            self.config.spatial_smooth_weight * r_smooth +
            self.config.temporal_smooth_weight * r_temporal
        )
        
        # Store components for logging
        self.last_reward_components = {
            'brightness_sum': r_sum,
            'centroid': r_centroid,
            'spatial_smooth': r_smooth,
            'temporal_smooth': r_temporal,
            'total': total_reward
        }
        
        return total_reward
    
    def _compute_brightness_sum_reward(self, target: float) -> float:
        """Reward for matching target brightness sum."""
        current_sum = self.grid.sum()
        target_sum = target * self.config.target_sum_scale
        
        error = np.abs(current_sum - target_sum)
        # Negative reward proportional to error
        reward = -error / self.config.target_sum_scale
        
        return reward
    
    def _compute_centroid_reward(self, target: float) -> float:
        """Reward for matching target centroid colors."""
        # Cluster pixels and compute centroids
        if self.config.cluster_method == 'spatial':
            centroids = self._compute_spatial_centroids()
        else:
            centroids = self._compute_kmeans_centroids()
        
        # Get target centroid colors based on indicator value
        target_centroids = self._get_target_centroids(target)
        
        # Compute L2 distance
        distances = np.linalg.norm(centroids - target_centroids, axis=1)
        reward = -distances.mean()
        
        return reward
    
    def _compute_spatial_centroids(self) -> np.ndarray:
        """Compute centroids by spatial regions."""
        n = self.config.n_clusters
        grid_rows = int(np.ceil(np.sqrt(n)))
        grid_cols = int(np.ceil(n / grid_rows))
        row_edges = np.linspace(0, self.grid_size, grid_rows + 1, dtype=int)
        col_edges = np.linspace(0, self.grid_size, grid_cols + 1, dtype=int)
        
        centroids = []
        for i in range(grid_rows):
            for j in range(grid_cols):
                if len(centroids) >= n:
                    break
                region = self.grid[row_edges[i]:row_edges[i+1], col_edges[j]:col_edges[j+1]]
                if region.size == 0:
                    continue
                centroids.append(region.mean(axis=(0, 1)))
        return np.array(centroids)
    
    def _compute_kmeans_centroids(self) -> np.ndarray:
        """Compute centroids using K-means on color."""
        try:
            from sklearn.cluster import KMeans
        except ImportError:
            if not self._warned_no_kmeans:
                print("⚠ scikit-learn not available; falling back to spatial centroids.")
                self._warned_no_kmeans = True
            return self._compute_spatial_centroids()
        
        pixels = self.grid.reshape(-1, 3)
        kmeans = KMeans(n_clusters=self.config.n_clusters, n_init=10, random_state=42)
        kmeans.fit(pixels)
        
        return kmeans.cluster_centers_
    
    def _get_target_centroids(self, target: float) -> np.ndarray:
        """Get target centroid colors based on indicator value."""
        # Map target to color palette (low -> blue, high -> red)
        centroids = []
        
        for i in range(self.config.n_clusters):
            # Create variation around main color
            offset = (i / self.config.n_clusters) * 0.2 - 0.1
            adjusted_target = np.clip(target + offset, 0, 1)
            color = self._target_to_color(adjusted_target)
            centroids.append(color)
        
        return np.array(centroids)
    
    def _compute_spatial_smoothness_reward(self) -> float:
        """Reward for spatial smoothness (CA fluidity)."""
        # Compute neighbor differences
        diff_h = np.abs(self.grid[1:, :] - self.grid[:-1, :]).sum()
        diff_v = np.abs(self.grid[:, 1:] - self.grid[:, :-1]).sum()
        
        total_diff = diff_h + diff_v
        max_diff = 2 * 255 * 3 * self.grid_size * (self.grid_size - 1)
        
        # Negative reward for high differences
        reward = -total_diff / max_diff
        
        return reward
    
    def _compute_temporal_smoothness_reward(self) -> float:
        """Reward for temporal smoothness."""
        if self.prev_grid is None:
            return 0.0
        
        diff = np.abs(self.grid - self.prev_grid).sum()
        max_diff = 255 * 3 * self.grid_size ** 2
        
        # Small changes are good
        reward = -diff / max_diff
        
        return reward
    
    def _get_all_observations(self) -> Dict[Tuple[int, int], Dict]:
        """Get observations for all agents."""
        patches, globals_batch = self.get_observation_batch(self.agent_positions)
        obs = {}
        for idx, (i, j) in enumerate(self.agent_positions):
            obs[(int(i), int(j))] = {
                'local_patch': patches[idx],
                'global_features': globals_batch[idx]
            }
        return obs
    
    def get_observation_batch(self, positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return batched local patches and global features for positions."""
        positions = np.asarray(positions, dtype=np.int32)
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("positions must have shape (N, 2)")
        
        pad = self.config.neighborhood_size // 2
        padded = np.pad(self.grid, ((pad, pad), (pad, pad), (0, 0)), mode='edge')
        rows = positions[:, 0] + pad
        cols = positions[:, 1] + pad
        offsets = np.arange(-pad, pad + 1)
        
        row_idx = rows[:, None, None] + offsets[None, :, None]
        col_idx = cols[:, None, None] + offsets[None, None, :]
        patches = padded[row_idx, col_idx].astype(np.uint8)
        
        global_features = np.repeat(
            self.global_features[None, :],
            positions.shape[0],
            axis=0
        )
        return patches, global_features.astype(np.float32)
    
    def render(self) -> np.ndarray:
        """Return current grid as RGB image."""
        return self.grid.copy()


# Helper function to create multiple environments for different countries
def make_multi_country_envs(
    config: EnvConfig,
    time_series_dict: Dict[str, np.ndarray],
    country_embeddings: Dict[str, np.ndarray],
    indicator_id: int,
    indicator_embedding: np.ndarray
) -> List[HealthCAEnv]:
    """Create environments for multiple countries."""
    envs = []
    
    for country_idx, (country_code, time_series) in enumerate(time_series_dict.items()):
        env = HealthCAEnv(
            config=config,
            time_series=time_series,
            country_id=country_idx,
            indicator_id=indicator_id,
            country_embedding=country_embeddings.get(country_code),
            indicator_embedding=indicator_embedding
        )
        envs.append(env)
    
    return envs
