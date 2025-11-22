"""
Utility functions for model evaluation, visualization export, and analysis.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from health_ca_marl.data.datamodule import build_data_module
from health_ca_marl.data.loaders import HealthDataLoader, HealthDataPreprocessor
from health_ca_marl.environment.health_ca_env import EnvConfig, HealthCAEnv
from health_ca_marl.models.actor import PixelActor, FactorizedPixelActor, EmbeddingLayer
from health_ca_marl.models.critic import GlobalCritic, LightweightCritic, MultiScaleCritic


class ModelEvaluator:
    """Evaluate trained models on various metrics."""
    
    def __init__(self, actor, critic, embeddings, device='cpu'):
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.embeddings = embeddings.to(device)
        self.device = device
        
        self.actor.eval()
        self.critic.eval()
        self.embeddings.eval()
    
        self.eval_batch_size = 4096
    
    def evaluate_constraint_satisfaction(
        self,
        env: Union[HealthCAEnv, List[HealthCAEnv]],
        num_episodes: int = 10
    ) -> Dict[str, float]:
        """
        Evaluate how well the model satisfies constraints.
        
        Returns metrics like:
        - Mean absolute error on brightness sum
        - Centroid distance
        - Smoothness scores
        """
        if isinstance(env, list):
            results = [self._evaluate_single_env(e, num_episodes) for e in env]
            return {
                key: float(np.mean([r[key] for r in results]))
                for key in results[0].keys()
            }
        return self._evaluate_single_env(env, num_episodes)
    
    def _evaluate_single_env(self, env: HealthCAEnv, num_episodes: int) -> Dict[str, float]:
        metrics = {
            'brightness_error': [],
            'centroid_error': [],
            'spatial_smooth': [],
            'temporal_smooth': []
        }
        
        for _ in range(num_episodes):
            env.reset()
            done = False
            episode_metrics = {k: [] for k in metrics.keys()}
            
            with torch.no_grad():
                while not done:
                    action_dict = self._compute_actions(env)
                    _, _, terminated, truncated, info = env.step(action_dict)
                    
                    # Record metrics
                    if 'reward_components' in info:
                        components = info['reward_components']
                        episode_metrics['brightness_error'].append(-components['brightness_sum'])
                        episode_metrics['centroid_error'].append(-components['centroid'])
                        episode_metrics['spatial_smooth'].append(-components['spatial_smooth'])
                        episode_metrics['temporal_smooth'].append(-components['temporal_smooth'])
                    
                    done = terminated or truncated
            
            # Aggregate episode
            for key in metrics.keys():
                if episode_metrics[key]:
                    metrics[key].append(np.mean(episode_metrics[key]))
        
        # Average across episodes
        return {k: float(np.mean(v) if v else 0.0) for k, v in metrics.items()}
    
    def _compute_actions(self, env: HealthCAEnv) -> Dict[Tuple[int, int], int]:
        """Compute deterministic policy actions for all agents in batches."""
        action_dict: Dict[Tuple[int, int], int] = {}
        positions = getattr(env, 'agent_positions', None)
        if positions is None:
            obs_dict = env._get_all_observations()  # Fallback for legacy envs
            for pos, obs in obs_dict.items():
                patch = torch.from_numpy(obs['local_patch']).float().permute(2, 0, 1).unsqueeze(0) / 255.0
                global_feat = torch.from_numpy(obs['global_features']).float().unsqueeze(0)
                patch = patch.to(self.device)
                global_feat = global_feat.to(self.device)
                action, _, _ = self.actor.act(patch, global_feat, deterministic=True)
                action_dict[pos] = action.item()
            return action_dict
        
        for start in range(0, len(positions), self.eval_batch_size):
            batch_positions = positions[start:start + self.eval_batch_size]
            patches_np, global_feats_np = env.get_observation_batch(batch_positions)
            
            patches = torch.from_numpy(patches_np).float().permute(0, 3, 1, 2) / 255.0
            global_feats = torch.from_numpy(global_feats_np).float()
            
            patches = patches.to(self.device)
            global_feats = global_feats.to(self.device)
            
            actions, _, _ = self.actor.act(patches, global_feats, deterministic=True)
            for pos, action in zip(batch_positions, actions.cpu().numpy()):
                action_dict[(int(pos[0]), int(pos[1]))] = int(action)
        
        return action_dict
    
    def compute_diversity_score(
        self,
        frames: List[np.ndarray]
    ) -> float:
        """
        Compute visual diversity score using frame differences.
        
        Higher score means more varied patterns over time.
        """
        if len(frames) < 2:
            return 0.0
        
        differences = []
        for i in range(len(frames) - 1):
            diff = np.abs(frames[i].astype(float) - frames[i+1].astype(float)).mean()
            differences.append(diff)
        
        return np.mean(differences)
    
    def analyze_color_distribution(
        self,
        frames: List[np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Analyze color distribution across frames.
        
        Returns histograms for R, G, B channels.
        """
        frames_array = np.stack(frames)
        
        return {
            'red_hist': np.histogram(frames_array[:, :, :, 0].flatten(), bins=256, range=(0, 256))[0],
            'green_hist': np.histogram(frames_array[:, :, :, 1].flatten(), bins=256, range=(0, 256))[0],
            'blue_hist': np.histogram(frames_array[:, :, :, 2].flatten(), bins=256, range=(0, 256))[0]
        }


class VideoExporter:
    """Export generated frames to video files."""
    
    @staticmethod
    def export_single_country(
        frames: List[np.ndarray],
        output_path: str,
        fps: int = 30,
        codec: str = 'mp4v'
    ):
        """Export frames for a single country to video."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if not frames:
            print("No frames to export")
            return
        
        height, width = frames[0].shape[:2]
        
        fourcc = cv2.VideoWriter_fourcc(*codec)
        out = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height)
        )
        
        for frame in tqdm(frames, desc="Exporting video"):
            # Convert RGB to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
        
        out.release()
        print(f"✓ Video saved to {output_path}")
    
    @staticmethod
    def export_multi_country_grid(
        frames_dict: Dict[str, List[np.ndarray]],
        output_path: str,
        rows: int,
        cols: int,
        fps: int = 30,
        padding: int = 5
    ):
        """Export multi-country grid to video."""
        country_codes = list(frames_dict.keys())[:rows * cols]
        max_frames = max(len(frames) for frames in frames_dict.values())
        
        # Create first frame to get dimensions
        from health_ca_marl.visualization.interface import create_grid_layout
        first_grid = create_grid_layout(frames_dict, 0, rows, cols, padding)
        height, width = first_grid.shape[:2]
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        for frame_idx in tqdm(range(max_frames), desc="Exporting grid video"):
            grid = create_grid_layout(frames_dict, frame_idx, rows, cols, padding)
            grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
            out.write(grid_bgr)
        
        out.release()
        print(f"✓ Grid video saved to {output_path}")
    
    @staticmethod
    def export_frames_as_images(
        frames: List[np.ndarray],
        output_dir: str,
        prefix: str = "frame"
    ):
        """Export frames as individual PNG images."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for idx, frame in enumerate(tqdm(frames, desc="Exporting frames")):
            output_path = output_dir / f"{prefix}_{idx:06d}.png"
            cv2.imwrite(str(output_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        
        print(f"✓ {len(frames)} frames saved to {output_dir}")


class VisualizationTools:
    """Tools for creating analysis visualizations."""
    
    @staticmethod
    def plot_training_curves(
        metrics: Dict[str, List[float]],
        output_path: str
    ):
        """Plot training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        metrics_to_plot = [
            ('policy_loss', 'Policy Loss'),
            ('value_loss', 'Value Loss'),
            ('entropy', 'Entropy'),
            ('reward', 'Reward')
        ]
        
        for ax, (key, title) in zip(axes.flat, metrics_to_plot):
            if key in metrics:
                ax.plot(metrics[key])
                ax.set_title(title)
                ax.set_xlabel('Update')
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training curves saved to {output_path}")
    
    @staticmethod
    def plot_constraint_satisfaction(
        evaluation_results: Dict[str, float],
        output_path: str
    ):
        """Plot constraint satisfaction metrics."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics = list(evaluation_results.keys())
        values = list(evaluation_results.values())
        
        colors = sns.color_palette("husl", len(metrics))
        bars = ax.bar(metrics, values, color=colors)
        
        ax.set_ylabel('Error / Score')
        ax.set_title('Constraint Satisfaction Evaluation')
        ax.grid(True, axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2.,
                height,
                f'{value:.4f}',
                ha='center',
                va='bottom'
            )
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Constraint plot saved to {output_path}")
    
    @staticmethod
    def create_color_evolution_plot(
        frames: List[np.ndarray],
        output_path: str,
        sample_interval: int = 10
    ):
        """Plot evolution of average RGB values over time."""
        sampled_frames = frames[::sample_interval]
        
        r_means = [frame[:, :, 0].mean() for frame in sampled_frames]
        g_means = [frame[:, :, 1].mean() for frame in sampled_frames]
        b_means = [frame[:, :, 2].mean() for frame in sampled_frames]
        
        fig, ax = plt.subplots(figsize=(12, 4))
        
        x = np.arange(len(sampled_frames))
        ax.plot(x, r_means, label='Red', color='red', alpha=0.7)
        ax.plot(x, g_means, label='Green', color='green', alpha=0.7)
        ax.plot(x, b_means, label='Blue', color='blue', alpha=0.7)
        
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Mean Channel Value')
        ax.set_title('Color Evolution Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Color evolution plot saved to {output_path}")

def _build_models(model_config: Dict[str, Any], num_countries: int):
    actor_type = model_config['actor']['type']
    if actor_type == 'PixelActor':
        actor = PixelActor(hidden_dim=model_config['actor']['hidden_dim'])
    elif actor_type == 'FactorizedPixelActor':
        actor = FactorizedPixelActor(hidden_dim=model_config['actor']['hidden_dim'])
    else:
        raise ValueError(f"Unknown actor type: {actor_type}")
    
    critic_type = model_config['critic']['type']
    if critic_type == 'GlobalCritic':
        critic = GlobalCritic(hidden_dim=model_config['critic']['hidden_dim'])
    elif critic_type == 'LightweightCritic':
        critic = LightweightCritic(hidden_dim=model_config['critic']['hidden_dim'])
    elif critic_type == 'MultiScaleCritic':
        critic = MultiScaleCritic(hidden_dim=model_config['critic']['hidden_dim'])
    else:
        raise ValueError(f"Unknown critic type: {critic_type}")
    
    embeddings = EmbeddingLayer(
        num_countries=num_countries,
        num_indicators=model_config['embeddings'].get('num_indicators', 8),
        country_embed_dim=model_config['embeddings']['country_embed_dim'],
        indicator_embed_dim=model_config['embeddings']['indicator_embed_dim']
    )
    return actor, critic, embeddings


def _attach_embeddings_to_data_module(data_module: DataModule, embeddings: EmbeddingLayer, device: torch.device):
    num_countries = data_module.num_countries
    embeddings = embeddings.to(device)
    country_ids = torch.arange(num_countries, device=device)
    indicator_ids = torch.zeros(num_countries, dtype=torch.long, device=device)
    
    with torch.no_grad():
        country_embeds, indicator_embeds = embeddings(country_ids, indicator_ids)
    
    country_embeddings = {
        country: country_embeds[idx].cpu().numpy()
        for idx, country in enumerate(data_module.country_codes)
    }
    indicator_embedding = indicator_embeds[0].cpu().numpy()
    data_module.attach_embeddings(country_embeddings, indicator_embedding)


def _build_env_config(env_dict: Dict[str, Any]) -> EnvConfig:
    return EnvConfig(
        grid_size=env_dict['grid_size'],
        action_delta=env_dict['action_delta'],
        micro_steps_per_macro=env_dict['micro_steps_per_macro'],
        neighborhood_size=env_dict['neighborhood_size'],
        brightness_sum_weight=env_dict['constraints']['brightness_sum']['weight'],
        centroid_weight=env_dict['constraints']['centroids']['weight'],
        spatial_smooth_weight=env_dict['constraints']['smoothness']['spatial_weight'],
        temporal_smooth_weight=env_dict['constraints']['smoothness']['temporal_weight'],
        entropy_bonus=env_dict['constraints']['entropy_bonus'],
        n_clusters=env_dict['constraints']['centroids']['n_clusters'],
        cluster_method=env_dict['constraints']['centroids']['method'],
        target_sum_scale=env_dict['constraints']['brightness_sum']['scaling_constant']
    )


def _build_eval_envs(
    env_config_dict: Dict[str, Any],
    data_module: DataModule,
    max_envs: int
) -> List[HealthCAEnv]:
    env_config = _build_env_config(env_config_dict)
    envs: List[HealthCAEnv] = []
    for idx, country_code in enumerate(data_module.country_codes[:max_envs]):
        env = HealthCAEnv(
            config=env_config,
            time_series=data_module.time_series[country_code],
            country_id=idx,
            indicator_id=0,
            country_embedding=data_module.country_embeddings.get(country_code),
            indicator_embedding=data_module.indicator_embedding
        )
        envs.append(env)
    return envs


def _load_frames_from_dir(frames_dir: Path) -> List[np.ndarray]:
    frames = []
    for path in sorted(frames_dir.iterdir()):
        if path.suffix.lower() not in {'.png', '.jpg', '.jpeg'}:
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return frames


def _run_export_command(args):
    frames = _load_frames_from_dir(Path(args.frames_dir))
    if not frames:
        raise FileNotFoundError(f"No frames found in {args.frames_dir}")
    VideoExporter.export_single_country(frames, args.output, fps=args.fps)


def _run_evaluate_command(args):
    config = yaml.safe_load(Path(args.config).read_text())
    loader = HealthDataLoader(cache_dir=args.cache_dir)
    preprocessor = HealthDataPreprocessor()
    data_module = build_data_module(config, loader, preprocessor)
    
    actor, critic, embeddings = _build_models(config['model'], data_module.num_countries)
    
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    actor.to(device)
    critic.to(device)
    embeddings.to(device)
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    actor.load_state_dict(checkpoint['actor_state_dict'])
    if 'critic_state_dict' in checkpoint:
        critic.load_state_dict(checkpoint['critic_state_dict'])
    
    _attach_embeddings_to_data_module(data_module, embeddings, device)
    envs = _build_eval_envs(config['environment'], data_module, max_envs=args.countries)
    
    evaluator = ModelEvaluator(actor, critic, embeddings, device=device)
    metrics = evaluator.evaluate_constraint_satisfaction(envs, num_episodes=args.episodes)
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2))
    
    print("Constraint satisfaction metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Health CA MARL Utilities')
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    export_parser = subparsers.add_parser('export', help='Export frames to video')
    export_parser.add_argument('--frames_dir', required=True, help='Directory containing frames (PNG/JPG)')
    export_parser.add_argument('--output', required=True, help='Output video path')
    export_parser.add_argument('--fps', type=int, default=30, help='Frames per second')
    
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate checkpoint constraint metrics')
    eval_parser.add_argument('--checkpoint', required=True, help='Model checkpoint path')
    eval_parser.add_argument('--config', required=True, help='Task config YAML')
    eval_parser.add_argument('--output', required=True, help='Path to write metrics JSON')
    eval_parser.add_argument('--episodes', type=int, default=5, help='Episodes per environment')
    eval_parser.add_argument('--countries', type=int, default=1, help='Number of countries to evaluate')
    eval_parser.add_argument('--device', choices=['cpu', 'cuda'], help='Force evaluation device')
    eval_parser.add_argument('--cache-dir', default='./data/cache', help='Cache directory for data downloads')
    
    args = parser.parse_args()
    if args.command == 'export':
        _run_export_command(args)
    elif args.command == 'evaluate':
        _run_evaluate_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
