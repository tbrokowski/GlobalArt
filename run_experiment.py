"""
Main experiment runner for Health CA MARL training.

Orchestrates data loading, environment creation, model initialization,
and training loop based on configuration files.
"""

import os
import yaml
import torch
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional
import argparse
from datetime import datetime

from health_ca_marl.data.datamodule import DataModule, build_data_module
from health_ca_marl.data.loaders import HealthDataLoader, HealthDataPreprocessor
from health_ca_marl.environment.health_ca_env import HealthCAEnv, EnvConfig
from health_ca_marl.models.actor import PixelActor, FactorizedPixelActor, EmbeddingLayer
from health_ca_marl.models.critic import GlobalCritic, LightweightCritic, MultiScaleCritic
from health_ca_marl.training.mappo import MAPPOTrainer, MAPPOConfig


def validate_task_config(config: Dict[str, Any]) -> None:
    """Basic schema validation with friendly error messages."""
    errors = []
    
    required_sections = ['task_name', 'description', 'data', 'environment', 'model', 'training']
    for section in required_sections:
        if section not in config:
            errors.append(f"Missing top-level key: '{section}'")
    
    if 'data' in config:
        data = config['data']
        for key in ['indicator', 'data_source', 'num_countries', 'time_range', 'normalization', 'target_range']:
            if key not in data:
                errors.append(f"data.{key} is required")
        if isinstance(data.get('time_range'), dict):
            if 'start_year' not in data['time_range'] or 'end_year' not in data['time_range']:
                errors.append("data.time_range must include start_year and end_year")
            elif data['time_range']['start_year'] > data['time_range']['end_year']:
                errors.append("data.time_range.start_year must be <= end_year")
        if data.get('data_source') not in {'WHO_GHO', 'WORLD_BANK', 'OWID'}:
            errors.append("data.data_source must be one of WHO_GHO, WORLD_BANK, OWID")
        if not isinstance(data.get('num_countries'), int) or data.get('num_countries', 0) <= 0:
            errors.append("data.num_countries must be a positive integer")
        if not isinstance(data.get('target_range'), (list, tuple)) or len(data.get('target_range', [])) != 2:
            errors.append("data.target_range must be a 2-element list or tuple")
    
    if 'environment' in config:
        env = config['environment']
        for key in ['grid_size', 'action_delta', 'micro_steps_per_macro', 'neighborhood_size', 'constraints']:
            if key not in env:
                errors.append(f"environment.{key} is required")
        constraints = env.get('constraints', {})
        brightness = constraints.get('brightness_sum', {})
        centroids = constraints.get('centroids', {})
        smoothness = constraints.get('smoothness', {})
        if 'weight' not in brightness or 'scaling_constant' not in brightness:
            errors.append("environment.constraints.brightness_sum must specify weight and scaling_constant")
        for field in ['n_clusters', 'method', 'weight']:
            if field not in centroids:
                errors.append(f"environment.constraints.centroids must specify {field}")
        for field in ['spatial_weight', 'temporal_weight']:
            if field not in smoothness:
                errors.append(f"environment.constraints.smoothness must specify {field}")
    
    if 'model' in config:
        model = config['model']
        actor_type = model.get('actor', {}).get('type')
        critic_type = model.get('critic', {}).get('type')
        if actor_type not in {'PixelActor', 'FactorizedPixelActor'}:
            errors.append("model.actor.type must be PixelActor or FactorizedPixelActor")
        if critic_type not in {'GlobalCritic', 'LightweightCritic', 'MultiScaleCritic'}:
            errors.append("model.critic.type must be GlobalCritic, LightweightCritic, or MultiScaleCritic")
    
    if 'training' in config:
        training = config['training']
        for key in ['num_updates', 'learning_rate', 'checkpoint_dir', 'num_agents_sample', 'rollout_length']:
            if key not in training:
                errors.append(f"training.{key} is required")
        if training.get('num_updates', 0) <= 0:
            errors.append("training.num_updates must be positive")
        if training.get('learning_rate', 0) <= 0:
            errors.append("training.learning_rate must be positive")
    
    if errors:
        error_text = "\n - ".join(errors)
        raise ValueError(f"Invalid task configuration:\n - {error_text}")


class ExperimentRunner:
    """Orchestrates full training pipeline."""
    
    def __init__(self, config_path: str):
        """Load configuration and initialize components."""
        print(f"Loading configuration from {config_path}")
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        validate_task_config(self.config)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create output directories
        self.checkpoint_dir = Path(self.config['training']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.data_loader = HealthDataLoader()
        self.preprocessor = HealthDataPreprocessor()
        self.data_module: Optional[DataModule] = None
        
    def load_data(self) -> DataModule:
        """Load and preprocess health indicator data."""
        print("\n" + "="*60)
        print("LOADING DATA")
        print("="*60)
        
        self.data_module = build_data_module(
            config=self.config,
            loader=self.data_loader,
            preprocessor=self.preprocessor
        )
        
        summary = self.data_module.summary()
        print(f"Loaded {len(self.data_module.raw_df)} records")
        print(f"Countries: {self.data_module.raw_df['country'].nunique()}")
        print(f"Year range: {summary['time_span']}")
        print(f"Selected top {self.data_module.num_countries} countries")
        print(f"Top 10: {self.data_module.country_codes[:10]}")
        print(f"Created interpolated time series for {self.data_module.num_countries} countries")
        return self.data_module
    
    def create_environments(
        self,
        data_module: DataModule
    ) -> List[HealthCAEnv]:
        """Create environment instances for each country."""
        print("\n" + "="*60)
        print("CREATING ENVIRONMENTS")
        print("="*60)
        
        data_module.require_embeddings()
        assert data_module.country_embeddings is not None
        assert data_module.indicator_embedding is not None
        
        env_config_dict = self.config['environment']
        env_config = EnvConfig(
            grid_size=env_config_dict['grid_size'],
            action_delta=env_config_dict['action_delta'],
            micro_steps_per_macro=env_config_dict['micro_steps_per_macro'],
            neighborhood_size=env_config_dict['neighborhood_size'],
            brightness_sum_weight=env_config_dict['constraints']['brightness_sum']['weight'],
            centroid_weight=env_config_dict['constraints']['centroids']['weight'],
            spatial_smooth_weight=env_config_dict['constraints']['smoothness']['spatial_weight'],
            temporal_smooth_weight=env_config_dict['constraints']['smoothness']['temporal_weight'],
            entropy_bonus=env_config_dict['constraints']['entropy_bonus'],
            n_clusters=env_config_dict['constraints']['centroids']['n_clusters'],
            cluster_method=env_config_dict['constraints']['centroids']['method'],
            target_sum_scale=env_config_dict['constraints']['brightness_sum']['scaling_constant']
        )
        
        envs = []
        for country_code in data_module.country_codes:
            env = HealthCAEnv(
                config=env_config,
                time_series=data_module.time_series[country_code],
                country_id=data_module.country_id_map[country_code],
                indicator_id=0,  # Single indicator for now
                country_embedding=data_module.country_embeddings.get(country_code),
                indicator_embedding=data_module.indicator_embedding
            )
            envs.append(env)
        
        print(f"Created {len(envs)} environments")
        return envs
    
    def create_models(
        self,
        num_countries: int,
        num_indicators: int = 1
    ) -> tuple:
        """Create actor, critic, and embedding models."""
        print("\n" + "="*60)
        print("CREATING MODELS")
        print("="*60)
        
        model_config = self.config['model']
        
        # Create embeddings
        embeddings = EmbeddingLayer(
            num_countries=num_countries,
            num_indicators=num_indicators,
            country_embed_dim=model_config['embeddings']['country_embed_dim'],
            indicator_embed_dim=model_config['embeddings']['indicator_embed_dim']
        )
        
        # Create actor
        actor_type = model_config['actor']['type']
        if actor_type == 'PixelActor':
            actor = PixelActor(
                hidden_dim=model_config['actor']['hidden_dim']
            )
        elif actor_type == 'FactorizedPixelActor':
            actor = FactorizedPixelActor(
                hidden_dim=model_config['actor']['hidden_dim']
            )
        else:
            raise ValueError(f"Unknown actor type: {actor_type}")
        
        # Create critic
        critic_type = model_config['critic']['type']
        if critic_type == 'GlobalCritic':
            critic = GlobalCritic(
                hidden_dim=model_config['critic']['hidden_dim']
            )
        elif critic_type == 'LightweightCritic':
            critic = LightweightCritic(
                hidden_dim=model_config['critic']['hidden_dim']
            )
        elif critic_type == 'MultiScaleCritic':
            critic = MultiScaleCritic(
                hidden_dim=model_config['critic']['hidden_dim']
            )
        else:
            raise ValueError(f"Unknown critic type: {critic_type}")
        
        print(f"Actor ({actor_type}): {sum(p.numel() for p in actor.parameters()):,} parameters")
        print(f"Critic ({critic_type}): {sum(p.numel() for p in critic.parameters()):,} parameters")
        print(f"Embeddings: {sum(p.numel() for p in embeddings.parameters()):,} parameters")
        
        return actor, critic, embeddings
    
    def train(self):
        """Run full training pipeline."""
        print("\n" + "="*60)
        print(f"EXPERIMENT: {self.config['task_name']}")
        print(f"Description: {self.config['description']}")
        print("="*60)
        
        # Load data
        data_module = self.load_data()
        
        # Create models
        num_countries = data_module.num_countries
        actor, critic, embeddings = self.create_models(num_countries)
        
        # Generate embeddings for countries (could be learned or from embeddings module)
        country_embeddings = {}
        country_ids = torch.arange(num_countries)
        indicator_ids = torch.zeros(num_countries, dtype=torch.long)
        
        with torch.no_grad():
            country_embeds, indicator_embeds = embeddings(country_ids, indicator_ids)
            for i, country_code in enumerate(data_module.country_codes):
                country_embeddings[country_code] = country_embeds[i].cpu().numpy()
            indicator_embedding = indicator_embeds[0].cpu().numpy()
        
        data_module.attach_embeddings(country_embeddings, indicator_embedding)
        
        # Create environments
        envs = self.create_environments(data_module)
        
        # Create MAPPO config
        training_config = self.config['training']
        mappo_config = MAPPOConfig(
            clip_ratio=training_config['clip_ratio'],
            value_loss_coef=training_config['value_loss_coef'],
            entropy_coef=training_config['entropy_coef'],
            max_grad_norm=training_config['max_grad_norm'],
            num_epochs=training_config['num_epochs'],
            num_mini_batches=training_config['num_mini_batches'],
            learning_rate=training_config['learning_rate'],
            gamma=training_config['gamma'],
            gae_lambda=training_config['gae_lambda'],
            num_agents_sample=training_config['num_agents_sample'],
            rollout_length=training_config['rollout_length'],
            log_interval=training_config['log_interval']
        )
        
        # Create trainer
        print("\n" + "="*60)
        print("INITIALIZING TRAINER")
        print("="*60)
        
        trainer = MAPPOTrainer(
            actor=actor,
            critic=critic,
            envs=envs,
            config=mappo_config,
            device=self.device
        )
        
        # Initialize wandb if configured
        wandb_run = None
        wandb_module = None
        if training_config.get('use_wandb', False):
            try:
                import wandb
                wandb_run = wandb.init(
                    project=training_config['wandb_project'],
                    name=training_config['wandb_run_name'],
                    config=self.config
                )
                wandb_module = wandb
                print("✓ WandB initialized")
            except ImportError:
                print("⚠ WandB not available, skipping")
        
        # Train
        print("\n" + "="*60)
        print("STARTING TRAINING")
        print("="*60)
        
        num_updates = training_config['num_updates']
        checkpoint_interval = training_config['checkpoint_interval']
        metrics_history: List[Dict[str, float]] = []
        
        def on_update(update_idx: int, rollout_metrics: Dict[str, float], update_metrics: Dict[str, float]):
            combined = {
                'update': update_idx,
                'reward/total': rollout_metrics['total_reward'],
                'reward/mean_per_step': rollout_metrics['mean_reward_per_step'],
                'loss/policy': update_metrics['policy_loss'],
                'loss/value': update_metrics['value_loss'],
                'entropy': update_metrics['entropy']
            }
            metrics_history.append(combined)
            if wandb_module is not None:
                wandb_module.log(combined)
        
        trainer.train(
            num_updates=num_updates,
            checkpoint_interval=checkpoint_interval,
            checkpoint_dir=str(self.checkpoint_dir),
            callback=on_update
        )
        
        # Save final checkpoint
        final_checkpoint = self.checkpoint_dir / f"final_checkpoint.pt"
        trainer.save_checkpoint(str(final_checkpoint))
        
        if wandb_run is not None:
            wandb_run.finish()
        
        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        print(f"Final checkpoint saved to: {final_checkpoint}")
        
        if metrics_history:
            final_metrics = metrics_history[-1]
            print(
                f"Final reward: {final_metrics['reward/total']:.2f} | "
                f"Policy Loss: {final_metrics['loss/policy']:.4f} | "
                f"Value Loss: {final_metrics['loss/value']:.4f}"
            )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train Health CA MARL model')
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to task configuration YAML file'
    )
    args = parser.parse_args()
    
    # Run experiment
    runner = ExperimentRunner(args.config)
    runner.train()


if __name__ == "__main__":
    main()
