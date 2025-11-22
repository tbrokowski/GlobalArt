"""
Multi-Agent Proximal Policy Optimization (MAPPO) training algorithm.

Centralized critic, decentralized actors with shared parameters.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
from collections import deque
from pathlib import Path
import time
from tqdm import tqdm


@dataclass
class MAPPOConfig:
    """MAPPO hyperparameters."""
    # PPO parameters
    clip_ratio: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    
    # Training
    num_epochs: int = 4
    num_mini_batches: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    
    # Sampling
    num_agents_sample: int = 1024  # Sample subset of 50K agents per update
    rollout_length: int = 50  # Micro-steps per rollout
    
    # Logging
    log_interval: int = 10


class RolloutBuffer:
    """Buffer for storing rollout data with GAE computation."""
    
    def __init__(
        self,
        buffer_size: int,
        obs_patch_shape: Tuple[int, ...],
        obs_global_shape: Tuple[int, ...],
        device: torch.device
    ):
        self.buffer_size = buffer_size
        self.device = device
        self.ptr = 0
        self.full = False
        
        # Preallocate tensors
        self.patches = torch.zeros(
            (buffer_size, *obs_patch_shape),
            dtype=torch.float32,
            device=device
        )
        self.global_features = torch.zeros(
            (buffer_size, *obs_global_shape),
            dtype=torch.float32,
            device=device
        )
        self.actions = torch.zeros(buffer_size, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(buffer_size, dtype=torch.float32, device=device)
        self.rewards = torch.zeros(buffer_size, dtype=torch.float32, device=device)
        self.values = torch.zeros(buffer_size, dtype=torch.float32, device=device)
        self.dones = torch.zeros(buffer_size, dtype=torch.float32, device=device)
        self.state_indices = torch.zeros(buffer_size, dtype=torch.long, device=device)
        
        # Computed advantages and returns
        self.advantages = torch.zeros(buffer_size, dtype=torch.float32, device=device)
        self.returns = torch.zeros(buffer_size, dtype=torch.float32, device=device)
    
    def add(
        self,
        patch: torch.Tensor,
        global_feat: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        reward: float,
        value: torch.Tensor,
        done: bool,
        state_index: int
    ):
        """Add a transition."""
        self.patches[self.ptr] = patch
        self.global_features[self.ptr] = global_feat
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.dones[self.ptr] = float(done)
        self.state_indices[self.ptr] = state_index
        
        self.ptr = (self.ptr + 1) % self.buffer_size
        if self.ptr == 0:
            self.full = True
    
    def compute_gae(
        self,
        last_value: float,
        gamma: float,
        gae_lambda: float
    ):
        """Compute Generalized Advantage Estimation."""
        size = self.buffer_size if self.full else self.ptr
        
        advantages = torch.zeros(size, device=self.device)
        last_gae = 0
        
        for t in reversed(range(size)):
            if t == size - 1:
                next_value = last_value
                next_non_terminal = 0.0
            else:
                next_value = self.values[t + 1]
                next_non_terminal = 1.0 - self.dones[t + 1]
            
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            advantages[t] = last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        
        self.advantages[:size] = advantages
        self.returns[:size] = advantages + self.values[:size]
    
    def get(self) -> Dict[str, torch.Tensor]:
        """Get all data as dict."""
        size = self.buffer_size if self.full else self.ptr
        
        return {
            'patches': self.patches[:size],
            'global_features': self.global_features[:size],
            'actions': self.actions[:size],
            'log_probs': self.log_probs[:size],
            'advantages': self.advantages[:size],
            'returns': self.returns[:size],
            'values': self.values[:size],
            'state_indices': self.state_indices[:size]
        }
    
    def clear(self):
        """Reset buffer."""
        self.ptr = 0
        self.full = False


class MAPPOTrainer:
    """MAPPO training loop for health CA environment."""
    
    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        envs: List,  # List of HealthCAEnv instances
        config: MAPPOConfig,
        device: torch.device
    ):
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.envs = envs
        self.config = config
        self.device = device
        
        # Optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=config.learning_rate
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=config.learning_rate
        )
        
        # Buffer
        self.buffer = RolloutBuffer(
            buffer_size=config.num_agents_sample * config.rollout_length,
            obs_patch_shape=(3, 5, 5),
            obs_global_shape=(51,),
            device=device
        )
        
        # Logging
        self.episode_rewards = deque(maxlen=100)
        self.update_count = 0
        self.state_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
    
    def collect_rollouts(self) -> Dict[str, float]:
        """
        Collect rollouts from multiple environments.
        
        Samples subset of agents and steps through environments.
        """
        self.actor.eval()
        self.critic.eval()
        
        # Reset buffer/state cache
        self.buffer.clear()
        self.state_cache = []
        
        # Sample random environment
        env = np.random.choice(self.envs)
        _, _ = env.reset()
        
        # Convert full grid to tensors
        full_grid = env.render()
        
        total_reward = 0.0
        num_steps = 0
        
        with torch.no_grad():
            for step in tqdm(range(self.config.rollout_length), desc="Collecting rollouts", leave=False):
                # Sample subset of agents
                num_sample = min(self.config.num_agents_sample, env.num_agents)
                sampled_indices = np.random.choice(env.num_agents, size=num_sample, replace=False)
                sampled_positions = env.agent_positions[sampled_indices]
                
                # Prepare batch
                patches_np, global_feats_np = env.get_observation_batch(sampled_positions)
                patches = torch.from_numpy(patches_np).float().permute(0, 3, 1, 2) / 255.0
                global_feats = torch.from_numpy(global_feats_np).float()
                
                patches = patches.to(self.device)
                global_feats = global_feats.to(self.device)
                
                # Get actions
                actions, log_probs, _ = self.actor.act(patches, global_feats)
                
                # Get values (for full image)
                full_image = torch.from_numpy(full_grid).float().unsqueeze(0).permute(0, 3, 1, 2) / 255.0
                full_image = full_image.to(self.device)
                global_feat_for_critic = global_feats[0:1]  # Use first agent's global features
                values = self.critic(full_image, global_feat_for_critic)
                
                state_image = full_image.squeeze(0).detach().cpu()
                state_global = global_feat_for_critic.squeeze(0).detach().cpu()
                state_index = len(self.state_cache)
                self.state_cache.append((state_image, state_global))
                
                # Execute actions in environment
                action_dict = {
                    (int(pos[0]), int(pos[1])): act.item()
                    for pos, act in zip(sampled_positions, actions)
                }
                _, reward, terminated, truncated, info = env.step(action_dict)
                
                full_grid = env.render()
                total_reward += reward
                num_steps += 1
                
                # Store in buffer
                for i in range(len(sampled_positions)):
                    self.buffer.add(
                        patch=patches[i],
                        global_feat=global_feats[i],
                        action=actions[i],
                        log_prob=log_probs[i],
                        reward=reward,  # Global reward shared
                        value=values[0],
                        done=terminated,
                        state_index=state_index
                    )
                
                if terminated or truncated:
                    break
            
            # Compute last value for GAE
            full_image = torch.from_numpy(full_grid).float().unsqueeze(0).permute(0, 3, 1, 2) / 255.0
            full_image = full_image.to(self.device)
            last_value = self.critic(full_image, global_feat_for_critic)[0].item()
        
        # Compute advantages
        self.buffer.compute_gae(
            last_value=last_value,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda
        )
        
        metrics = {
            'total_reward': total_reward,
            'num_steps': num_steps,
            'mean_reward_per_step': total_reward / max(num_steps, 1)
        }
        
        return metrics
    
    def update(self) -> Dict[str, float]:
        """Update actor and critic networks."""
        self.actor.train()
        self.critic.train()
        
        # Get data from buffer
        data = self.buffer.get()
        if not self.state_cache:
            raise RuntimeError("State cache is empty. Did you call collect_rollouts before update?")
        state_images = torch.stack([img for img, _ in self.state_cache]).to(self.device)
        state_globals = torch.stack([g for _, g in self.state_cache]).to(self.device)
        
        # Normalize advantages
        advantages = data['advantages']
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Prepare dataset
        dataset_size = len(advantages)
        indices = np.arange(dataset_size)
        
        policy_losses = []
        value_losses = []
        entropy_losses = []
        
        for epoch in tqdm(range(self.config.num_epochs), desc="Training epochs", leave=False):
            # Shuffle indices
            np.random.shuffle(indices)
            
            # Mini-batch updates
            batch_size = max(1, dataset_size // self.config.num_mini_batches)
            
            for start_idx in range(0, dataset_size, batch_size):
                end_idx = min(start_idx + batch_size, dataset_size)
                batch_indices = indices[start_idx:end_idx]
                
                batch_patches = data['patches'][batch_indices]
                batch_global = data['global_features'][batch_indices]
                batch_actions = data['actions'][batch_indices]
                batch_old_log_probs = data['log_probs'][batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = data['returns'][batch_indices]
                batch_old_values = data['values'][batch_indices]
                
                # Actor update
                dist = self.actor.get_action_distribution(batch_patches, batch_global)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Critic update
                batch_state_indices = data['state_indices'][batch_indices]
                critic_inputs = state_images[batch_state_indices]
                critic_globals = state_globals[batch_state_indices]
                value_preds = self.critic(critic_inputs, critic_globals).squeeze(-1)
                value_loss = nn.functional.mse_loss(value_preds, batch_returns)
                
                # Combined loss
                loss = (
                    policy_loss +
                    self.config.value_loss_coef * value_loss -
                    self.config.entropy_coef * entropy
                )
                
                # Optimize
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                
                # Log
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy.item())
        
        self.update_count += 1
        self.state_cache = []
        
        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropy_losses)
        }
    
    def train(
        self,
        num_updates: int,
        checkpoint_interval: Optional[int] = None,
        checkpoint_dir: Optional[str] = None,
        callback: Optional[Callable[[int, Dict[str, float], Dict[str, float]], None]] = None
    ):
        """Main training loop."""
        print(f"Starting training for {num_updates} updates...")
        print(f"Device: {self.device}")
        print(f"Num environments: {len(self.envs)}")
        checkpoint_path = Path(checkpoint_dir) if checkpoint_dir else None
        
        for update in range(num_updates):
            start_time = time.time()
            
            # Collect rollouts
            rollout_metrics = self.collect_rollouts()
            
            # Update networks
            update_metrics = self.update()
            
            # Logging
            if update % self.config.log_interval == 0:
                elapsed = time.time() - start_time
                print(f"\nUpdate {update}/{num_updates}")
                print(f"  Time: {elapsed:.2f}s")
                print(f"  Reward: {rollout_metrics['total_reward']:.2f}")
                print(f"  Policy Loss: {update_metrics['policy_loss']:.4f}")
                print(f"  Value Loss: {update_metrics['value_loss']:.4f}")
                print(f"  Entropy: {update_metrics['entropy']:.4f}")
            
            if checkpoint_interval and checkpoint_path and (update + 1) % checkpoint_interval == 0:
                ckpt_file = checkpoint_path / f"update_{update + 1:05d}.pt"
                self.save_checkpoint(str(ckpt_file))
            
            if callback is not None:
                callback(update, rollout_metrics, update_metrics)
        
        print("\n✓ Training complete!")
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'update_count': self.update_count
        }, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.update_count = checkpoint['update_count']
        print(f"Checkpoint loaded from {path}")


# Test training setup
if __name__ == "__main__":
    from health_ca_marl.models.actor import PixelActor
    from health_ca_marl.models.critic import LightweightCritic
    from health_ca_marl.environment.health_ca_env import HealthCAEnv, EnvConfig
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dummy environment
    env_config = EnvConfig()
    time_series = np.random.rand(10)  # 10 time steps
    
    env = HealthCAEnv(
        config=env_config,
        time_series=time_series,
        country_id=0,
        indicator_id=0
    )
    
    # Create models
    actor = PixelActor()
    critic = LightweightCritic()
    
    # Create trainer
    mappo_config = MAPPOConfig()
    trainer = MAPPOTrainer(
        actor=actor,
        critic=critic,
        envs=[env],
        config=mappo_config,
        device=device
    )
    
    print("\n✓ MAPPO trainer initialized!")
    print(f"Actor parameters: {sum(p.numel() for p in actor.parameters()):,}")
    print(f"Critic parameters: {sum(p.numel() for p in critic.parameters()):,}")
