"""
Actor (policy) network for multi-agent pixel control.

Shared convolutional architecture that processes local neighborhoods
and global context to output action distributions for each pixel agent.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class PixelActor(nn.Module):
    """
    Shared convolutional policy network for all pixel agents.
    
    Takes local patch and global features, outputs action logits.
    """
    
    def __init__(
        self,
        patch_size: int = 5,
        patch_channels: int = 3,
        global_feature_dim: int = 51,  # 3 + 32 + 16
        hidden_dim: int = 128,
        num_actions: int = 27
    ):
        super().__init__()
        
        self.patch_size = patch_size
        self.patch_channels = patch_channels
        self.global_feature_dim = global_feature_dim
        
        # Convolutional layers for local patch processing
        self.conv_layers = nn.Sequential(
            nn.Conv2d(patch_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # Calculate flattened conv output size
        conv_output_size = 64 * patch_size * patch_size
        
        # Global feature processing
        self.global_fc = nn.Sequential(
            nn.Linear(global_feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        
        # Combined processing
        combined_dim = conv_output_size + 64
        self.combined_fc = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Action head
        self.action_head = nn.Linear(hidden_dim, num_actions)
        
    def forward(
        self,
        local_patches: torch.Tensor,
        global_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            local_patches: (B, C, H, W) local neighborhood patches
            global_features: (B, D) global context features
            
        Returns:
            action_logits: (B, num_actions)
        """
        # Process local patch
        conv_features = self.conv_layers(local_patches)  # (B, 64, H, W)
        conv_features = conv_features.flatten(1)  # (B, 64*H*W)
        
        # Process global features
        global_embed = self.global_fc(global_features)  # (B, 64)
        
        # Combine
        combined = torch.cat([conv_features, global_embed], dim=1)
        combined_features = self.combined_fc(combined)  # (B, hidden_dim)
        
        # Action logits
        action_logits = self.action_head(combined_features)  # (B, num_actions)
        
        return action_logits
    
    def get_action_distribution(
        self,
        local_patches: torch.Tensor,
        global_features: torch.Tensor
    ) -> torch.distributions.Categorical:
        """Get action distribution for sampling or evaluation."""
        logits = self.forward(local_patches, global_features)
        return torch.distributions.Categorical(logits=logits)
    
    def act(
        self,
        local_patches: torch.Tensor,
        global_features: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample actions and compute log probabilities.
        
        Returns:
            actions: (B,) sampled actions
            log_probs: (B,) log probabilities of actions
            entropy: (B,) entropy of action distribution
        """
        dist = self.get_action_distribution(local_patches, global_features)
        
        if deterministic:
            actions = dist.probs.argmax(dim=-1)
        else:
            actions = dist.sample()
        
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        
        return actions, log_probs, entropy


class FactorizedPixelActor(nn.Module):
    """
    Alternative factorized policy: separate heads for R, G, B channels.
    
    Can be more efficient and allow independent channel control.
    """
    
    def __init__(
        self,
        patch_size: int = 5,
        patch_channels: int = 3,
        global_feature_dim: int = 51,
        hidden_dim: int = 128,
        num_actions_per_channel: int = 3  # {-10, 0, +10}
    ):
        super().__init__()
        
        self.patch_size = patch_size
        self.num_actions_per_channel = num_actions_per_channel
        
        # Shared feature extraction
        self.conv_layers = nn.Sequential(
            nn.Conv2d(patch_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        conv_output_size = 64 * patch_size * patch_size
        
        self.global_fc = nn.Sequential(
            nn.Linear(global_feature_dim, 64),
            nn.ReLU()
        )
        
        combined_dim = conv_output_size + 64
        self.shared_fc = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Separate heads for each channel
        self.head_r = nn.Linear(hidden_dim, num_actions_per_channel)
        self.head_g = nn.Linear(hidden_dim, num_actions_per_channel)
        self.head_b = nn.Linear(hidden_dim, num_actions_per_channel)
    
    def forward(
        self,
        local_patches: torch.Tensor,
        global_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Returns:
            (logits_r, logits_g, logits_b): Each (B, num_actions_per_channel)
        """
        # Shared processing
        conv_features = self.conv_layers(local_patches).flatten(1)
        global_embed = self.global_fc(global_features)
        combined = torch.cat([conv_features, global_embed], dim=1)
        shared_features = self.shared_fc(combined)
        
        # Channel-specific heads
        logits_r = self.head_r(shared_features)
        logits_g = self.head_g(shared_features)
        logits_b = self.head_b(shared_features)
        
        return logits_r, logits_g, logits_b
    
    def act(
        self,
        local_patches: torch.Tensor,
        global_features: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample actions independently for each channel.
        
        Returns:
            actions: (B, 3) actions for [R, G, B]
            log_probs: (B,) combined log probability
            entropy: (B,) combined entropy
        """
        logits_r, logits_g, logits_b = self.forward(local_patches, global_features)
        
        dist_r = torch.distributions.Categorical(logits=logits_r)
        dist_g = torch.distributions.Categorical(logits=logits_g)
        dist_b = torch.distributions.Categorical(logits=logits_b)
        
        if deterministic:
            action_r = dist_r.probs.argmax(dim=-1)
            action_g = dist_g.probs.argmax(dim=-1)
            action_b = dist_b.probs.argmax(dim=-1)
        else:
            action_r = dist_r.sample()
            action_g = dist_g.sample()
            action_b = dist_b.sample()
        
        actions = torch.stack([action_r, action_g, action_b], dim=1)  # (B, 3)
        
        # Combined log prob (assuming independence)
        log_probs = dist_r.log_prob(action_r) + dist_g.log_prob(action_g) + dist_b.log_prob(action_b)
        
        # Combined entropy
        entropy = dist_r.entropy() + dist_g.entropy() + dist_b.entropy()
        
        return actions, log_probs, entropy


class EmbeddingLayer(nn.Module):
    """Learnable embeddings for countries and indicators."""
    
    def __init__(
        self,
        num_countries: int,
        num_indicators: int,
        country_embed_dim: int = 32,
        indicator_embed_dim: int = 16
    ):
        super().__init__()
        
        self.country_embedding = nn.Embedding(num_countries, country_embed_dim)
        self.indicator_embedding = nn.Embedding(num_indicators, indicator_embed_dim)
        
        # Initialize with normal distribution
        nn.init.normal_(self.country_embedding.weight, mean=0, std=0.1)
        nn.init.normal_(self.indicator_embedding.weight, mean=0, std=0.1)
    
    def forward(
        self,
        country_ids: torch.Tensor,
        indicator_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get embeddings.
        
        Args:
            country_ids: (B,) country indices
            indicator_ids: (B,) indicator indices
            
        Returns:
            country_embeds: (B, country_embed_dim)
            indicator_embeds: (B, indicator_embed_dim)
        """
        country_embeds = self.country_embedding(country_ids)
        indicator_embeds = self.indicator_embedding(indicator_ids)
        
        return country_embeds, indicator_embeds


# Test code
if __name__ == "__main__":
    # Test standard actor
    actor = PixelActor()
    
    batch_size = 256
    local_patches = torch.randn(batch_size, 3, 5, 5)  # RGB patches
    global_features = torch.randn(batch_size, 51)
    
    actions, log_probs, entropy = actor.act(local_patches, global_features)
    
    print(f"Actor output shapes:")
    print(f"  Actions: {actions.shape}")
    print(f"  Log probs: {log_probs.shape}")
    print(f"  Entropy: {entropy.shape}")
    
    # Test factorized actor
    factorized_actor = FactorizedPixelActor()
    actions_f, log_probs_f, entropy_f = factorized_actor.act(local_patches, global_features)
    
    print(f"\nFactorized actor output shapes:")
    print(f"  Actions: {actions_f.shape}")
    print(f"  Log probs: {log_probs_f.shape}")
    print(f"  Entropy: {entropy_f.shape}")
    
    # Test embeddings
    embeddings = EmbeddingLayer(num_countries=50, num_indicators=5)
    country_ids = torch.randint(0, 50, (batch_size,))
    indicator_ids = torch.randint(0, 5, (batch_size,))
    
    country_embeds, indicator_embeds = embeddings(country_ids, indicator_ids)
    print(f"\nEmbedding shapes:")
    print(f"  Country: {country_embeds.shape}")
    print(f"  Indicator: {indicator_embeds.shape}")
    
    print("\n✓ All model components working!")
