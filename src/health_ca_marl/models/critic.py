"""
Critic (value) network for centralized value estimation.

Takes global view of the image (downsampled) plus context features
to estimate expected return.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalCritic(nn.Module):
    """
    Centralized critic that sees the full image state.
    
    Uses convolutional encoder to process the 224×224 grid into
    a compact representation, then combines with global features
    for value estimation.
    """
    
    def __init__(
        self,
        image_size: int = 224,
        image_channels: int = 3,
        global_feature_dim: int = 51,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        self.image_size = image_size
        
        # Convolutional encoder for full image
        # Progressively downsample: 224 -> 112 -> 56 -> 28 -> 14 -> 7
        self.image_encoder = nn.Sequential(
            # 224 -> 112
            nn.Conv2d(image_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.GroupNorm(4, 32),
            
            # 112 -> 56
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.GroupNorm(8, 64),
            
            # 56 -> 28
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.GroupNorm(16, 128),
            
            # 28 -> 14
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.GroupNorm(32, 256),
            
            # 14 -> 7
            nn.Conv2d(256, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.GroupNorm(32, 256),
        )
        
        # Flatten conv output: 256 * 7 * 7 = 12,544
        conv_output_dim = 256 * 7 * 7
        
        # Global feature processing
        self.global_fc = nn.Sequential(
            nn.Linear(global_feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        # Combined value head
        combined_dim = conv_output_dim + 128
        self.value_head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(
        self,
        images: torch.Tensor,
        global_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            images: (B, C, H, W) full grid images
            global_features: (B, D) global context features
            
        Returns:
            values: (B, 1) estimated state values
        """
        # Encode image
        image_features = self.image_encoder(images)  # (B, 256, 7, 7)
        image_features = image_features.flatten(1)  # (B, 12544)
        
        # Process global features
        global_embed = self.global_fc(global_features)  # (B, 128)
        
        # Combine and predict value
        combined = torch.cat([image_features, global_embed], dim=1)
        values = self.value_head(combined)  # (B, 1)
        
        return values


class LightweightCritic(nn.Module):
    """
    More efficient critic using aggressive downsampling.
    
    Suitable for faster training when compute is limited.
    """
    
    def __init__(
        self,
        image_size: int = 224,
        image_channels: int = 3,
        global_feature_dim: int = 51,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        # Downsample image to 32×32 before processing
        self.downsample = nn.AdaptiveAvgPool2d((32, 32))
        
        # Lightweight conv encoder
        self.image_encoder = nn.Sequential(
            nn.Conv2d(image_channels, 64, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # 8 -> 4
            nn.ReLU(),
        )
        
        conv_output_dim = 256 * 4 * 4
        
        self.global_fc = nn.Sequential(
            nn.Linear(global_feature_dim, 64),
            nn.ReLU()
        )
        
        combined_dim = conv_output_dim + 64
        self.value_head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(
        self,
        images: torch.Tensor,
        global_features: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass with downsampled images."""
        # Downsample
        images_small = self.downsample(images)  # (B, C, 32, 32)
        
        # Encode
        image_features = self.image_encoder(images_small).flatten(1)
        global_embed = self.global_fc(global_features)
        
        # Combine and predict
        combined = torch.cat([image_features, global_embed], dim=1)
        values = self.value_head(combined)
        
        return values


class MultiScaleCritic(nn.Module):
    """
    Critic with multi-scale image understanding.
    
    Processes image at multiple resolutions to capture both
    local details and global structure.
    """
    
    def __init__(
        self,
        image_size: int = 224,
        image_channels: int = 3,
        global_feature_dim: int = 51,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        # Three scales: 224, 112, 56
        self.downsample_half = nn.AdaptiveAvgPool2d((112, 112))
        self.downsample_quarter = nn.AdaptiveAvgPool2d((56, 56))
        
        # Separate encoders for each scale
        self.encoder_full = self._make_encoder(image_channels, output_channels=64)
        self.encoder_half = self._make_encoder(image_channels, output_channels=64)
        self.encoder_quarter = self._make_encoder(image_channels, output_channels=64)
        
        # Each encoder outputs 64 channels at different spatial resolutions
        # Full: (64, 28, 28), Half: (64, 14, 14), Quarter: (64, 7, 7)
        # Flatten and concatenate
        multi_scale_dim = 64 * (28*28 + 14*14 + 7*7)
        
        self.global_fc = nn.Sequential(
            nn.Linear(global_feature_dim, 128),
            nn.ReLU()
        )
        
        combined_dim = multi_scale_dim + 128
        self.value_head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def _make_encoder(self, input_channels: int, output_channels: int):
        """Create a simple encoder that downsamples by 8x."""
        return nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, output_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU()
        )
    
    def forward(
        self,
        images: torch.Tensor,
        global_features: torch.Tensor
    ) -> torch.Tensor:
        """Forward with multi-scale processing."""
        # Process at multiple scales
        feat_full = self.encoder_full(images).flatten(1)
        feat_half = self.encoder_half(self.downsample_half(images)).flatten(1)
        feat_quarter = self.encoder_quarter(self.downsample_quarter(images)).flatten(1)
        
        # Concatenate multi-scale features
        multi_scale_features = torch.cat([feat_full, feat_half, feat_quarter], dim=1)
        
        # Process global features
        global_embed = self.global_fc(global_features)
        
        # Combine and predict
        combined = torch.cat([multi_scale_features, global_embed], dim=1)
        values = self.value_head(combined)
        
        return values


# Test code
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    batch_size = 4
    images = torch.randn(batch_size, 3, 224, 224).to(device)
    global_features = torch.randn(batch_size, 51).to(device)
    
    print("Testing critics...")
    print(f"Device: {device}")
    
    # Test GlobalCritic
    critic_global = GlobalCritic().to(device)
    values = critic_global(images, global_features)
    print(f"\nGlobalCritic:")
    print(f"  Input: {images.shape}, {global_features.shape}")
    print(f"  Output: {values.shape}")
    print(f"  Parameters: {sum(p.numel() for p in critic_global.parameters()):,}")
    
    # Test LightweightCritic
    critic_light = LightweightCritic().to(device)
    values_light = critic_light(images, global_features)
    print(f"\nLightweightCritic:")
    print(f"  Output: {values_light.shape}")
    print(f"  Parameters: {sum(p.numel() for p in critic_light.parameters()):,}")
    
    # Test MultiScaleCritic
    critic_multi = MultiScaleCritic().to(device)
    values_multi = critic_multi(images, global_features)
    print(f"\nMultiScaleCritic:")
    print(f"  Output: {values_multi.shape}")
    print(f"  Parameters: {sum(p.numel() for p in critic_multi.parameters()):,}")
    
    print("\n✓ All critic models working!")
