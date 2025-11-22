"""
Interactive visualization interface for trained Health CA MARL models.

Displays multi-country grid with synchronized playback of health indicator evolution.
"""

import streamlit as st
import torch
import numpy as np
import cv2
from pathlib import Path
import yaml
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from PIL import Image

from health_ca_marl.data.loaders import HealthDataLoader, HealthDataPreprocessor
from health_ca_marl.environment.health_ca_env import HealthCAEnv, EnvConfig
from health_ca_marl.models.actor import PixelActor, FactorizedPixelActor, EmbeddingLayer


class HealthCAVisualizer:
    """Handles model loading and frame generation."""
    
    def __init__(
        self,
        checkpoint_path: str,
        config_path: str,
        device: str = 'cpu'
    ):
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load models
        self.actor, self.embeddings = self._load_models()
        self.actor_batch_size = self.config.get('visualization', {}).get('actor_batch_size', 4096)
        
        # Load data
        self.data_loader = HealthDataLoader()
        self.preprocessor = HealthDataPreprocessor()
    
    def _load_models(self):
        """Load trained actor and embeddings."""
        # Create models based on config
        model_config = self.config['model']
        
        actor_type = model_config['actor']['type']
        if actor_type == 'PixelActor':
            actor = PixelActor(hidden_dim=model_config['actor']['hidden_dim'])
        else:
            actor = FactorizedPixelActor(hidden_dim=model_config['actor']['hidden_dim'])
        
        embeddings = EmbeddingLayer(
            num_countries=self.config['data']['num_countries'],
            num_indicators=1,
            country_embed_dim=model_config['embeddings']['country_embed_dim'],
            indicator_embed_dim=model_config['embeddings']['indicator_embed_dim']
        )
        
        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        actor.load_state_dict(checkpoint['actor_state_dict'])
        
        actor.to(self.device)
        embeddings.to(self.device)
        actor.eval()
        embeddings.eval()
        
        return actor, embeddings
    
    def generate_frames(
        self,
        country_code: str,
        country_id: int,
        time_series: np.ndarray
    ) -> List[np.ndarray]:
        """Generate all frames for a country's time series."""
        frames = []
        
        # Get embeddings
        with torch.no_grad():
            country_embeds, indicator_embeds = self.embeddings(
                torch.tensor([country_id]).to(self.device),
                torch.tensor([0]).to(self.device)
            )
            country_embed = country_embeds[0].cpu().numpy()
            indicator_embed = indicator_embeds[0].cpu().numpy()
        
        # Create environment
        env_config_dict = self.config['environment']
        env_config = EnvConfig(
            grid_size=env_config_dict['grid_size'],
            action_delta=env_config_dict['action_delta'],
            micro_steps_per_macro=env_config_dict['micro_steps_per_macro'],
            neighborhood_size=env_config_dict['neighborhood_size']
        )
        
        env = HealthCAEnv(
            config=env_config,
            time_series=time_series,
            country_id=country_id,
            indicator_id=0,
            country_embedding=country_embed,
            indicator_embedding=indicator_embed
        )
        
        # Generate frames by running episode
        env.reset()
        frames.append(env.render())
        
        done = False
        with torch.no_grad():
            while not done:
                action_dict = self._compute_actions(env)
                _, _, terminated, truncated, _ = env.step(action_dict)
                frames.append(env.render())
                done = terminated or truncated
        
        return frames
    
    def _compute_actions(self, env: HealthCAEnv) -> Dict[Tuple[int, int], int]:
        action_dict: Dict[Tuple[int, int], int] = {}
        positions = env.agent_positions
        
        for start in range(0, len(positions), self.actor_batch_size):
            batch_positions = positions[start:start + self.actor_batch_size]
            patches_np, global_feats_np = env.get_observation_batch(batch_positions)
            
            patches = torch.from_numpy(patches_np).float().permute(0, 3, 1, 2) / 255.0
            global_feats = torch.from_numpy(global_feats_np).float()
            patches = patches.to(self.device)
            global_feats = global_feats.to(self.device)
            
            actions, _, _ = self.actor.act(patches, global_feats, deterministic=True)
            for pos, action in zip(batch_positions, actions.cpu().numpy()):
                action_dict[(int(pos[0]), int(pos[1]))] = int(action)
        
        return action_dict


def create_grid_layout(
    frames_dict: Dict[str, List[np.ndarray]],
    frame_idx: int,
    rows: int,
    cols: int,
    padding: int = 5
) -> np.ndarray:
    """Create grid layout of multiple country frames."""
    country_codes = list(frames_dict.keys())[:rows * cols]
    
    if not country_codes:
        return np.zeros((224, 224, 3), dtype=np.uint8)
    
    # Get single frame size
    frame_size = frames_dict[country_codes[0]][0].shape[0]
    
    # Create grid canvas
    grid_height = rows * frame_size + (rows + 1) * padding
    grid_width = cols * frame_size + (cols + 1) * padding
    grid = np.ones((grid_height, grid_width, 3), dtype=np.uint8) * 20  # Dark background
    
    # Place frames
    for idx, country_code in enumerate(country_codes):
        row = idx // cols
        col = idx % cols
        
        y_start = row * (frame_size + padding) + padding
        x_start = col * (frame_size + padding) + padding
        
        # Get frame (with wrapping if needed)
        frames = frames_dict[country_code]
        frame = frames[min(frame_idx, len(frames) - 1)]
        
        grid[y_start:y_start+frame_size, x_start:x_start+frame_size] = frame
        
        # Add country label
        cv2.putText(
            grid,
            country_code,
            (x_start + 5, y_start + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )
    
    return grid


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Health CA MARL Visualization",
        page_icon="🌍",
        layout="wide"
    )
    
    st.title("🌍 Global Health Cellular Automata")
    st.markdown("Multi-agent visualization of health indicators through emergent dynamics")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # File uploads
    checkpoint_file = st.sidebar.file_uploader("Upload Model Checkpoint (.pt)", type=['pt'])
    config_file = st.sidebar.file_uploader("Upload Config (.yaml)", type=['yaml'])
    
    if checkpoint_file is None or config_file is None:
        st.info("👈 Please upload model checkpoint and configuration file to begin")
        return
    
    # Save uploaded files temporarily
    checkpoint_path = Path("/tmp/checkpoint.pt")
    config_path = Path("/tmp/config.yaml")
    
    with open(checkpoint_path, 'wb') as f:
        f.write(checkpoint_file.read())
    with open(config_path, 'wb') as f:
        f.write(config_file.read())
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    st.sidebar.success("✓ Files loaded")
    
    # Country selection
    st.sidebar.header("Country Selection")
    num_countries = st.sidebar.slider(
        "Number of countries to display",
        min_value=1,
        max_value=50,
        value=20
    )
    
    # Grid layout
    st.sidebar.header("Grid Layout")
    cols = st.sidebar.slider("Columns", min_value=1, max_value=10, value=5)
    rows = num_countries // cols + (1 if num_countries % cols else 0)
    
    # Playback controls
    st.sidebar.header("Playback")
    fps = st.sidebar.slider("FPS", min_value=1, max_value=60, value=30)
    loop = st.sidebar.checkbox("Loop", value=True)
    
    # Initialize visualizer
    if 'visualizer' not in st.session_state:
        with st.spinner("Loading model..."):
            st.session_state.visualizer = HealthCAVisualizer(
                checkpoint_path=str(checkpoint_path),
                config_path=str(config_path)
            )
        st.success("✓ Model loaded")
    
    visualizer = st.session_state.visualizer
    
    # Load data
    if 'frames_dict' not in st.session_state:
        with st.spinner("Generating frames..."):
            # Load indicator data
            data_config = config['data']
            df = visualizer.data_loader.load_indicator(
                indicator=data_config['indicator'],
                source=data_config['data_source'],
                start_year=data_config['time_range']['start_year'],
                end_year=data_config['time_range']['end_year']
            )
            
            df = visualizer.preprocessor.normalize_indicator(df)
            top_countries = visualizer.preprocessor.get_top_burden_countries(
                df, n=num_countries
            )
            
            # Generate frames for selected countries
            frames_dict = {}
            progress_bar = st.progress(0)
            
            for idx, country in enumerate(top_countries):
                time_series = visualizer.preprocessor.interpolate_time_series(
                    df, country, micro_steps=config['environment']['micro_steps_per_macro']
                )
                
                frames = visualizer.generate_frames(country, idx, time_series)
                frames_dict[country] = frames
                
                progress_bar.progress((idx + 1) / len(top_countries))
            
            st.session_state.frames_dict = frames_dict
            st.session_state.max_frames = max(len(f) for f in frames_dict.values())
        
        st.success(f"✓ Generated frames for {len(frames_dict)} countries")
    
    frames_dict = st.session_state.frames_dict
    max_frames = st.session_state.max_frames
    
    # Playback slider
    st.subheader("Timeline")
    frame_idx = st.slider(
        "Frame",
        min_value=0,
        max_value=max_frames - 1,
        value=0
    )
    
    # Display grid
    st.subheader("Multi-Country Visualization")
    
    grid_image = create_grid_layout(
        frames_dict,
        frame_idx,
        rows=rows,
        cols=cols,
        padding=5
    )
    
    st.image(grid_image, use_column_width=True, clamp=True, channels="RGB")
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Countries", len(frames_dict))
    col2.metric("Total Frames", max_frames)
    col3.metric("Current Frame", frame_idx + 1)
    
    # Auto-play button
    if st.sidebar.button("▶ Play Animation"):
        placeholder = st.empty()
        
        for i in range(max_frames):
            grid = create_grid_layout(frames_dict, i, rows, cols)
            placeholder.image(grid, use_column_width=True, clamp=True, channels="RGB")
            
            if loop and i == max_frames - 1:
                i = 0


if __name__ == "__main__":
    main()
