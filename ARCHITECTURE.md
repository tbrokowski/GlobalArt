# Architecture Documentation

## System Overview

The Health CA MARL system is a complex multi-agent reinforcement learning framework where 50,176 pixel agents (in a 224×224 grid) collectively learn to visualize global health indicators through emergent dynamics constrained by mathematical relationships.

## Core Components

### 1. Data Layer (`data/`)

**Purpose**: Fetch, cache, and preprocess health indicator time series from multiple sources.

**Key Classes**:
- `HealthDataLoader`: Unified interface for WHO GHO, World Bank, and OWID APIs
- `HealthDataPreprocessor`: Normalization, interpolation, and country selection

**Data Flow**:
```
API Request → JSON/CSV Response → DataFrame → Normalization → 
Interpolation (macro → micro steps) → NumPy time series array
```

**Example Time Series Shape**: `(31 years × 50 micro_steps,) = (1,550,)` values ∈ [0,1]

---

### 2. Environment (`environment/`)

**Purpose**: Implement the multi-agent grid environment with global constraints.

**HealthCAEnv** inherits from `gym.Env` and implements:

**State Space**:
- Grid: `(224, 224, 3)` RGB image ∈ [0, 255]
- Per-agent observation:
  - Local patch: `(5, 5, 3)` neighborhood
  - Global features: `[current_target, next_target, step_fraction, country_embed[32], indicator_embed[16]]`

**Action Space**:
- Discrete(27): All combinations of `{-10, 0, +10}` for each RGB channel
- Alternative: Factorized 3 × Discrete(3) for independent channel control

**Reward Function**:
```python
r_total = λ_sum · r_brightness_sum +
          λ_centroid · r_centroid +
          λ_spatial · r_spatial_smooth +
          λ_temporal · r_temporal_smooth
```

Where:
- `r_brightness_sum = -|sum(grid) - target_sum|`
- `r_centroid = -mean_distance(cluster_centroids, target_centroids)`
- `r_spatial_smooth = -mean_neighbor_difference`
- `r_temporal_smooth = -|grid_t - grid_{t-1}|`

**Temporal Structure**:
- Macro-steps (months/years): Target value transitions
- Micro-steps (0.5s timesteps): 50 steps to transition smoothly
- Interpolation: `target_t,k = (1-α_k)·target_t + α_k·target_{t+1}` where `α_k = k/50`

---

### 3. Models (`models/`)

#### Actor Network (`PixelActor`)

**Architecture**:
```
Local Patch (5×5×3) → Conv2d(3→32) → Conv2d(32→64) → Conv2d(64→64) → Flatten
                      ↓
Global Features (51) → Linear(51→64) → Linear(64→64)
                      ↓
Combined → Linear(combined→128) → Linear(128→128) → Linear(128→27) → Action Logits
```

**Weight Sharing**: All 50,176 agents share the same network parameters (like ConvNet weight sharing).

**Memory**: ~2M parameters for standard architecture.

#### Critic Network (`LightweightCritic`)

**Architecture**:
```
Full Grid (224×224×3) → Downsample(32×32) → Conv2d → Conv2d → Conv2d → Flatten
                        ↓
Global Features (51) → Linear → Flatten
                        ↓
Combined → Linear → Value Scalar
```

**Centralized**: Sees the full grid state, not just local patches.

#### Embeddings (`EmbeddingLayer`)

**Learnable Lookup Tables**:
- Country embeddings: `(num_countries, 32)`
- Indicator embeddings: `(num_indicators, 16)`

**Purpose**: Allow policy to condition behavior on country/indicator identity.

---

### 4. Training (`training/`)

#### MAPPO Algorithm

**Multi-Agent PPO** with:
- **Centralized Critic**: Estimates value function from global state
- **Decentralized Actors**: Each agent makes decisions based on local observation
- **Parameter Sharing**: All actors use same network (essential for 50K agents)

**Training Loop**:
```
for update in range(num_updates):
    # 1. Collect rollouts
    for country in sample_countries():
        for t in range(rollout_length):
            actions = actor.sample(local_obs, global_context)
            obs', reward, done = env.step(actions)
            buffer.store(obs, actions, reward, value)
    
    # 2. Compute advantages (GAE)
    buffer.compute_gae(gamma=0.99, lambda=0.95)
    
    # 3. Update networks
    for epoch in range(4):
        for batch in buffer.mini_batches():
            # PPO clipped objective
            ratio = π_new(a|s) / π_old(a|s)
            L_CLIP = min(ratio·A, clip(ratio, 1±ε)·A)
            
            # Value loss
            L_VF = (V(s) - V_target)²
            
            # Entropy bonus
            H = -Σ π(a|s) log π(a|s)
            
            # Combined loss
            L = -L_CLIP + c₁·L_VF - c₂·H
```

**Hyperparameters**:
- Clip ratio: 0.2
- Learning rate: 3e-4
- GAE λ: 0.95
- Discount γ: 0.99
- Epochs per update: 4
- Mini-batches: 4

**Agent Sampling**: Sample 1,024 agents per update (from 50K) to make training tractable.

---

### 5. Visualization (`visualization/`)

#### Streamlit Interface

**Features**:
- Multi-country grid display (e.g., 5×10 = 50 countries)
- Synchronized playback across all countries
- Timeline scrubbing
- Metric overlays showing actual indicator values
- Export to video

**Rendering Pipeline**:
```
Checkpoint + Config → Load Models → For each country:
    Reset env → While not done:
        Get obs → Sample action → Step env → Capture frame
    Store frames
Grid Layout → Combine frames → Display/Export
```

---

## Mathematical Foundations

### Constraint Satisfaction

The system must satisfy multiple simultaneous constraints:

**1. Global Brightness Sum**:
```
S = Σᵢⱼ Σ_c ∈ {R,G,B} I[i,j,c]
S* = normalize(indicator_value) × scaling_constant
Error = |S - S*|
```

**2. Centroid Constraint**:
```
For k clusters:
  μₖ = mean color of cluster k
  μₖ* = target_color_palette(indicator_value)[k]
  Error = Σₖ ||μₖ - μₖ*||₂
```

**3. Spatial Smoothness**:
```
Error = Σᵢⱼ Σ_{(u,v)∈N(i,j)} ||I[i,j] - I[u,v]||₁
```

**4. Temporal Smoothness**:
```
Error = Σᵢⱼ ||I_t[i,j] - I_{t-1}[i,j]||₁
```

### Emergent Dynamics

With local action bounds (±10 per channel per step), agents must coordinate to achieve global constraints. This creates CA-like emergent patterns:

- **Wave propagation**: Color changes spread across the grid
- **Synchronization**: Agents near each other align their colors (smoothness reward)
- **Global coherence**: Distributed agents collectively track target sum

---

## Training Considerations

### Computational Requirements

**Memory**:
- Models: ~4-6M parameters → ~24MB
- Buffer: `num_agents × rollout_length × obs_size` → ~1-2GB
- Environment states: ~100MB per environment

**GPU Utilization**:
- Forward pass: 50K agents → batch into 1K-2K for efficiency
- Conv operations parallelize well on GPU
- Critic on full images benefits from GPU

**Training Time**:
- 10K updates × ~2 seconds/update = ~5-6 hours on V100

### Hyperparameter Sensitivity

**Critical Parameters**:
1. `brightness_sum_weight`: Controls adherence to target metric encoding
2. `centroid_weight`: Affects color palette diversity
3. `smoothness_weights`: Balance between fluid motion and responsiveness
4. `action_delta`: Larger = faster transitions but noisier
5. `micro_steps_per_macro`: More steps = smoother but slower convergence

### Multi-Country Training Benefits

Training across 50 countries with diverse time series:
- Prevents overfitting to single country's dynamics
- Learns generalizable CA update rules
- Embeddings allow country-specific behavior while sharing core dynamics

---

## Extensions & Future Work

### Potential Enhancements

1. **Hierarchical Agents**:
   - Macro-agents control regions
   - Micro-agents control individual pixels
   - Reduces action space, speeds training

2. **Attention Mechanisms**:
   - Self-attention over pixel neighborhoods
   - Learn which regions to coordinate with

3. **Differentiable CA**:
   - Replace discrete actions with continuous updates
   - Use Neural CA (Mordvintsev et al., 2020) style
   - Potentially faster training with gradient flow

4. **Multi-Indicator Fusion**:
   - Visualize TB + HIV + mortality simultaneously
   - Different constraints per indicator
   - Learn composite representations

5. **Interactive Interventions**:
   - User draws on grid → agents respond
   - "What-if" scenarios for health policy

---

## Performance Metrics

### Training Metrics
- Policy loss (should decrease)
- Value loss (should decrease)
- Entropy (should remain > 0 for exploration)
- Constraint satisfaction errors (should decrease)

### Evaluation Metrics
- **Constraint fidelity**: How closely does the grid match target values?
- **Visual quality**: Smoothness, diversity, aesthetic appeal
- **Temporal coherence**: Frame-to-frame consistency
- **Cross-country generalization**: Performance on held-out countries

---

## Troubleshooting

### Common Issues

**Problem**: Training diverges, rewards become NaN
- **Solution**: Reduce learning rate, check reward scaling, verify gradient clipping

**Problem**: Agents converge to static patterns
- **Solution**: Increase entropy bonus, add diversity reward, check action bounds

**Problem**: Grid flickers/noisy
- **Solution**: Increase smoothness weights, reduce action delta, more micro-steps

**Problem**: Brightness sum constraint not satisfied
- **Solution**: Increase brightness_sum_weight, check scaling_constant, verify normalization

**Problem**: OOM errors
- **Solution**: Reduce num_agents_sample, use LightweightCritic, smaller batch sizes

---

## References

**Multi-Agent RL**:
- MAPPO: Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games" (2022)
- Parameter sharing: Gupta et al., "Cooperative Multi-Agent Control Using Deep RL" (2017)

**Cellular Automata**:
- Neural CA: Mordvintsev et al., "Growing Neural Cellular Automata" (2020)
- Self-organizing systems: Grillner et al., "Biological Pattern Generation" (2005)

**Health Data**:
- WHO Global Health Observatory: https://www.who.int/data/gho
- World Bank WDI: https://data.worldbank.org
- Our World in Data: https://ourworldindata.org
