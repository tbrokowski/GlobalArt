# System Architecture Overview

## High-Level Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         HEALTH CA MARL SYSTEM                            │
└─────────────────────────────────────────────────────────────────────────┘

┌──────────────────────┐
│   DATA SOURCES       │
│  ─────────────────   │
│  • WHO GHO           │◄─────┐
│  • World Bank        │      │
│  • OWID              │      │  API Calls + Caching
└──────────────────────┘      │
           │                  │
           ▼                  │
┌──────────────────────┐      │
│   DATA LOADER        │──────┘
│  ─────────────────   │
│  • Fetch            │
│  • Normalize        │
│  • Interpolate      │
│  • Time series:     │
│    [1990...2020]    │
│    × 50 micro-steps │
└──────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      MULTI-AGENT ENVIRONMENT                             │
│  ───────────────────────────────────────────────────────────────────    │
│                                                                          │
│  Grid: 224 × 224 = 50,176 agents                                       │
│                                                                          │
│  ┌───┬───┬───┬───┐                                                      │
│  │ A │ A │ A │...│  Each agent controls 1 pixel RGB                    │
│  ├───┼───┼───┼───┤                                                      │
│  │ A │ A │ A │...│  Observation: 5×5 local patch + global context     │
│  ├───┼───┼───┼───┤                                                      │
│  │ A │ A │ A │...│  Action: Δ ∈ {-10, 0, +10} for each R,G,B         │
│  └───┴───┴───┴───┘                                                      │
│                                                                          │
│  Constraints (enforced via rewards):                                    │
│  • Brightness sum = f(target_metric)                                    │
│  • Cluster centroids = color_palette(target_metric)                    │
│  • Spatial smoothness (neighboring pixels similar)                      │
│  • Temporal smoothness (frame-to-frame continuity)                      │
└─────────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         POLICY NETWORK (ACTOR)                           │
│  ───────────────────────────────────────────────────────────────────    │
│                                                                          │
│  Input: Local Patch (5×5×3) + Global Features (51 dims)                │
│                                                                          │
│  ┌──────────┐      ┌──────────┐      ┌──────────┐                      │
│  │  Conv2D  │─────▶│  Conv2D  │─────▶│  Conv2D  │                      │
│  │  3→32    │      │  32→64   │      │  64→64   │                      │
│  └──────────┘      └──────────┘      └──────────┘                      │
│       │                                    │                            │
│       └────────────┬───────────────────────┘                            │
│                    ▼                                                     │
│            ┌───────────────┐                                            │
│            │ Combine with  │                                            │
│            │ Global Feats  │                                            │
│            └───────────────┘                                            │
│                    │                                                     │
│                    ▼                                                     │
│            ┌───────────────┐                                            │
│            │ Action Logits │                                            │
│            │   (27 dims)   │                                            │
│            └───────────────┘                                            │
│                                                                          │
│  Output: Action distribution over {-10,0,+10}³                          │
│                                                                          │
│  Parameters: ~2M (SHARED across all 50K agents)                         │
└─────────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        VALUE NETWORK (CRITIC)                            │
│  ───────────────────────────────────────────────────────────────────    │
│                                                                          │
│  Input: Full Grid (224×224×3) + Global Features                        │
│                                                                          │
│  ┌──────────────┐                                                       │
│  │  Downsample  │                                                       │
│  │  224 → 32    │                                                       │
│  └──────────────┘                                                       │
│         │                                                                │
│         ▼                                                                │
│  ┌──────────┐      ┌──────────┐      ┌──────────┐                      │
│  │  Conv2D  │─────▶│  Conv2D  │─────▶│  Conv2D  │                      │
│  └──────────┘      └──────────┘      └──────────┘                      │
│         │                                                                │
│         └────────────┬────────────────────────────┐                     │
│                      ▼                            │                     │
│              ┌───────────────┐                    │                     │
│              │ Combine with  │                    │                     │
│              │ Global Feats  │                    │                     │
│              └───────────────┘                    │                     │
│                      │                            │                     │
│                      ▼                            │                     │
│              ┌───────────────┐                    │                     │
│              │  Value Scalar │                    │                     │
│              └───────────────┘                    │                     │
│                                                                          │
│  Output: Expected return V(s)                                           │
│                                                                          │
│  Parameters: ~1-3M depending on architecture                            │
└─────────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       MAPPO TRAINING ALGORITHM                           │
│  ───────────────────────────────────────────────────────────────────    │
│                                                                          │
│  For each update:                                                       │
│                                                                          │
│    1. COLLECT ROLLOUTS                                                  │
│       • Sample random country                                           │
│       • Sample 1,024 agents (from 50K)                                 │
│       • Run 50 micro-steps                                             │
│       • Store (obs, action, reward, value)                             │
│                                                                          │
│    2. COMPUTE ADVANTAGES                                                │
│       • GAE with λ=0.95, γ=0.99                                        │
│       • Returns = advantages + values                                   │
│                                                                          │
│    3. UPDATE NETWORKS                                                   │
│       • 4 epochs, 4 mini-batches                                       │
│       • PPO clipped objective                                          │
│       • Value loss + entropy bonus                                     │
│       • Gradient clipping                                              │
│                                                                          │
│  Training time: ~5-6 hours for 10K updates (V100 GPU)                  │
└─────────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          VISUALIZATION UI                                │
│  ───────────────────────────────────────────────────────────────────    │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────┐    │
│  │                    Multi-Country Grid                          │    │
│  │  ┌───────┐  ┌───────┐  ┌───────┐  ┌───────┐  ┌───────┐      │    │
│  │  │Rwanda │  │Kenya  │  │Uganda │  │Zambia │  │...    │      │    │
│  │  │       │  │       │  │       │  │       │  │       │      │    │
│  │  │ [IMG] │  │ [IMG] │  │ [IMG] │  │ [IMG] │  │ [IMG] │      │    │
│  │  │       │  │       │  │       │  │       │  │       │      │    │
│  │  │ TB:82 │  │ TB:94 │  │ TB:71 │  │ TB:88 │  │ TB:.. │      │    │
│  │  └───────┘  └───────┘  └───────┘  └───────┘  └───────┘      │    │
│  │  ┌───────┐  ┌───────┐  ┌───────┐  ┌───────┐  ┌───────┐      │    │
│  │  │...    │  │...    │  │...    │  │...    │  │...    │      │    │
│  │  └───────┘  └───────┘  └───────┘  └───────┘  └───────┘      │    │
│  └────────────────────────────────────────────────────────────────┘    │
│                                                                          │
│  Timeline: [=============●==========================] 1990 ──▶ 2020    │
│                                                                          │
│  Controls: ▶ Play  ⏸ Pause  ⏮ Reset  💾 Export Video              │
└─────────────────────────────────────────────────────────────────────────┘

```

## Data Flow Through System

```
WHO/WB/OWID API
      ↓
Time Series [1990...2020] (normalized)
      ↓
Interpolation → [micro-step 0, 1, 2, ..., 1549]
      ↓
Environment Reset → Initial Grid (224×224×3)
      ↓
┌─────────────── Training Loop ───────────────┐
│                                              │
│  For t in [0...1549]:                       │
│                                              │
│    Observations → All agents                │
│         ↓                                    │
│    Actor Network → Actions                  │
│         ↓                                    │
│    Environment Step → New Grid              │
│         ↓                                    │
│    Compute Rewards (constraints)            │
│         ↓                                    │
│    Store in Buffer                          │
│         ↓                                    │
│    [Every 50 steps]                         │
│         ↓                                    │
│    Update Networks (MAPPO)                  │
│                                              │
└──────────────────────────────────────────────┘
      ↓
Trained Model (checkpoint.pt)
      ↓
Load in Visualization UI
      ↓
Generate Frames for Each Country
      ↓
Display Grid + Export Video
```

## Key Numbers

- **Agents**: 50,176 (224×224 grid)
- **Parameters**: ~2-3M (actor) + ~1-3M (critic)
- **Observations**: 5×5×3 patch + 51 global features
- **Actions**: 27 discrete (3³ combinations)
- **Training**: 10K updates ≈ 5-6 hours on V100
- **Countries**: 50 per task
- **Time Range**: 30 years (1990-2020) typical
- **Micro-steps**: 50 per macro-step
- **Total Timesteps**: 30 years × 50 = 1,500 steps

## Component Interactions

```
┌──────────┐         ┌──────────┐         ┌──────────┐
│  Data    │────────▶│   Env    │◄────────│  Models  │
│  Loader  │         │          │         │          │
└──────────┘         └──────────┘         └──────────┘
                           │                     │
                           │                     │
                           ▼                     ▼
                     ┌──────────┐         ┌──────────┐
                     │ Rollout  │────────▶│  MAPPO   │
                     │  Buffer  │         │ Trainer  │
                     └──────────┘         └──────────┘
                                                │
                                                ▼
                                          ┌──────────┐
                                          │   Save   │
                                          │ Checkpoint│
                                          └──────────┘
                                                │
                                                ▼
                                          ┌──────────┐
                                          │   UI     │
                                          │  (Viz)   │
                                          └──────────┘
```

## File to Component Mapping

| Component | File | Lines | Purpose |
|-----------|------|-------|---------|
| Data Loading | `src/health_ca_marl/data/loaders.py` | ~350 | Fetch & preprocess health data |
| Environment | `environment/health_ca_env.py` | ~400 | Multi-agent grid with constraints |
| Actor | `models/actor.py` | ~250 | Policy network (shared) |
| Critic | `models/critic.py` | ~200 | Value network (centralized) |
| Training | `training/mappo.py` | ~400 | MAPPO algorithm |
| Visualization | `visualization/interface.py` | ~300 | Streamlit UI |
| Experiment | `experiments/run_experiment.py` | ~250 | Main orchestrator |
| Utilities | `utils/tools.py` | ~350 | Eval & export tools |

**Total**: ~2,500 lines of core implementation

---

This architecture enables:
- ✅ Scalable multi-agent learning (50K agents)
- ✅ Real-world health data integration
- ✅ Emergent visual dynamics
- ✅ Constraint satisfaction
- ✅ Interactive visualization
