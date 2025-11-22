# Global Health Cellular Automata MARL

A multi-agent reinforcement learning system where 50,176 pixel agents (224×224 grid) collectively learn to visualize global health indicators through emergent patterns and fluid dynamics.

## Overview

Each pixel is an independent agent controlling its RGB values. Collectively, they must:
- Encode health metrics (TB incidence, mortality rates, etc.) via **global constraints** (sum of RGB values)
- Transition smoothly between time periods (months/years) with **bounded local actions** (±10 per channel)
- Generate visually compelling patterns via **centroid clustering** and **smoothness rewards**
- Generalize across **50+ countries** with shared policy parameters

## Key Features

- **Multi-task MARL**: Single policy handles 50+ countries × multiple health indicators
- **Constraint satisfaction**: Global health metrics encoded in pixel aggregations
- **Emergent aesthetics**: CA-like local rules produce fluid, organic patterns
- **Real-world data**: WHO GHO, World Bank, OWID health time series
- **Interactive visualization**: Grid interface showing synchronized country evolution

## Architecture

```
┌─────────────────────────────────────────────────┐
│  Data Layer (WHO GHO, World Bank, OWID)        │
│  → Time series normalization & interpolation    │
└─────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────┐
│  Environment (224×224 pixel agents)             │
│  → Local observations (5×5 neighborhoods)       │
│  → Global context (target metrics, embeddings)  │
│  → Actions (±10 on R,G,B per step)             │
│  → Rewards (sum tracking, centroids, smooth)    │
└─────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────┐
│  MAPPO Training                                 │
│  → Shared convolutional actor                   │
│  → Centralized critic                           │
│  → Multi-country batch sampling                 │
└─────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────┐
│  Visualization Interface                        │
│  → Multi-country grid display                   │
│  → Synchronized playback                        │
│  → Metric overlays                              │
└─────────────────────────────────────────────────┘
```

## Project Structure

```
health_ca_marl/
├── src/
│   └── health_ca_marl/
│       ├── data/                 # WHO GHO, World Bank, OWID loaders
│       ├── environment/          # Gymnasium env + constraints
│       ├── models/               # Actor/Critic/Embedding networks
│       ├── training/             # MAPPO implementation
│       ├── visualization/        # Streamlit/renderer modules
│       └── utils/                # Evaluation and export helpers
├── configs/
│   └── tasks/
│       ├── tb_incidence.yaml
│       ├── child_mortality.yaml
│       └── covid_waves.yaml
├── run_experiment.py
├── setup.py
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

The editable install makes the `health_ca_marl` package (and its CLI utilities) importable everywhere, so scripts like `run_experiment.py` and `setup.py` no longer need manual `PYTHONPATH` tweaks.

## Quick Start

### 1. Download Health Data
```bash
python -m health_ca_marl.data.loaders --source WHO_GHO --indicators TB_INCIDENCE HIV_PREVALENCE --countries 50
```

### 2. Train Model
```bash
python experiments/run_experiment.py --config configs/tasks/tb_incidence.yaml
```

### 3. Visualize
```bash
python visualization/interface.py --checkpoint checkpoints/tb_model.pt
```

## Training Scripts

Use the helper scripts in `scripts/` to reproduce the major tasks end-to-end (data download → training → checkpoint archive). Each script prints expected runtime and GPU needs:

- `scripts/train_tb_incidence.sh` (~5-6h on a V100, ≈4GB GPU RAM)
- `scripts/train_child_mortality.sh` (~6-7h, ≈6GB GPU RAM)
- `scripts/train_covid_waves.sh` (~3-4h, ≈3GB GPU RAM)

All scripts assume you've already run `pip install -e .` and have credentials/access to the respective data sources. Edit the embedded `python -m health_ca_marl.data.loaders ...` command if you want to scope countries or years differently.

## Deployment

Package the Streamlit visualization UI into a container:

```bash
docker build -f Dockerfile.streamlit -t health-ca-streamlit .
docker run --rm -p 8501:8501 health-ca-streamlit
```

This launches `streamlit run src/health_ca_marl/visualization/interface.py` inside the container. Mount checkpoints or configs as needed when starting the container.

## Configuration

Tasks are defined in YAML:

```yaml
indicator: TB_INCIDENCE
data_source: WHO_GHO
countries: 50  # top burden countries
time_range: [1990, 2020]
macro_steps: 31  # years
micro_steps_per_macro: 50  # 0.5s timesteps

constraints:
  brightness_sum:
    weight: 1.0
    scaling_constant: 1000000  # total RGB sum range
  centroids:
    n_clusters: 8
    weight: 0.5
    palette_fn: tb_incidence_palette  # low→blue, high→red
  smoothness:
    spatial_weight: 0.3
    temporal_weight: 0.2
  
action_bounds:
  delta_per_channel: 10

rewards:
  entropy_bonus: 0.01
```

## Data Sources

- **WHO GHO**: TB, HIV, mortality indicators (annual)
- **World Bank WDI**: Health expenditure, poverty (annual) 
- **OWID**: COVID-19, vaccinations (daily/weekly interpolated)

## Training Details

- **Agents**: 50,176 (224×224 grid)
- **Observation**: 5×5×3 local patch + global features (7-10 dims)
- **Action**: Discrete 27-way (3³ for ±10, 0 on R,G,B) or factored 3×3
- **Policy**: Shared conv layers → per-pixel action distributions
- **Critic**: Global image embedding → value estimate
- **Algorithm**: MAPPO with GAE, clip ratio 0.2
- **Batch**: 64 country episodes, 50 micro-steps each

## Visualization Interface

Multi-country grid with:
- Synchronized time evolution
- Metric value overlays
- Country/indicator selection
- Playback speed control
- Export to video

## Example Outputs

*Coming soon: GIFs of trained models showing TB incidence waves across Africa, child mortality gradients across continents, etc.*

## Utility CLI

Export videos or evaluate checkpoints directly from the package:

- Export frames to MP4:
  ```bash
  python -m health_ca_marl.utils.tools export \
    --frames_dir outputs/frames/tb_incidence \
    --output outputs/videos/tb_incidence.mp4 \
    --fps 30
  ```
- Score constraint satisfaction:
  ```bash
  python -m health_ca_marl.utils.tools evaluate \
    --checkpoint checkpoints/tb_incidence/final_checkpoint.pt \
    --config configs/tasks/tb_incidence.yaml \
    --countries 3 \
    --episodes 5 \
    --output reports/tb_metrics.json
  ```

## Citation

```bibtex
@software{health_ca_marl,
  author = {Your Name},
  title = {Global Health Cellular Automata MARL},
  year = {2025},
  note = {Visualizing health equity through emergent agent dynamics}
}
```
