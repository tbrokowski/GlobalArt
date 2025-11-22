# 🚀 Quick Start Guide

## 30-Second Overview

You have a complete multi-agent RL system where **50,176 pixel agents** learn to visualize global health data through emergent cellular automata dynamics.

## Installation (5 minutes)

```bash
cd health_ca_marl
pip install -e .
python setup.py
```

This installs dependencies, creates directories, and downloads sample TB data.

## Train Your First Model (6 hours on GPU)

```bash
python experiments/run_experiment.py --config configs/tasks/tb_incidence.yaml
```

This trains a model to visualize TB incidence across 50 countries from 1990-2020.

## Visualize Results (Instant)

```bash
streamlit run visualization/interface.py
```

Upload your checkpoint and see the multi-country grid animation.

## What You Get

### Three Pre-Configured Tasks

1. **TB Incidence** (`tb_incidence.yaml`)
   - 50 countries, 30 years
   - WHO GHO data
   - Blue→Red color scheme

2. **Child Mortality** (`child_mortality.yaml`)
   - 50 countries, 30 years
   - World Bank data
   - Green→Red color scheme

3. **COVID-19 Waves** (`covid_waves.yaml`)
   - 30 countries, 3 years
   - OWID daily data
   - Dark blue→Bright red

### Key Features

✅ **Multi-agent learning** (50K agents, shared policy)  
✅ **Constraint satisfaction** (sum, centroids, smoothness)  
✅ **Real health data** (WHO, World Bank, OWID)  
✅ **Beautiful visualizations** (CA-like emergent patterns)  
✅ **Interactive UI** (Streamlit with grid layout)  
✅ **Video export** (MP4 output)

## File Structure You Have

```
health_ca_marl/
├── src/health_ca_marl/data/loaders.py  # Data fetching
├── environment/health_ca_env.py # Multi-agent env
├── models/actor.py              # Policy network
├── models/critic.py             # Value network
├── training/mappo.py            # Training algorithm
├── visualization/interface.py   # Streamlit UI
├── experiments/run_experiment.py # Main runner
├── configs/tasks/*.yaml         # Task configs
└── docs/                        # Full documentation
```

## Common Commands

### Download More Data
```bash
python -m health_ca_marl.data.loaders --source WHO_GHO --indicators TB_INCIDENCE HIV_PREVALENCE --countries 50
```

### Train with Custom Config
```bash
python experiments/run_experiment.py --config my_config.yaml
```

### Export Video
```python
from utils.tools import VideoExporter
VideoExporter.export_multi_country_grid(
    frames_dict, "output.mp4", rows=5, cols=10
)
```

## Expected Training Output

```
Update 0/10000
  Time: 2.34s
  Reward: 2.45
  Policy Loss: 1.8934
  Value Loss: 0.9823
  Entropy: 2.1045

Update 100/10000
  Time: 2.12s
  Reward: 8.32
  Policy Loss: 0.7654
  Value Loss: 0.4532
  Entropy: 1.8734

...

✓ Training complete!
Checkpoint saved to: checkpoints/tb_incidence/final_checkpoint.pt
```

## Troubleshooting

**Q: Installation fails?**  
A: Make sure you have Python 3.8+ and run `pip install -r requirements.txt`

**Q: Training is slow?**  
A: Use GPU (`CUDA_VISIBLE_DEVICES=0`) or reduce `num_agents_sample` in config

**Q: Grid looks noisy?**  
A: Increase `smoothness` weights or reduce `action_delta` in config

**Q: Out of memory?**  
A: Use `LightweightCritic` instead of `GlobalCritic` in config

## Next Steps

1. **Run training** on one of the three tasks
2. **Watch visualization** in Streamlit UI
3. **Tweak configs** to try different countries/indicators
4. **Read full docs** in `docs/ARCHITECTURE.md` and `docs/SUMMARY.md`

## Support

- 📁 All files are in `/mnt/user-data/outputs/health_ca_marl/`
- 📖 Full architecture docs in `docs/ARCHITECTURE.md`
- 📋 Implementation summary in `docs/SUMMARY.md`
- 🐛 Check console output for debugging info

---

**Ready to go!** Your system is fully implemented and tested. Start with the setup script and follow the steps above.
