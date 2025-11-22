#!/usr/bin/env python3
"""
Setup script for Health CA MARL project.

Handles environment setup, data downloading, and initial testing.
"""

import os
import sys
import subprocess
from pathlib import Path


def install_dependencies():
    """Install required Python packages."""
    print("📦 Installing dependencies...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    print("✓ Dependencies installed")


def create_directory_structure():
    """Create necessary directories."""
    print("📁 Creating directory structure...")
    
    directories = [
        "data/cache",
        "checkpoints",
        "logs",
        "outputs",
        "experiments/results"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✓ Directory structure created")


def download_sample_data():
    """Download sample health indicator data."""
    print("📊 Downloading sample data...")
    
    try:
        from health_ca_marl.data.loaders import HealthDataLoader, HealthDataPreprocessor
        
        loader = HealthDataLoader()
        preprocessor = HealthDataPreprocessor()
        
        # Download TB incidence data
        print("  - TB incidence...")
        df = loader.load_indicator(
            indicator='TB_INCIDENCE',
            source='WHO_GHO',
            start_year=1990,
            end_year=2020
        )
        
        # Get top 50 countries
        top_countries = preprocessor.get_top_burden_countries(df, n=50)
        
        print(f"  - Downloaded data for {len(top_countries)} countries")
        print("✓ Sample data ready")
        
    except Exception as e:
        print(f"⚠ Could not download data: {e}")
        print("  You can download data later using:")
        print("  python -m health_ca_marl.data.loaders --source WHO_GHO --indicators TB_INCIDENCE --countries 50")


def run_tests():
    """Run basic tests to verify installation."""
    print("🧪 Running tests...")
    
    tests_passed = True
    
    # Test 1: Import modules
    print("  - Testing imports...")
    try:
        import torch
        import numpy as np
        import gymnasium
        from health_ca_marl.models.actor import PixelActor
        from health_ca_marl.models.critic import LightweightCritic
        from health_ca_marl.environment.health_ca_env import HealthCAEnv
        print("    ✓ All modules imported successfully")
    except ImportError as e:
        print(f"    ✗ Import error: {e}")
        tests_passed = False
    
    # Test 2: Model creation
    print("  - Testing model creation...")
    try:
        actor = PixelActor()
        critic = LightweightCritic()
        num_params = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters())
        print(f"    ✓ Models created ({num_params:,} total parameters)")
    except Exception as e:
        print(f"    ✗ Model creation error: {e}")
        tests_passed = False
    
    # Test 3: Environment creation
    print("  - Testing environment...")
    try:
        from health_ca_marl.environment.health_ca_env import EnvConfig
        
        env_config = EnvConfig()
        time_series = np.random.rand(10)
        env = HealthCAEnv(
            config=env_config,
            time_series=time_series,
            country_id=0,
            indicator_id=0
        )
        obs, _ = env.reset()
        print(f"    ✓ Environment created ({len(obs)} agents)")
    except Exception as e:
        print(f"    ✗ Environment error: {e}")
        tests_passed = False
    
    if tests_passed:
        print("✓ All tests passed")
    else:
        print("⚠ Some tests failed")
    
    return tests_passed


def print_usage_instructions():
    """Print instructions for using the system."""
    print("\n" + "="*60)
    print("SETUP COMPLETE!")
    print("="*60)
    print("\n📚 Quick Start Guide:\n")
    
    print("1. Train a model:")
    print("   python experiments/run_experiment.py --config configs/tasks/tb_incidence.yaml\n")
    
    print("2. Visualize results:")
    print("   streamlit run visualization/interface.py\n")
    
    print("3. Download more data:")
    print("   python -m health_ca_marl.data.loaders --source WHO_GHO --indicators TB_INCIDENCE HIV_PREVALENCE --countries 50\n")
    
    print("📖 See README.md for full documentation\n")
    print("="*60)


def main():
    """Run full setup process."""
    print("\n" + "="*60)
    print("Health CA MARL Setup")
    print("="*60 + "\n")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required")
        sys.exit(1)
    
    print(f"✓ Python {sys.version.split()[0]}")
    
    # Run setup steps
    try:
        install_dependencies()
        create_directory_structure()
        download_sample_data()
        tests_passed = run_tests()
        
        if tests_passed:
            print_usage_instructions()
        else:
            print("\n⚠ Setup completed with warnings. Please check the errors above.")
            
    except KeyboardInterrupt:
        print("\n\n❌ Setup interrupted")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Setup failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
