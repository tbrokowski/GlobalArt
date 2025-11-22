import numpy as np
import pytest

from health_ca_marl.environment.health_ca_env import EnvConfig, HealthCAEnv


def make_small_env(grid_size: int = 8, target: float = 0.5) -> HealthCAEnv:
    config = EnvConfig(
        grid_size=grid_size,
        action_delta=5,
        micro_steps_per_macro=2,
        neighborhood_size=3,
        brightness_sum_weight=1.0,
        centroid_weight=0.0,
        spatial_smooth_weight=0.0,
        temporal_smooth_weight=0.0,
        entropy_bonus=0.0,
        n_clusters=4,
        cluster_method='spatial',
        target_sum_scale=100.0,
    )
    series = np.array([target, target, target], dtype=np.float32)
    return HealthCAEnv(
        config=config,
        time_series=series,
        country_id=0,
        indicator_id=0
    )


def test_reset_is_deterministic_with_seed():
    env = make_small_env()
    env.reset(seed=42)
    grid_first = env.render()
    env.reset(seed=42)
    grid_second = env.render()
    assert np.array_equal(grid_first, grid_second)


def test_brightness_reward_matches_expected_error():
    env = make_small_env(target=0.25)
    env.reset(seed=1)
    env.grid.fill(0)
    reward = env._compute_brightness_sum_reward(target=0.25)
    expected = -(0.25 * env.config.target_sum_scale) / env.config.target_sum_scale
    assert pytest.approx(reward, rel=1e-5) == expected


def test_get_observation_batch_includes_embeddings():
    country_embed = np.ones(4, dtype=np.float32)
    indicator_embed = np.ones(2, dtype=np.float32) * 2
    env = HealthCAEnv(
        config=EnvConfig(
            grid_size=8,
            neighborhood_size=3,
            micro_steps_per_macro=2,
            action_delta=4,
            n_clusters=4,
            cluster_method='spatial'
        ),
        time_series=np.array([0.1, 0.2], dtype=np.float32),
        country_id=0,
        indicator_id=0,
        country_embedding=country_embed,
        indicator_embedding=indicator_embed
    )
    env.reset(seed=0)
    positions = np.array([[0, 0], [1, 1]], dtype=np.int32)
    patches, globals_batch = env.get_observation_batch(positions)
    assert patches.shape[1:3] == (env.config.neighborhood_size, env.config.neighborhood_size)
    assert globals_batch.shape[1] == 3 + len(country_embed) + len(indicator_embed)
    assert np.allclose(globals_batch[0][3:3+len(country_embed)], country_embed)
    assert np.allclose(globals_batch[0][-len(indicator_embed):], indicator_embed)


def test_get_observation_batch_handles_many_agents():
    env = make_small_env(grid_size=8)
    env.reset(seed=5)
    positions = env.agent_positions[:16]
    patches, globals_batch = env.get_observation_batch(positions)
    assert patches.shape[0] == positions.shape[0]
    assert globals_batch.shape[0] == positions.shape[0]
