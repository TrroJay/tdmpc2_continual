"""Small YAML config loader for CW10 baselines."""

import argparse
import copy
from pathlib import Path
from typing import Any, Dict, Iterable

import yaml


CONFIG_DIR = Path(__file__).resolve().parent / "configs"


DEFAULTS: Dict[str, Any] = {
    "task_suite": "CW10",
    "method": "finetune",
    "seed": 0,
    "device": "cuda",
    "steps_per_task": 1_000_000,
    "eval_episodes": 10,
    "eval_freq": 20_000,
    "log_freq": 20_000,
    "train_log_freq": 500,
    "save_freq": 1_000_000,
    "episode_length": 200,
    "action_repeat": 1,
    "gamma": 0.99,
    "tau": 0.005,
    "lr": 1e-3,
    "alpha": "auto",
    "target_entropy": "auto",
    "batch_size": 128,
    "start_steps": 10_000,
    "update_after": 1_000,
    "update_every": 50,
    "updates_per_step": 50,
    "hidden_sizes": [256, 256, 256, 256],
    "replay_size": 1_000_000,
    "buffer_type": "fifo",
    "reset_buffer_on_task_change": True,
    "use_task_id": True,
    "multihead_archs": True,
    "hide_task_id": True,
    "activation": "leaky_relu",
    "use_layer_norm": True,
    "target_output_std": 0.089,
    "reset_optimizer_on_task_change": True,
    "reset_critic_on_task_change": False,
    "eval_deterministic": False,
    "clipnorm": None,
    "ewc_lambda": 10_000.0,
    "ewc_batches": 10,
    "ewc_batch_size": 256,
    "packnet_retrain_steps": 100_000,
    "use_popart": False,
    "popart_beta": 0.999,
    "enable_wandb": True,
    "wandb_project": "tdmpc2-cw10-baselines",
    "wandb_entity": "trrojay-nju",
    "wandb_group": None,
    "wandb_tags": [],
    "save_csv": True,
    "log_dir": "logs/CW10_SAC",
}


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(name_or_path: str, overrides: Iterable[str] = ()) -> Dict[str, Any]:
    """Load a config by name or path and apply key=value command-line overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    path = Path(name_or_path)
    if path.suffix == "":
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    _deep_update(cfg, loaded)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must be key=value, got: {override}")
        key, raw_value = override.split("=", 1)
        cfg[key] = yaml.safe_load(raw_value)
    cfg["config_name"] = path.stem
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Config name or YAML path.")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional key=value overrides, for example seed=1 steps_per_task=10000.",
    )
    return parser.parse_args()

