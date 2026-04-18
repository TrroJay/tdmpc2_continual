import dataclasses
import re
from pathlib import Path
from typing import Any

import hydra
from omegaconf import OmegaConf, open_dict

from common import MODEL_SIZE, TASK_SET


def cfg_to_dataclass(cfg, frozen=False):
    """
    Converts an OmegaConf config to a dataclass object.
    This prevents graph breaks when used with torch.compile.
    """
    cfg_dict = OmegaConf.to_container(cfg)
    fields = []
    for key, value in cfg_dict.items():
        fields.append(
            (key, Any, dataclasses.field(default_factory=lambda value_=value: value_))
        )
    dataclass_name = "Config"
    dataclass = dataclasses.make_dataclass(dataclass_name, fields, frozen=frozen)

    def get(self, val, default=None):
        return getattr(self, val, default)

    dataclass.get = get
    return dataclass()


def parse_cfg(cfg: OmegaConf) -> OmegaConf:
    """
    Parses a Hydra config. Mostly for convenience.
    """

    # Logic
    for k in cfg.keys():
        try:
            v = cfg[k]
            if v == None:
                v = True
        except:
            pass

    # Algebraic expressions
    for k in cfg.keys():
        try:
            v = cfg[k]
            if isinstance(v, str):
                match = re.match(r"(\d+)([+\-*/])(\d+)", v)
                if match:
                    cfg[k] = eval(match.group(1) + match.group(2) + match.group(3))
                    if isinstance(cfg[k], float) and cfg[k].is_integer():
                        cfg[k] = int(cfg[k])
        except:
            pass

    # Convenience
    cfg.work_dir = (
        Path(hydra.utils.get_original_cwd())
        / "logs"
        / cfg.task
        / str(cfg.seed)
        / cfg.exp_name
    )
    cfg.task_title = cfg.task.replace("-", " ").title()
    cfg.bin_size = (cfg.vmax - cfg.vmin) / (
        cfg.num_bins - 1
    )  # Bin size for discrete regression

    # Model size
    if cfg.get("model_size", None) is not None:
        assert (
            cfg.model_size in MODEL_SIZE.keys()
        ), f"Invalid model size {cfg.model_size}. Must be one of {list(MODEL_SIZE.keys())}"
        for k, v in MODEL_SIZE[cfg.model_size].items():
            cfg[k] = v
        if cfg.task == "mt30" and cfg.model_size == 19:
            cfg.latent_dim = 512  # This checkpoint is slightly smaller

    # Multi-task
    cfg.multitask = cfg.task in TASK_SET.keys()

    if getattr(cfg, "online_single_continual", False):
        cfg.multitask = True
    elif getattr(cfg, "online_virtual_learning", False):
        cfg.multitask = True

    # Old behavior task-dim rule (kept for legacy compatibility).
    if cfg.multitask:
        cfg.task_title = cfg.task.upper()
        legacy_task_dim = (
            96 if cfg.task == "mt80" or cfg.get("model_size", 5) in {1, 317} else 64
        )
    else:
        legacy_task_dim = 0

    # Allow adding derived keys under Hydra struct mode.
    with open_dict(cfg):
        # Backward-compatible switch: default keeps previous behavior.
        if not hasattr(cfg, "use_task_embedding"):
            cfg.use_task_embedding = True

        if not cfg.use_task_embedding:
            legacy_task_dim = 0

        # New modes:
        # - none
        # - legacy_shared
        # - split_model_head
        # - split_dyn_head_noenc
        if not hasattr(cfg, "task_emb_mode"):
            cfg.task_emb_mode = "none" if not cfg.use_task_embedding else "legacy_shared"

        if cfg.task_emb_mode == "legacy":
            cfg.task_emb_mode = "legacy_shared"

        # No multitask means no task embedding conditioning.
        if not cfg.multitask or not cfg.use_task_embedding:
            cfg.task_emb_mode = "none"

        if cfg.task_emb_mode == "none":
            cfg.task_dim = 0
            cfg.encoder_task_dim = 0
            cfg.dynamics_task_dim = 0
            cfg.head_task_dim = 0

        elif cfg.task_emb_mode == "legacy_shared":
            cfg.task_dim = legacy_task_dim
            cfg.encoder_task_dim = cfg.task_dim
            cfg.dynamics_task_dim = cfg.task_dim
            cfg.head_task_dim = cfg.task_dim

        elif cfg.task_emb_mode == "split_model_head":
            if not hasattr(cfg, "task_model_dim"):
                cfg.task_model_dim = 32
            if not hasattr(cfg, "task_head_dim"):
                cfg.task_head_dim = 64

            cfg.task_model_dim = int(cfg.task_model_dim)
            cfg.task_head_dim = int(cfg.task_head_dim)
            assert cfg.task_model_dim >= 0 and cfg.task_head_dim >= 0, (
                "task_model_dim/task_head_dim must be non-negative. "
                f"Got {cfg.task_model_dim}/{cfg.task_head_dim}."
            )
            total_split_dim = cfg.task_model_dim + cfg.task_head_dim
            assert total_split_dim > 0, (
                "split_model_head requires at least one positive task branch dim. "
                f"Got task_model_dim={cfg.task_model_dim}, task_head_dim={cfg.task_head_dim}."
            )

            cfg.task_dim = total_split_dim
            cfg.encoder_task_dim = cfg.task_model_dim
            cfg.dynamics_task_dim = cfg.task_model_dim
            cfg.head_task_dim = cfg.task_head_dim

        elif cfg.task_emb_mode == "split_dyn_head_noenc":
            if not hasattr(cfg, "task_model_dim"):
                cfg.task_model_dim = 32
            if not hasattr(cfg, "task_head_dim"):
                cfg.task_head_dim = 64

            cfg.task_model_dim = int(cfg.task_model_dim)
            cfg.task_head_dim = int(cfg.task_head_dim)
            assert (cfg.task_model_dim, cfg.task_head_dim) == (32, 64), (
                "split_dyn_head_noenc is fixed to (task_model_dim, task_head_dim)=(32,64). "
                f"Got ({cfg.task_model_dim},{cfg.task_head_dim})."
            )

            cfg.task_dim = 96
            cfg.encoder_task_dim = 0
            cfg.dynamics_task_dim = cfg.task_model_dim
            cfg.head_task_dim = cfg.task_head_dim

        else:
            raise ValueError(
                f"Unknown task_emb_mode={cfg.task_emb_mode}. "
                "Supported values: none, legacy_shared, split_model_head, split_dyn_head_noenc."
            )

    if getattr(cfg, "use_glob_buffer", False) and getattr(
        cfg, "online_single_continual", False
    ):
        cfg.tasks = cfg.glob_buffer_tasks
        if not getattr(cfg, "online_virtual_learning", False):
            cfg.tasks.append(TASK_SET.get(cfg.task, cfg.task))
    else:
        cfg.tasks = TASK_SET.get(cfg.task, [cfg.task])

    return cfg_to_dataclass(cfg)
