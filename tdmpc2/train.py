import os

os.environ["MUJOCO_GL"] = os.getenv("MUJOCO_GL", "egl")
os.environ["LAZY_LEGACY_OP"] = "0"
os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"
os.environ["TORCH_LOGS"] = "+recompiles"
import warnings

warnings.filterwarnings("ignore")
import torch

import hydra
from termcolor import colored

from common.parser import parse_cfg
from common.seed import set_seed
from common.buffer import Buffer
# torchrl import side effects may rewrite EGL device id; force a valid local device.
os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
from envs import make_env
from tdmpc2 import TDMPC2
from trainer.offline_trainer import OfflineTrainer
from trainer.online_trainer import OnlineTrainer
from trainer.useless.offline_continual_trainer import OfflineContinualTrainer
from trainer.useless.online_single_continual_trainer import OnlineSingleContinualTrainer
from trainer.useless.online_virtual_trainer import OnlineVirtualTrainer
from trainer.online_continual_trainer import OnlineContinualTrainer
from common.logger import Logger

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


@hydra.main(config_name="config_online", config_path="config/")
def train(cfg: dict):
    """
    Script for training single-task / multi-task TD-MPC2 agents.

    Most relevant args:
            `task`: task name (or mt30/mt80 for multi-task training)
            `model_size`: model size, must be one of `[1, 5, 19, 48, 317]` (default: 5)
            `steps`: number of training/environment steps (default: 10M)
            `seed`: random seed (default: 1)

    See config.yaml for a full list of args.

    Example usage:
    ```
            $ python train.py task=mt80 model_size=48
            $ python train.py task=mt30 model_size=317
            $ python train.py task=dog-run steps=7000000

            $ python train.py task=cw5 model_size=5
    ```
    """
    assert torch.cuda.is_available()
    cfg = parse_cfg(cfg)
    set_seed(cfg.seed)
    print(colored("Work dir:", "yellow", attrs=["bold"]), cfg.work_dir)

    if cfg.continual_learning:
        trainer_cls = OnlineContinualTrainer
        print("Continual World Training")
    elif cfg.get("online_single_continual", False):
        trainer_cls = OnlineSingleContinualTrainer
        print("Online Single Continual Training")
    elif cfg.get("online_virtual_learning", False):
        trainer_cls = OnlineVirtualTrainer
        print("Online Virtual Learning Training")
    elif cfg.multitask:
        trainer_cls = OfflineTrainer
        print("Multi-task Training")
    else:
        trainer_cls = OnlineTrainer

    trainer = trainer_cls(
        cfg=cfg,
        env=make_env(cfg),
        agent=TDMPC2(cfg),
        buffer=Buffer(cfg),
        logger=Logger(cfg),
    )
    trainer.train()
    print("\nTraining completed successfully")


if __name__ == "__main__":
    train()
