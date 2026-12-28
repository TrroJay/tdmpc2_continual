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
from trainer.online_continual_trainer import OnlineContinualTrainer
from common.logger import Logger

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


@hydra.main(config_name="config_online", config_path="config/")
def train(cfg: dict):
    """从 tdmpc2 目录运行，使用 --config-name 选择完整的实验配置。

    示例
        python train.py --config-name=config_online_continual_cw10_14_topk_3loss seed=1
    """
    assert torch.cuda.is_available()
    cfg = parse_cfg(cfg)
    set_seed(cfg.seed)
    print(colored("Work dir:", "yellow", attrs=["bold"]), cfg.work_dir)

    # CW10 和 CW20 也会设置 multitask，必须先判断持续学习模式。
    if cfg.continual_learning:
        trainer_cls = OnlineContinualTrainer
        print("Continual World Training")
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
