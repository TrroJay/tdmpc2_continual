"""Shared training and evaluation utilities for CW10 baseline runners."""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from cw10_baselines.envs import TaskEnvPool, append_task_id
from cw10_baselines.logging import BaselineLogger, common_step_metrics
from cw10_baselines.metrics import compute_continual_metrics, eval_summary
from cw10_baselines.replay import make_replay_buffer
from cw10_baselines.sac import SACAgent
from cw10_baselines.tasks import get_tasks


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_env_agent_buffer(cfg: Dict):
    tasks = get_tasks(cfg["task_suite"])
    task_limit = int(cfg.get("task_limit", 0) or 0)
    if task_limit:
        tasks = tasks[:task_limit]
    pool = TaskEnvPool(tasks, cfg["seed"], cfg["episode_length"], cfg["action_repeat"])
    obs_dim = pool.spec.obs_dim + (len(tasks) if cfg.get("use_task_id", True) else 0)
    action_dim = pool.spec.action_dim
    action_limit = float(pool.action_space.high[0])
    agent = SACAgent(cfg, obs_dim, action_dim, action_limit, num_tasks=len(tasks))
    buffer = make_replay_buffer(
        cfg["buffer_type"],
        obs_dim,
        action_dim,
        int(cfg["replay_size"]),
        agent.device,
    )
    return tasks, pool, agent, buffer


def new_buffer_like(cfg: Dict, agent: SACAgent, obs_dim: int, action_dim: int):
    return make_replay_buffer(
        cfg["buffer_type"], obs_dim, action_dim, int(cfg["replay_size"]), agent.device
    )


def evaluate_agent(
    agent: SACAgent,
    pool: TaskEnvPool,
    tasks: List[str],
    cfg: Dict,
    seen_until: Optional[int] = None,
) -> Dict:
    rewards, successes = [], []
    deterministic = bool(cfg.get("eval_deterministic", False))
    for task_idx, _task in enumerate(tasks):
        ep_rewards, ep_successes = [], []
        if agent.packnet is not None:
            agent.packnet.set_view(agent.ac.actor, task_idx)
        try:
            for _ in range(int(cfg["eval_episodes"])):
                obs = pool.reset(task_idx)
                obs_aug = append_task_id(obs, task_idx, len(tasks), cfg.get("use_task_id", True))
                done, ep_reward, info = False, 0.0, {"success": 0.0}
                while not done:
                    action = agent.act(obs_aug, deterministic=deterministic)
                    obs, reward, done, info = pool.step(task_idx, action)
                    obs_aug = append_task_id(obs, task_idx, len(tasks), cfg.get("use_task_id", True))
                    ep_reward += reward
                ep_rewards.append(ep_reward)
                ep_successes.append(float(info.get("success", 0.0)))
        finally:
            if agent.packnet is not None:
                agent.packnet.set_view(agent.ac.actor, -1)
        rewards.append(float(np.mean(ep_rewards)))
        successes.append(float(np.mean(ep_successes)))
    return eval_summary(tasks, rewards, successes, seen_until=seen_until)


def maybe_log_eval(
    logger: BaselineLogger,
    agent: SACAgent,
    pool: TaskEnvPool,
    tasks: List[str],
    cfg: Dict,
    step_1: int,
    step_2: int,
    episode: int,
    task_idx: int,
    phase: str,
):
    eval_metrics = evaluate_agent(agent, pool, tasks, cfg, seen_until=task_idx)
    eval_metrics.update(common_step_metrics(step_1, step_2, episode, task_idx))
    logger.log(eval_metrics, "eval")
    logger.log_continual_eval_snapshot(
        eval_metrics,
        x=step_1 + step_2,
        active_env=task_idx,
        phase=phase,
        steps_per_task=cfg["steps_per_task"],
    )
    return eval_metrics


def finish_with_metrics(logger: BaselineLogger, tasks: List[str], step_1: int, step_2: int, episode: int):
    continual_rows = logger.rows.get("continual_eval", [])
    metrics = compute_continual_metrics(continual_rows, tasks)
    if metrics:
        metrics.update(
            {
                "step": int(step_1 + step_2),
                "step_1": int(step_1),
                "step_2": int(step_2),
                "cl_total_steps": int(step_1 + step_2),
                "episode": int(episode),
            }
        )
        logger.log(metrics, "eval")


def save_checkpoint(cfg: Dict, agent: SACAgent, logger: BaselineLogger, label: str):
    if not cfg.get("save_agent", True):
        return
    ckpt_dir = Path(logger.root) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    agent.save(ckpt_dir / f"{label}.pt")
