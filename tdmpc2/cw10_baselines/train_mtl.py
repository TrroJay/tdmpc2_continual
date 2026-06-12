"""Train the PyTorch SAC MTL+PopArt baseline on CW10."""

import numpy as np

from cw10_baselines.config import load_config, parse_args
from cw10_baselines.envs import append_task_id
from cw10_baselines.logging import BaselineLogger, common_step_metrics
from cw10_baselines.methods.popart import PopArtRewardNormalizer
from cw10_baselines.runner_utils import (
    build_env_agent_buffer,
    finish_with_metrics,
    maybe_log_eval,
    save_checkpoint,
    set_seed,
)


def train(cfg):
    cfg["method"] = "mtl_popart"
    cfg["reset_buffer_on_task_change"] = False
    cfg["buffer_type"] = cfg.get("buffer_type", "reservoir")
    set_seed(cfg["seed"])
    tasks, pool, agent, buffer = build_env_agent_buffer(cfg)
    if cfg.get("use_popart", True):
        agent.popart = PopArtRewardNormalizer(len(tasks), cfg["popart_beta"], agent.device)
    logger = BaselineLogger(cfg, tasks)
    step_1, step_2, episode = 0, 0, 0
    train_log_freq = int(cfg.get("train_log_freq", cfg.get("log_freq", 500)))
    latest_episode_metrics = {}
    total_steps = int(cfg["steps_per_task"]) * len(tasks)
    task_idx = 0
    obs = pool.reset(task_idx)
    obs_aug = append_task_id(obs, task_idx, len(tasks), cfg.get("use_task_id", True))
    done, ep_reward, info = False, 0.0, {"success": 0.0}

    try:
        maybe_log_eval(logger, agent, pool, tasks, cfg, step_1, step_2, episode, task_idx, "mtl_eval")
        while step_1 < total_steps:
            if step_1 <= int(cfg["start_steps"]):
                action = pool.rand_act()
            else:
                action = agent.act(obs_aug, deterministic=False)
            next_obs, reward, done, info = pool.step(task_idx, action)
            next_obs_aug = append_task_id(next_obs, task_idx, len(tasks), cfg.get("use_task_id", True))
            buffer.store(
                obs_aug,
                action,
                reward,
                next_obs_aug,
                float(info.get("done_to_store", done)),
                task_idx,
            )
            ep_reward += reward
            step_1 += 1

            update_metrics = {}
            if len(buffer) >= int(cfg["update_after"]) and step_1 >= int(cfg["update_after"]) and step_1 % int(cfg["update_every"]) == 0:
                for _ in range(int(cfg["updates_per_step"])):
                    update_metrics.update(agent.update(buffer))

            if done:
                episode += 1
                task = tasks[task_idx]
                latest_episode_metrics = {
                    f"train/episode_reward+{task}": float(ep_reward),
                    f"train/episode_success+{task}": float(info.get("success", 0.0)),
                    "train/episode_reward": float(ep_reward),
                    "train/episode_success": float(info.get("success", 0.0)),
                }
                task_idx = int(np.random.randint(0, len(tasks)))
                obs = pool.reset(task_idx)
                obs_aug = append_task_id(obs, task_idx, len(tasks), cfg.get("use_task_id", True))
                done, ep_reward, info = False, 0.0, {"success": 0.0}
            else:
                obs, obs_aug = next_obs, next_obs_aug

            if step_1 % train_log_freq == 0:
                metrics = dict(update_metrics)
                metrics.update(latest_episode_metrics)
                metrics.update(common_step_metrics(step_1, step_2, episode, task_idx))
                logger.log(metrics, "train")

            if step_1 % int(cfg["eval_freq"]) == 0:
                active_env = min(len(tasks) - 1, step_1 // int(cfg["steps_per_task"]))
                maybe_log_eval(
                    logger, agent, pool, tasks, cfg, step_1, step_2, episode, active_env, "mtl_eval"
                )

        maybe_log_eval(
            logger, agent, pool, tasks, cfg, step_1, step_2, episode, len(tasks) - 1, "final_all_eval"
        )
        save_checkpoint(cfg, agent, logger, "final")
        finish_with_metrics(logger, tasks, step_1, step_2, episode)
    finally:
        pool.close()
        logger.finish()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    train(cfg)


if __name__ == "__main__":
    main()
