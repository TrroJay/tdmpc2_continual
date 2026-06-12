"""Train independent SAC agents for the CW10 single-task oracle."""

import numpy as np

from cw10_baselines.config import load_config, parse_args
from cw10_baselines.envs import TaskEnvPool, append_task_id
from cw10_baselines.logging import BaselineLogger, common_step_metrics
from cw10_baselines.metrics import eval_summary
from cw10_baselines.replay import make_replay_buffer
from cw10_baselines.runner_utils import finish_with_metrics, save_checkpoint, set_seed
from cw10_baselines.sac import SACAgent
from cw10_baselines.tasks import get_tasks


def evaluate_single_task(agent, pool, cfg):
    ep_rewards, ep_successes = [], []
    deterministic = bool(cfg.get("eval_deterministic", False))
    for _ in range(int(cfg["eval_episodes"])):
        obs = pool.reset(0)
        obs_aug = append_task_id(obs, 0, 1, cfg.get("use_task_id", True))
        done, ep_reward, info = False, 0.0, {"success": 0.0}
        while not done:
            action = agent.act(obs_aug, deterministic=deterministic)
            obs, reward, done, info = pool.step(0, action)
            obs_aug = append_task_id(obs, 0, 1, cfg.get("use_task_id", True))
            ep_reward += reward
        ep_rewards.append(ep_reward)
        ep_successes.append(float(info.get("success", 0.0)))
    return float(np.mean(ep_rewards)), float(np.mean(ep_successes))


def _log_oracle_eval(logger, tasks, oracle_rewards, oracle_successes, step_1, step_2, episode, task_idx, cfg, phase):
    eval_metrics = eval_summary(tasks, oracle_rewards, oracle_successes, seen_until=task_idx)
    eval_metrics.update(common_step_metrics(step_1, step_2, episode, task_idx))
    logger.log(eval_metrics, "eval")
    logger.log_continual_eval_snapshot(
        eval_metrics,
        x=step_1 + step_2,
        active_env=task_idx,
        phase=phase,
        steps_per_task=cfg["steps_per_task"],
    )


def _make_single_task_components(cfg, task):
    local_tasks = [task]
    pool = TaskEnvPool(local_tasks, cfg["seed"], cfg["episode_length"], cfg["action_repeat"])
    obs_dim = pool.spec.obs_dim + (1 if cfg.get("use_task_id", True) else 0)
    action_dim = pool.spec.action_dim
    agent = SACAgent(cfg, obs_dim, action_dim, float(pool.action_space.high[0]), num_tasks=1)
    buffer = make_replay_buffer(
        cfg["buffer_type"], obs_dim, action_dim, int(cfg["replay_size"]), agent.device
    )
    return pool, agent, buffer


def train(cfg):
    cfg["method"] = "single_oracle"
    set_seed(cfg["seed"])
    tasks = get_tasks(cfg["task_suite"])
    task_limit = int(cfg.get("task_limit", 0) or 0)
    if task_limit:
        tasks = tasks[:task_limit]
    logger = BaselineLogger(cfg, tasks)
    step_1, step_2, episode = 0, 0, 0
    train_log_freq = int(cfg.get("train_log_freq", cfg.get("log_freq", 500)))
    oracle_rewards = [np.nan for _ in tasks]
    oracle_successes = [np.nan for _ in tasks]
    try:
        for task_idx, task in enumerate(tasks):
            pool, agent, buffer = _make_single_task_components(cfg, task)
            try:
                local_step = 0
                latest_episode_metrics = {}
                obs = pool.reset(0)
                obs_aug = append_task_id(obs, 0, 1, cfg.get("use_task_id", True))
                done, ep_reward, info = False, 0.0, {"success": 0.0}
                while local_step < int(cfg["steps_per_task"]):
                    if local_step <= int(cfg["start_steps"]):
                        action = pool.rand_act()
                    else:
                        action = agent.act(obs_aug, deterministic=False)
                    next_obs, reward, done, info = pool.step(0, action)
                    next_obs_aug = append_task_id(next_obs, 0, 1, cfg.get("use_task_id", True))
                    buffer.store(
                        obs_aug,
                        action,
                        reward,
                        next_obs_aug,
                        float(info.get("done_to_store", done)),
                        0,
                    )
                    ep_reward += reward
                    step_1 += 1
                    local_step += 1

                    update_metrics = {}
                    if len(buffer) >= int(cfg["update_after"]) and local_step >= int(cfg["update_after"]) and local_step % int(cfg["update_every"]) == 0:
                        for _ in range(int(cfg["updates_per_step"])):
                            update_metrics.update(agent.update(buffer))

                    if done:
                        episode += 1
                        latest_episode_metrics = {
                            f"train/episode_reward+{task}": float(ep_reward),
                            f"train/episode_success+{task}": float(info.get("success", 0.0)),
                            "train/episode_reward": float(ep_reward),
                            "train/episode_success": float(info.get("success", 0.0)),
                        }
                        obs = pool.reset(0)
                        obs_aug = append_task_id(obs, 0, 1, cfg.get("use_task_id", True))
                        done, ep_reward, info = False, 0.0, {"success": 0.0}
                    else:
                        obs, obs_aug = next_obs, next_obs_aug

                    if step_1 % train_log_freq == 0:
                        metrics = dict(update_metrics)
                        metrics.update(latest_episode_metrics)
                        metrics.update(common_step_metrics(step_1, step_2, episode, task_idx))
                        logger.log(metrics, "train")

                    if local_step % int(cfg["eval_freq"]) == 0:
                        oracle_rewards[task_idx], oracle_successes[task_idx] = evaluate_single_task(
                            agent, pool, cfg
                        )
                        _log_oracle_eval(
                            logger,
                            tasks,
                            oracle_rewards,
                            oracle_successes,
                            step_1,
                            step_2,
                            episode,
                            task_idx,
                            cfg,
                            "single_oracle_eval",
                        )

                oracle_rewards[task_idx], oracle_successes[task_idx] = evaluate_single_task(
                    agent, pool, cfg
                )
                _log_oracle_eval(
                    logger,
                    tasks,
                    oracle_rewards,
                    oracle_successes,
                    step_1,
                    step_2,
                    episode,
                    task_idx,
                    cfg,
                    "single_oracle_eval",
                )
                save_checkpoint(cfg, agent, logger, f"single_task{task_idx}_{task}")
            finally:
                pool.close()
        final_metrics = eval_summary(tasks, oracle_rewards, oracle_successes, seen_until=len(tasks) - 1)
        final_metrics.update(common_step_metrics(step_1, step_2, episode, len(tasks) - 1))
        logger.log(final_metrics, "eval")
        logger.log_continual_eval_snapshot(
            final_metrics,
            x=step_1 + step_2,
            active_env=len(tasks) - 1,
            phase="final_all_eval",
            steps_per_task=cfg["steps_per_task"],
        )
        finish_with_metrics(logger, tasks, step_1, step_2, episode)
    finally:
        logger.finish()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    train(cfg)


if __name__ == "__main__":
    main()
