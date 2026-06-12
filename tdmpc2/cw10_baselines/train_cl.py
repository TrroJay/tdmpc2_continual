"""Train PyTorch SAC continual-learning baselines on CW10."""

from typing import Dict

from cw10_baselines.config import load_config, parse_args
from cw10_baselines.envs import append_task_id
from cw10_baselines.logging import BaselineLogger, common_step_metrics
from cw10_baselines.methods.ewc import EWCRegularizer
from cw10_baselines.methods.packnet import PackNetMasker
from cw10_baselines.replay import make_replay_buffer
from cw10_baselines.runner_utils import (
    build_env_agent_buffer,
    finish_with_metrics,
    maybe_log_eval,
    save_checkpoint,
    set_seed,
)


def _attach_method(cfg: Dict, agent):
    method = cfg["method"]
    if method == "ewc":
        agent.ewc = EWCRegularizer(cfg["ewc_lambda"])
    elif method == "packnet":
        agent.packnet = PackNetMasker(
            num_tasks=agent.num_tasks,
            regularize_critic=bool(cfg.get("regularize_critic", False)),
        )
    elif method in {"finetune", "reservoir"}:
        pass
    else:
        raise ValueError(f"train_cl.py does not support method={method}")


def train(cfg: Dict):
    set_seed(cfg["seed"])
    tasks, pool, agent, buffer = build_env_agent_buffer(cfg)
    _attach_method(cfg, agent)
    logger = BaselineLogger(cfg, tasks)
    obs_dim = pool.spec.obs_dim + (len(tasks) if cfg.get("use_task_id", True) else 0)
    action_dim = pool.spec.action_dim
    step_1, step_2, episode = 0, 0, 0
    train_log_freq = int(cfg.get("train_log_freq", cfg.get("log_freq", 500)))

    try:
        for task_idx, task in enumerate(tasks):
            if agent.packnet is not None:
                agent.packnet.set_task(task_idx)
            if task_idx > 0:
                if agent.ewc is not None:
                    agent.ewc.estimate(agent, buffer, cfg["ewc_batches"], cfg["ewc_batch_size"])
                if cfg.get("reset_buffer_on_task_change", True):
                    buffer = make_replay_buffer(
                        cfg["buffer_type"], obs_dim, action_dim, int(cfg["replay_size"]), agent.device
                    )
                if cfg.get("reset_critic_on_task_change", False):
                    agent.reset_critic()
                if cfg.get("reset_optimizer_on_task_change", True):
                    agent.reset_optimizers()

            local_step = 0
            latest_episode_metrics = {}
            obs = pool.reset(task_idx)
            obs_aug = append_task_id(obs, task_idx, len(tasks), cfg.get("use_task_id", True))
            done, ep_reward, info = False, 0.0, {"success": 0.0}

            maybe_log_eval(
                logger, agent, pool, tasks, cfg, step_1, step_2, episode, task_idx, "single_eval"
            )

            while local_step < int(cfg["steps_per_task"]):
                if local_step <= int(cfg["start_steps"]):
                    action = pool.rand_act()
                else:
                    action = agent.act(obs_aug, deterministic=False)

                next_obs, reward, done, info = pool.step(task_idx, action)
                next_obs_aug = append_task_id(
                    next_obs, task_idx, len(tasks), cfg.get("use_task_id", True)
                )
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
                    obs = pool.reset(task_idx)
                    obs_aug = append_task_id(obs, task_idx, len(tasks), cfg.get("use_task_id", True))
                    done, ep_reward, info = False, 0.0, {"success": 0.0}
                else:
                    obs, obs_aug = next_obs, next_obs_aug

                if step_1 % train_log_freq == 0:
                    train_metrics = dict(update_metrics)
                    train_metrics.update(latest_episode_metrics)
                    train_metrics.update(common_step_metrics(step_1, step_2, episode, task_idx))
                    logger.log(train_metrics, "train")

                if local_step % int(cfg["eval_freq"]) == 0:
                    maybe_log_eval(
                        logger,
                        agent,
                        pool,
                        tasks,
                        cfg,
                        step_1,
                        step_2,
                        episode,
                        task_idx,
                        "single_eval",
                    )

            if task_idx == len(tasks) - 1 and agent.ewc is not None:
                agent.ewc.estimate(agent, buffer, cfg["ewc_batches"], cfg["ewc_batch_size"])

            if agent.packnet is not None and task_idx < len(tasks) - 1:
                agent.packnet.set_task(task_idx)
                agent.packnet.prune_and_freeze(agent.ac.actor, task_idx)
                agent.reset_optimizers()
                for _ in range(int(cfg["packnet_retrain_steps"])):
                    if len(buffer) >= int(cfg["update_after"]):
                        metrics = agent.update(buffer)
                        step_2 += 1
                        if step_2 % train_log_freq == 0:
                            metrics.update(common_step_metrics(step_1, step_2, episode, task_idx))
                            logger.log(metrics, "train")
                agent.reset_optimizers()

            save_checkpoint(cfg, agent, logger, f"task{task_idx}_{task}")

        maybe_log_eval(
            logger,
            agent,
            pool,
            tasks,
            cfg,
            step_1,
            step_2,
            episode,
            len(tasks) - 1,
            "final_all_eval",
        )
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
