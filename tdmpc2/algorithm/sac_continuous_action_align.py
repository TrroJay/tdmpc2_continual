# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/sac/#sac_continuous_actionpy
import os
import random
import time
from dataclasses import dataclass
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.utils.tensorboard.writer import SummaryWriter

from buffers import ReplayBuffer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: Optional[str] = None
    """the wandb's project name"""
    wandb_entity: Optional[str] = None
    """the entity (team) of wandb's project"""
    wandb_group: Optional[str] = None
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    env_id: str = "hammer-v3"
    """the environment id of the task"""
    total_timesteps: int = 2000_000
    """total timesteps of the experiments"""
    num_envs: int = 4
    """the number of parallel game environments"""
    buffer_size: int = int(2e6)
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient (default: 0.005)"""
    batch_size: int = 256
    """the batch size of sample from the reply memory"""
    learning_starts: int = int(5e3)  # 5e3
    """timestep to start learning"""
    policy_lr: float = 3e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 1e-3
    """the learning rate of the Q network network optimizer"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    target_network_frequency: int = 1  # Denis Yarats' implementation delays this by 2.
    """the frequency of updates for the target nerworks"""
    alpha: float = 0.2
    """Entropy regularization coefficient."""
    autotune: bool = True
    """automatic tuning of the entropy coefficient"""

    # add more arguments
    num_q_networks: int = 5
    """the number of Q networks to use"""


# ALGO LOGIC: initialize agent here:
class SoftQNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.fc1 = nn.Linear(
            np.array(env.single_observation_space.shape).prod()
            + np.prod(env.single_action_space.shape),
            512,
        )
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 1)

    def forward(self, x, a):
        x = torch.cat([x, a], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


LOG_STD_MAX = 2
LOG_STD_MIN = -5


class Actor(nn.Module):
    def __init__(self, env):
        super().__init__()
        # 256
        self.fc1 = nn.Linear(np.array(env.single_observation_space.shape).prod(), 512)
        self.fc2 = nn.Linear(512, 512)
        # 256
        self.fc_mean = nn.Linear(512, np.prod(env.single_action_space.shape))
        self.fc_logstd = nn.Linear(512, np.prod(env.single_action_space.shape))
        # action rescaling
        self.register_buffer(
            "action_scale",
            torch.tensor(
                (env.single_action_space.high - env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor(
                (env.single_action_space.high + env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (
            log_std + 1
        )  # From SpinUp / Denis Yarats

        return mean, log_std

    def get_action(self, x):
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # for reparameterization trick (mean + std * N(0,1))
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        # Enforcing Action Bound
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


import numpy as np
import gymnasium as gym
from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE


class MetaWorldAdapter(gym.Wrapper):
    def __init__(self, env, seed):
        super().__init__(env)
        self.env = env
        self.camera_name = "corner2"
        try:
            self.env.model.cam_pos[2] = [0.75, 0.075, 0.7]
        except AttributeError:
            pass  # 某些版本可能没有 model 属性
        self.env._freeze_rand_vec = False
        self._seed = seed

    def reset(self, seed=None, **kwargs):
        if seed is not None:
            self._seed = seed
        self.env.seed(self._seed)
        obs = self.env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]

        obs = obs.astype(np.float32)
        self.env.step(np.zeros(self.env.action_space.shape))
        return obs, {}

    def step(self, action):
        reward = 0
        # 保留原有的 Action Repeat = 2 逻辑
        for _ in range(2):
            # MetaWorld step 返回: obs, reward, done, info
            step_result = self.env.step(action.copy())
            if len(step_result) == 4:
                obs, r, done, info = step_result
                truncated = False
            else:
                obs, r, terminated, truncated, info = step_result
                done = terminated or truncated

            reward += r
            if done:
                break

        obs = obs.astype(np.float32)

        return obs, reward, done, False, info


def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if env_id.startswith("mw-"):
            # 解析任务名: mw-hammer -> hammer-v3-goal-observable
            task_name = env_id.split("-", 1)[-1] + "-v3-goal-observable"
            if task_name not in ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE:
                raise ValueError(f"Unknown MetaWorld task: {task_name}")

            env = ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[task_name]()
            env = MetaWorldAdapter(env, seed)
            env = gym.wrappers.TimeLimit(env, max_episode_steps=100)  # 注意这里是 100
        else:
            env = gym.make(env_id)

        env = gym.wrappers.RecordEpisodeStatistics(env)
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        env.action_space.seed(seed)
        return env

    return thunk


if __name__ == "__main__":

    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
            group=args.wandb_group,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    # SyncVectorEnv means that many environments are run in the same process, which is faster for small n_envs
    envs = gym.vector.SyncVectorEnv(
        [
            make_env(args.env_id, args.seed + i, i, args.capture_video, run_name)
            for i in range(args.num_envs)
        ]
    )
    eval_env = make_env(args.env_id, args.seed + 1000, 0, False, run_name)()

    assert isinstance(
        envs.single_action_space, gym.spaces.Box
    ), "only continuous action space is supported"

    max_action = float(envs.single_action_space.high[0])

    actor = Actor(envs).to(device)
    q_networks = nn.ModuleList(
        [SoftQNetwork(envs).to(device) for _ in range(args.num_q_networks)]
    )
    q_targets = nn.ModuleList(
        [SoftQNetwork(envs).to(device) for _ in range(args.num_q_networks)]
    )
    # Initialize targets and optimizer
    q_params = []
    for q, q_target in zip(q_networks, q_targets):
        q_target.load_state_dict(q.state_dict())
        q_params.extend(list(q.parameters()))

    q_optimizer = optim.Adam(q_params, lr=args.q_lr)
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.policy_lr)

    # Automatic entropy tuning
    if args.autotune:
        target_entropy = -torch.prod(
            torch.Tensor(envs.single_action_space.shape).to(device)
        ).item()
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=args.q_lr)
    else:
        alpha = args.alpha

    envs.single_observation_space.dtype = np.float32
    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        n_envs=args.num_envs,
        handle_timeout_termination=False,
    )
    start_time = time.time()

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)
    for global_step in range(args.total_timesteps):
        if global_step % 10000 == 0:
            actor.eval()
            eval_episodic_returns = []
            eval_successes = []
            for eval_idx in range(20):
                eval_obs, _ = eval_env.reset(seed=args.seed + 1000 + eval_idx)
                eval_done = False
                eval_episodic_return = 0
                eval_success = 0
                while not eval_done:
                    with torch.no_grad():
                        _, _, eval_action = actor.get_action(
                            torch.Tensor(eval_obs).unsqueeze(0).to(device)
                        )
                    eval_action = eval_action.cpu().numpy()[0]
                    (
                        eval_next_obs,
                        eval_reward,
                        eval_terminated,
                        eval_truncated,
                        eval_info,
                    ) = eval_env.step(eval_action)
                    eval_episodic_return += eval_reward
                    if "success" in eval_info:
                        eval_success = max(eval_success, eval_info["success"])
                    eval_done = eval_terminated or eval_truncated
                    eval_obs = eval_next_obs
                eval_episodic_returns.append(eval_episodic_return)
                eval_successes.append(eval_success)

            writer.add_scalar(
                "eval/episodic_return", np.mean(eval_episodic_returns), global_step
            )
            writer.add_scalar(
                "eval/episode_success", np.mean(eval_successes), global_step
            )
            print(
                f"Eval at step {global_step}: return={np.mean(eval_episodic_returns):.2f}, success={np.mean(eval_successes):.2f}"
            )
            actor.train()

        # ALGO LOGIC: put action logic here
        if global_step < args.learning_starts:
            actions = np.array(
                [envs.single_action_space.sample() for _ in range(envs.num_envs)]
            )
        else:
            actions, _, _ = actor.get_action(torch.Tensor(obs).to(device))
            actions = actions.detach().cpu().numpy()

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if "episode" in infos:
            # print("into:", infos, infos["episode"])
            info = infos["episode"]
            if info is not None:
                # print(f"global_step={global_step}, episodic_return={info['r'][0]}")
                writer.add_scalar("charts/episodic_return", info["r"][0], global_step)
                writer.add_scalar("charts/episodic_length", info["l"][0], global_step)

        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                #     real_next_obs[idx] = infos["final_observation"][idx]
                if "final_observation" in infos:
                    real_next_obs[idx] = infos["final_observation"][idx]
                elif (
                    "final_info" in infos
                    and infos["final_info"][idx] is not None
                    and "final_observation" in infos["final_info"][idx]
                ):
                    # 备选：尝试从 final_info 中获取 (某些旧版本或特定 Wrapper 组合的行为)
                    real_next_obs[idx] = infos["final_info"][idx]["final_observation"]
                else:
                    # 如果都找不到，保持使用 next_obs (虽然是 reset 后的帧，但能防止崩溃)
                    pass
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
            data = rb.sample(args.batch_size)
            with torch.no_grad():
                next_state_actions, next_state_log_pi, _ = actor.get_action(
                    data.next_observations
                )
                next_q_targets = torch.stack(
                    [
                        q_target(data.next_observations, next_state_actions)
                        for q_target in q_targets
                    ]
                )
                min_qf_next_target, _ = torch.min(next_q_targets, dim=0)

                next_q_value = data.rewards.flatten() + (
                    1 - data.dones.flatten()
                ) * args.gamma * (min_qf_next_target).view(-1)

            qf_loss = 0
            q_values_list = []  # For logging
            for q_net in q_networks:
                q_val = q_net(data.observations, data.actions).view(-1)
                q_values_list.append(q_val)
                qf_loss += F.mse_loss(q_val, next_q_value)

            # optimize the model
            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            if global_step % args.policy_frequency == 0:  # TD 3 Delayed update support
                for _ in range(
                    args.policy_frequency
                ):  # compensate for the delay by doing 'actor_update_interval' instead of 1
                    pi, log_pi, _ = actor.get_action(data.observations)

                    q_pi_values = torch.stack(
                        [q_net(data.observations, pi) for q_net in q_networks]
                    )
                    min_qf_pi, _ = torch.min(q_pi_values, dim=0)
                    actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()

                    if args.autotune:
                        with torch.no_grad():
                            _, log_pi, _ = actor.get_action(data.observations)
                        alpha_loss = (
                            -log_alpha.exp() * (log_pi + target_entropy)
                        ).mean()

                        a_optimizer.zero_grad()
                        alpha_loss.backward()
                        a_optimizer.step()
                        alpha = log_alpha.exp().item()

            # update the target networks
            if global_step % args.target_network_frequency == 0:
                for q_net, q_target in zip(q_networks, q_targets):
                    for param, target_param in zip(
                        q_net.parameters(), q_target.parameters()
                    ):
                        target_param.data.copy_(
                            args.tau * param.data + (1 - args.tau) * target_param.data
                        )

            if global_step % 100 == 0:
                writer.add_scalar(
                    "losses/qf1_values", q_values_list[0].mean().item(), global_step
                )
                writer.add_scalar(
                    "losses/qf2_values", q_values_list[1].mean().item(), global_step
                )
                writer.add_scalar(
                    "losses/qf_values_avg",
                    torch.stack(q_values_list).mean().item(),
                    global_step,
                )

                writer.add_scalar("losses/qf_loss", qf_loss.item() / 2.0, global_step)
                writer.add_scalar("losses/actor_loss", actor_loss.item(), global_step)
                writer.add_scalar("losses/alpha", alpha, global_step)
                # print("SPS:", int(global_step / (time.time() - start_time)))
                writer.add_scalar(
                    "charts/SPS",
                    int(global_step / (time.time() - start_time)),
                    global_step,
                )
                if args.autotune:
                    writer.add_scalar(
                        "losses/alpha_loss", alpha_loss.item(), global_step
                    )

    envs.close()
    writer.close()
