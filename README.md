# TD-MPC2 持续强化学习

本仓库基于 [TD-MPC2](https://www.tdmpc2.com)，在 Meta-World V3 上研究顺序学习、经验回放与策略更新。训练入口是 [train.py](tdmpc2/train.py)。建议先对照 **CW10 实验 14 和 17 的 Reservoir 版本**。这两份 YAML 除实验名外只差轨迹筛选策略，适合用来理解回放代码。实验编号沿用历史记录，不代表效果排名。

## 运行前检查

从仓库根目录进入 `tdmpc2/`，以下命令均在该目录执行。训练需要 CUDA，入口默认使用 EGL，并显式设置 `MUJOCO_EGL_DEVICE_ID=0`。在多卡机器上请先检查可见设备与渲染设备的对应关系。

- 优先使用原实验环境。[环境清单](docker/environment.yaml) 沿用上游版本，固定了 `gymnasium==0.29.1`，而 [本地 Meta-World 3.0.0](tdmpc2/Metaworld/pyproject.toml) 要求 `gymnasium>=1.1`。该清单不能直接作为已验证的复现环境。若使用仓库内的环境源码，可在兼容的独立环境中执行 `python -m pip install -e ./Metaworld`。
- 训练依赖 PyTorch、TorchRL、TensorDict、Hydra、Hydra Submitit Launcher、Gymnasium、MuJoCo、Meta-World 等。下面的检查只验证主要依赖、设备和配置解析，不启动训练。

```bash
cd tdmpc2
python -c "import torch, torchrl, tensordict, hydra, gymnasium, metaworld; from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE; print(torch.cuda.is_available(), metaworld.__file__)"
python train.py --config-name=config_online_continual_cw10_14_topk_3loss --cfg job
```

### 启动实验

```bash
# CW10，世界模型评分 Top-K
python train.py --config-name=config_online_continual_cw10_14_topk_3loss seed=1

# CW10，随机抽取同样数量的候选轨迹
python train.py --config-name=config_online_continual_cw10_17_reservoir_limited seed=1

# CW20，按任务更新部分嵌入
python train.py --config-name=config_online_continual_cw20_7_em_froz seed=1
```

[解析器](tdmpc2/common/parser.py) 将输出写到启动目录下的 `logs/<task>/<seed>/<exp_name>/`。相同参数会复用目录。试跑时可追加 `exp_name=local_test`，避免覆盖已有记录。

默认关闭 W&B，训练无需填写个人账号。若要同步，先在本机登录，再向训练命令追加 `enable_wandb=true wandb_entity=YOUR_TEAM wandb_project=YOUR_PROJECT`。账号与密钥请保留在本机。独立的 [SAC 对照脚本](tdmpc2/algorithm/) 默认也关闭上传，如需启用请用 `--track` 并提供自己的 `--wandb-project-name` 和 `--wandb-entity`。

### 旧入口的限制

- `python train.py` 默认读取 `config_online.yaml`。该单任务配置没有入口直接读取的 `continual_learning` 字段。使用单任务配置时显式追加 `+continual_learning=false`。如需加载预训练模型，启用 `with_agent=true` 时还要传入 `agent_path`。
- [evaluate.py](tdmpc2/evaluate.py) 仍使用上游默认的 `config.yaml`，该文件已移除。持续学习实验的评估由 Trainer 在训练中执行，优先查看其 CSV。独立评估前需显式指定匹配的配置目录、配置名和模型文件，并核对策略分支及任务索引。
- 当前 [环境工厂](tdmpc2/envs/__init__.py) 只创建 Meta-World 环境。旧单任务序列和虚拟训练入口已移除。部分旧配置仍含 `online_virtual_learning`，但 `continual_learning=true` 优先选择持续学习 Trainer。

## 如何读训练流程

1. [任务定义](tdmpc2/common/__init__.py) 给出任务顺序。CW20 将 CW10 的序列重复两次，分析时按任务索引区分两轮。[环境封装](tdmpc2/envs/metaworld.py) 使用目标可见的状态观测，每次动作执行两步，外层每回合限 100 步。
2. [OnlineContinualTrainer.train](tdmpc2/trainer/online_continual_trainer.py) 按 `continual_learning_exp` 选择训练方法。以实验 14 为例，每个任务先进行 200,000 步在线训练，然后进行 50,000 步全局更新。核对预算时关注 `s_steps`、`glob_steps` 和 `update_steps`。
3. [Replay](tdmpc2/trainer/continual_trainer/replay.py) 管理当前任务和全局缓冲区。实验 14 对动力学误差、奖励误差、Q 不确定性分别排名，按 0.2、0.4、0.4 加权，最多选 500 条轨迹。默认先转入全局缓冲区再训练。配置为 `mixed_before_transfer` 时，先混合采样训练再转入。
4. [更新逻辑](tdmpc2/tdmpc2_agent/update.py) 决定不同损失使用哪些样本。在普通 `dynamic_maintain` 模式中，`dynamic_maintain_full_update=false` 将策略更新限制为当前任务样本。网络和规划分别见 [world_model.py](tdmpc2/common/world_model.py) 与 [planning.py](tdmpc2/tdmpc2_agent/planning.py)。
5. [Logger](tdmpc2/common/logger.py) 记录评估与检查点。全局策略可分别用 MPC 和直接策略评估，比较结果时应使用一致的评估方式。

## 配置索引

[config/](tdmpc2/config/) 保留各次实验的完整 YAML，文件名与 `exp_name` 可能不同。下表中的 CW10 和 CW20 文件名均省略前缀 `config_online_continual_` 和扩展名 `.yaml`。另有早期 CW10 配置 `config_online_continual.yaml` 和单任务配置 `config_online.yaml`。

| CW10 文件名后缀 | 用途 |
|---|---|
| `cw10_6_*` | 比较前 N 条、首尾、随机、按回报分层等策略及不同缓冲区容量 |
| `cw10_8_3loss`、`cw10_9_maxq_limited` | 早期对照，分别采用随机抽样和按回报分层 |
| `cw10_10_*` 至 `cw10_13_*` | Top-K，比较合并时机与全局阶段是否更新世界模型 |
| `cw10_14_topk_3loss` | 双阶段 Top-K。另有 `_pi_current` 版本 |
| `cw10_15_one_policy_wm_topk` | 两阶段共用一套策略。另有 `_pi_current` 版本 |
| `cw10_16_finetune_no_replay` | 顺序微调，不使用全局回放 |
| `cw10_16_single_stage_reset_per_task` | 每任务独立训练，生成单任务基线 |
| `cw10_17_reservoir_limited` | 在每个任务结束时随机无放回抽取候选轨迹 |
| `cw10_17_perfect_memory_pi_current` | 大容量缓冲区，策略更新只使用当前任务样本 |
| `cw10_18_dual_q_topk_3loss` | 区分单任务 Q 和全局 Q，单任务阶段的历史样本仅用于世界模型回放 |

| CW20 文件名后缀 | 用途 |
|---|---|
| `cw20`、`cw20_5_em` | 早期完整流程和关闭任务嵌入的版本 |
| `cw20_6_buff`、`cw20_7_em_froz` | 分离模型与输出头嵌入，维度分别为 64/64 和 96/96 |
| `cw20_2`、`cw20_3`、`cw20_4` | 无全局阶段、逐任务重置、无全局阶段但使用策略回放 |
| `cw20_5_em_full_*` | 比较嵌入维度分配及编码器是否接收任务信息 |

后两行的六份 CW20 配置在 [config/continual/](tdmpc2/config/continual/) 中。选择它们时显式传入 `--config-path=config/continual` 和对应的 `--config-name`。

## 输出与分析

| 实验目录内的文件 | 用途 |
|---|---|
| `continual_eval.csv` | 各阶段逐任务评估。用任务索引、阶段和步数定位记录 |
| `continual_metrics.csv`、`continual_metrics_per_task.csv` | 启用持续学习指标计算时的汇总及逐任务结果 |
| `original_tdmpc2_per_task.csv` | 实验 16 独立重置基线 |
| `checkpoints/stage_final/agent_final.pt` | 调用 Logger.finish 并开启模型保存时的最终权重 |
| `checkpoints/single_stage_task_XX/` | 开启阶段保存时，单任务训练结束、合并全局回放前的快照 |

单策略实验 15 的恢复入口为 `resume_single_stage_checkpoint`。传入阶段目录，保留同阶段的 `meta.json`、模型、当前任务缓冲区和合并前的全局缓冲区。完整恢复路径见 `_load_single_stage_checkpoint`，不要把最终权重当作完整阶段快照。

### 指标口径

当前仓库不含历史分析目录和原始训练日志。训练中的指标由 [Logger.compute_and_save_continual_metrics](tdmpc2/common/logger.py) 计算。默认按步数排序，取最后 5 行评估记录中的有效成功率计算最终表现。遗忘量为任务活跃期间最后 5 个有效成功率的均值减去最终成功率。

计算归一化前向迁移需要独立训练基线，可在启动命令中追加 `+continual_baseline_csv=/path/to/original_tdmpc2_per_task.csv`。缺少基线或基线成功率为 1 时，对应的归一化结果为空。

**CW20 注意事项**　原始 CSV 用任务索引区分两轮同名任务，但当前汇总函数以任务名称作为字典键，可能合并两轮结果。逐轮比较时请按 `continual_eval.csv` 中的任务索引核对。

## 来源与许可

本项目基于 Nicklas Hansen、Hao Su 和 Xiaolong Wang 的 TD-MPC2。保留上游 [MIT 许可证](LICENSE) 和 [Meta-World 许可证](tdmpc2/Metaworld/LICENSE)。

```
@inproceedings{hansen2024tdmpc2,
  title={TD-MPC2: Scalable, Robust World Models for Continuous Control},
  author={Nicklas Hansen and Hao Su and Xiaolong Wang},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024}
}
```

原始 TD-MPC 论文

```
@inproceedings{hansen2022tdmpc,
  title={Temporal Difference Learning for Model Predictive Control},
  author={Nicklas Hansen and Xiaolong Wang and Hao Su},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2022}
}
```
