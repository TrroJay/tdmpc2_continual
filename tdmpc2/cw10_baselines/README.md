# CW10 PyTorch SAC Baselines

This package contains PyTorch SAC baselines for CW10 using the local MetaWorld v3 task names. It is intentionally isolated from the TD-MPC2 training code.

## Scope

The runner writes logs to `logs/CW10_SAC/<method>/<seed>/<config>/` and logs WandB metrics with explicit `step`, `step_1`, `step_2`, and `cl_total_steps` fields.

Default configs use `steps_per_task: 1000000` because these are model-free SAC baselines.

## Methods

```bash
python -m cw10_baselines.train_cl --config cw10_sac_finetune seed=0
python -m cw10_baselines.train_cl --config cw10_sac_reservoir seed=0
python -m cw10_baselines.train_cl --config cw10_sac_ewc seed=0
python -m cw10_baselines.train_cl --config cw10_sac_packnet seed=0
python -m cw10_baselines.train_mtl --config cw10_sac_mtl_popart seed=0
python -m cw10_baselines.train_single --config cw10_sac_single_oracle seed=0
```

For smoke tests, override the budget at runtime:

```bash
python -m cw10_baselines.train_cl --config cw10_sac_finetune seed=0 steps_per_task=1000 eval_episodes=1 enable_wandb=false
```

## Task Mapping

Official Continual World CW10 v1 names are mapped to the local MetaWorld v3 `mw-*` names:

```text
hammer-v1 -> mw-hammer
push-wall-v1 -> mw-push-wall
faucet-close-v1 -> mw-faucet-close
push-back-v1 -> mw-push-back
stick-pull-v1 -> mw-stick-pull
handle-press-side-v1 -> mw-handle-press-side
push-v1 -> mw-push
shelf-place-v1 -> mw-shelf-place
window-close-v1 -> mw-window-close
peg-unplug-side-v1 -> mw-peg-unplug-side
```

