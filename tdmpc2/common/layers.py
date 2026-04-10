import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import from_modules
from copy import deepcopy


class Ensemble(nn.Module):
    """
    Vectorized ensemble of modules.
    """

    def __init__(self, modules, **kwargs):
        super().__init__()
        # combine_state_for_ensemble causes graph breaks
        self.params = from_modules(*modules, as_module=True)
        with self.params[0].data.to("meta").to_module(modules[0]):
            self.module = deepcopy(modules[0])
        self._repr = str(modules[0])
        self._n = len(modules)

    def __len__(self):
        return self._n

    def _call(self, params, *args, **kwargs):
        with params.to_module(self.module):
            return self.module(*args, **kwargs)

    def forward(self, *args, **kwargs):
        return torch.vmap(self._call, (0, None), randomness="different")(
            self.params, *args, **kwargs
        )

    def __repr__(self):
        return f"Vectorized {len(self)}x " + self._repr


class ShiftAug(nn.Module):
    """
    Random shift image augmentation.
    Adapted from https://github.com/facebookresearch/drqv2
    """

    def __init__(self, pad=3):
        super().__init__()
        self.pad = pad
        self.padding = tuple([self.pad] * 4)

    def forward(self, x):
        x = x.float()
        n, _, h, w = x.size()
        assert h == w
        x = F.pad(x, self.padding, "replicate")
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(
            -1.0 + eps, 1.0 - eps, h + 2 * self.pad, device=x.device, dtype=x.dtype
        )[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)
        shift = torch.randint(
            0, 2 * self.pad + 1, size=(n, 1, 1, 2), device=x.device, dtype=x.dtype
        )
        shift *= 2.0 / (h + 2 * self.pad)
        grid = base_grid + shift
        return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


class PixelPreprocess(nn.Module):
    """
    Normalizes pixel observations to [-0.5, 0.5].
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.div(255.0).sub(0.5)


class SimNorm(nn.Module):
    """
    Simplicial normalization.
    Adapted from https://arxiv.org/abs/2204.00616.
    """

    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.simnorm_dim

    def forward(self, x):
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shp)

    def __repr__(self):
        return f"SimNorm(dim={self.dim})"


class NormedLinear(nn.Linear):
    """
    Linear layer with LayerNorm, activation, and optionally dropout.
    """

    def __init__(self, *args, dropout=0.0, act=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ln = nn.LayerNorm(self.out_features)
        if act is None:
            act = nn.Mish(inplace=False)
        self.act = act
        self.dropout = nn.Dropout(dropout, inplace=False) if dropout else None

    def forward(self, x):
        x = super().forward(x)
        if self.dropout:
            x = self.dropout(x)
        return self.act(self.ln(x))

    def __repr__(self):
        repr_dropout = f", dropout={self.dropout.p}" if self.dropout else ""
        return (
            f"NormedLinear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}{repr_dropout}, "
            f"act={self.act.__class__.__name__})"
        )


def mlp(in_dim, mlp_dims, out_dim, act=None, dropout=0.0):
    """
    Basic building block of TD-MPC2.
    MLP with LayerNorm, Mish activations, and optionally dropout.
    """
    if isinstance(mlp_dims, int):
        mlp_dims = [mlp_dims]
    dims = [in_dim] + mlp_dims + [out_dim]
    mlp = nn.ModuleList()
    for i in range(len(dims) - 2):
        mlp.append(NormedLinear(dims[i], dims[i + 1], dropout=dropout * (i == 0)))
    mlp.append(
        NormedLinear(dims[-2], dims[-1], act=act)
        if act
        else nn.Linear(dims[-2], dims[-1])
    )
    return nn.Sequential(*mlp)


def conv(in_shape, num_channels, act=None):
    """
    Basic convolutional encoder for TD-MPC2 with raw image observations.
    4 layers of convolution with ReLU activations, followed by a linear layer.
    """
    assert in_shape[-1] == 64  # assumes rgb observations to be 64x64
    layers = [
        ShiftAug(),
        PixelPreprocess(),
        nn.Conv2d(in_shape[0], num_channels, 7, stride=2),
        nn.ReLU(inplace=False),
        nn.Conv2d(num_channels, num_channels, 5, stride=2),
        nn.ReLU(inplace=False),
        nn.Conv2d(num_channels, num_channels, 3, stride=2),
        nn.ReLU(inplace=False),
        nn.Conv2d(num_channels, num_channels, 3, stride=1),
        nn.Flatten(),
    ]
    if act:
        layers.append(act)
    return nn.Sequential(*layers)


def enc(cfg, out={}):
    """
    Returns a dictionary of encoders for each observation in the dict.
    """
    for k in cfg.obs_shape.keys():
        print("Creating encoder for observation key:", k)
        if k == "state":
            if getattr(cfg, "use_frame_flow", False):
                out[k] = StateFlareEncoder(cfg)
            else:
                out[k] = mlp(
                    cfg.obs_shape[k][0] + getattr(cfg, "encoder_task_dim", cfg.task_dim),
                    max(cfg.num_enc_layers - 1, 1) * [cfg.enc_dim],
                    cfg.latent_dim,
                    act=SimNorm(cfg),
                )
        elif k == "rgb":
            out[k] = conv(cfg.obs_shape[k], cfg.num_channels, act=SimNorm(cfg))
        else:
            raise NotImplementedError(
                f"Encoder for observation type {k} not implemented."
            )
    return nn.ModuleDict(out)


def api_model_conversion(target_state_dict, source_state_dict):
    """
    Converts a checkpoint from our old API to the new torch.compile compatible API.
    """
    # check whether checkpoint is already in the new format
    if "_detach_Qs_params.0.weight" in source_state_dict:
        return source_state_dict

    name_map = ["weight", "bias", "ln.weight", "ln.bias"]
    new_state_dict = dict()

    # rename keys
    for key, val in list(source_state_dict.items()):
        if key.startswith("_Qs."):
            num = key[len("_Qs.params.") :]
            new_key = str(int(num) // 4) + "." + name_map[int(num) % 4]
            new_total_key = "_Qs.params." + new_key
            del source_state_dict[key]
            new_state_dict[new_total_key] = val
            new_total_key = "_detach_Qs_params." + new_key
            new_state_dict[new_total_key] = val
        elif key.startswith("_target_Qs."):
            num = key[len("_target_Qs.params.") :]
            new_key = str(int(num) // 4) + "." + name_map[int(num) % 4]
            new_total_key = "_target_Qs_params." + new_key
            del source_state_dict[key]
            new_state_dict[new_total_key] = val

    # add batch_size and device from target_state_dict to new_state_dict
    for prefix in ("_Qs.", "_detach_Qs_", "_target_Qs_"):
        for key in ("__batch_size", "__device"):
            new_key = prefix + "params." + key
            new_state_dict[new_key] = target_state_dict[new_key]

    # check that every key in new_state_dict is in target_state_dict
    for key in new_state_dict.keys():
        assert key in target_state_dict, f"key {key} not in target_state_dict"
    # check that all Qs keys in target_state_dict are in new_state_dict
    for key in target_state_dict.keys():
        if "Qs" in key:
            assert key in new_state_dict, f"key {key} not in new_state_dict"
    # check that source_state_dict contains no Qs keys
    for key in source_state_dict.keys():
        assert "Qs" not in key, f"key {key} contains 'Qs'"

    # copy log_std_min and log_std_max from target_state_dict to new_state_dict
    new_state_dict["log_std_min"] = target_state_dict["log_std_min"]
    new_state_dict["log_std_dif"] = target_state_dict["log_std_dif"]
    if "_action_masks" in target_state_dict:
        new_state_dict["_action_masks"] = target_state_dict["_action_masks"]

    # copy new_state_dict to source_state_dict
    source_state_dict.update(new_state_dict)

    return source_state_dict


class StateFlareEncoder(nn.Module):
    """
    用于'state'观测的 Flare 编码器 (修改版)。

    它期望 'forward' 方法接收两个参数：
    1. obs: 完整的观测序列，形状 (T, B, D_obs)
    2. task: 批次任务，形状 (B, D_task)

    它返回一个融合后的特征向量，形状为 (B, latent_dim)。
    """

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        # self.k = cfg.horizon + 1
        self.task_dim = getattr(cfg, "encoder_task_dim", cfg.task_dim)
        self.single_state_dim = cfg.obs_shape["state"][0]
        self.enc_dim = cfg.enc_dim
        self.latent_dim = cfg.latent_dim

        # (B, single_state_dim + task_dim) -> (B, enc_dim)
        self.shared_mlp = mlp(
            self.single_state_dim + self.task_dim,
            max(cfg.num_enc_layers - 1, 1) * [cfg.enc_dim],
            cfg.enc_dim,
            act=SimNorm(cfg),
        )

        self.fc = mlp(
            2 * cfg.enc_dim,
            [cfg.enc_dim],
            self.latent_dim,
            act=SimNorm(cfg),
        )

    def forward(self, obs):
        """
        obs: (T, B, D_obs) - T 是轨迹长度 (k)
        task: (B, D_task)
        """
        assert self.cfg.frame_num == 2

        if obs.ndim == 2:
            tag_unsqueeze = True
            obs = obs.unsqueeze(0)
        elif obs.ndim != 3:
            raise ValueError(
                f"StateFlareEncoder.forward expect obs has the shape of 3D, but receive {tuple(obs.shape)}"
            )
        else:
            tag_unsqueeze = False

        # obs shape: (T, B, D_obs)
        T, B, D_obs = obs.shape

        assert (
            D_obs == self.single_state_dim + self.task_dim
        ), "输入 obs 维度与配置不匹配"

        # obs shape: (T+1, B, D_obs)
        obs = torch.cat([obs[0].unsqueeze(0), obs], dim=0)

        T += 1

        # (T, B, D_obs) -> (B, T, D_obs)
        obs_bt = obs.permute(1, 0, 2).contiguous()

        # (B, T, D_obs) -> (B*T, D_obs)
        obs_flat = obs_bt.reshape(B * T, self.single_state_dim + self.task_dim)

        # (B*T, D_obs) -> (B*T, enc_dim)
        latents_flat = self.shared_mlp(obs_flat)

        # (B*T, enc_dim) -> (B, T, enc_dim)
        latents = latents_flat.view(B, T, self.enc_dim)

        # latents_current: [z_1, ..., z_T-1] (形状 B, T-1, enc_dim)
        latents_current = latents[:, 1:, :]

        # latents_prev: [z_0, ..., z_T-2] (形状 B, T-1, enc_dim)
        latents_prev = latents[:, :-1, :]

        # latent_flow: [delta_1, ..., delta_T-1]
        latent_flow = latents_current - latents_prev.detach()

        pair = torch.cat([latents[:, 1:, :], latent_flow], dim=-1).contiguous()

        pair_flat = pair.view(B * (T - 1), 2 * self.enc_dim)
        out_flat = self.fc(pair_flat)
        output = out_flat.view(B, T - 1, self.latent_dim)
        assert output.shape == (B, T - 1, self.latent_dim)

        # (T-1, B, latent_dim)
        output = output.permute(1, 0, 2).contiguous()

        if tag_unsqueeze:
            output = output.squeeze(0)

        return output
