import torch
import torch.nn.functional as F
from tensordict import TensorDict


def soft_ce(pred, target, cfg):
    """Computes the cross entropy loss between predictions and soft targets."""
    pred = F.log_softmax(pred, dim=-1)
    target = two_hot(target, cfg)
    return -(target * pred).sum(-1, keepdim=True)  # [batch, 1]


def log_std(x, low, dif):
    return low + 0.5 * dif * (torch.tanh(x) + 1)


def gaussian_logprob(eps, log_std):
    """Compute Gaussian log probability."""
    residual = -0.5 * eps.pow(2) - log_std
    log_prob = residual - 0.9189385175704956
    return log_prob.sum(-1, keepdim=True)


def squash(mu, pi, log_pi):
    """Apply squashing function."""
    mu = torch.tanh(mu)
    pi = torch.tanh(pi)
    squashed_pi = torch.log(F.relu(1 - pi.pow(2)) + 1e-6)
    log_pi = log_pi - squashed_pi.sum(-1, keepdim=True)
    return mu, pi, log_pi


def int_to_one_hot(x, num_classes):
    """
    Converts an integer tensor to a one-hot tensor.
    Supports batched inputs.
    """
    one_hot = torch.zeros(*x.shape, num_classes, device=x.device)
    one_hot.scatter_(-1, x.unsqueeze(-1), 1)
    return one_hot


def symlog(x):
    """
    Symmetric logarithmic function.
    Adapted from https://github.com/danijar/dreamerv3.
    """
    return torch.sign(x) * torch.log(1 + torch.abs(x))


def symexp(x):
    """
    Symmetric exponential function.
    Adapted from https://github.com/danijar/dreamerv3.
    """
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


def two_hot(x, cfg):
    """Converts a batch of scalars to soft two-hot encoded targets for discrete regression."""
    if cfg.num_bins == 0:
        return x
    elif cfg.num_bins == 1:
        return symlog(x)
    x = torch.clamp(symlog(x), cfg.vmin, cfg.vmax - 1e-6).squeeze(1)
    bin_idx = torch.floor((x - cfg.vmin) / cfg.bin_size)
    bin_offset = ((x - cfg.vmin) / cfg.bin_size - bin_idx).unsqueeze(-1)
    soft_two_hot = torch.zeros(x.shape[0], cfg.num_bins, device=x.device, dtype=x.dtype)
    bin_idx = bin_idx.long()
    soft_two_hot = soft_two_hot.scatter(1, bin_idx.unsqueeze(1), 1 - bin_offset)
    soft_two_hot = soft_two_hot.scatter(
        1, (bin_idx.unsqueeze(1) + 1) % cfg.num_bins, bin_offset
    )
    return soft_two_hot


def two_hot_inv(x, cfg):
    """Converts a batch of soft two-hot encoded vectors to scalars."""
    if cfg.num_bins == 0:
        return x
    elif cfg.num_bins == 1:
        return symexp(x)
    dreg_bins = torch.linspace(
        cfg.vmin, cfg.vmax, cfg.num_bins, device=x.device, dtype=x.dtype
    )
    x = F.softmax(x, dim=-1)
    x = torch.sum(x * dreg_bins, dim=-1, keepdim=True)
    return symexp(x)


def gumbel_softmax_sample(p, temperature=1.0, dim=0):
    """Sample from the Gumbel-Softmax distribution."""
    logits = p.log()
    gumbels = (
        -torch.empty_like(logits, memory_format=torch.legacy_contiguous_format)
        .exponential_()
        .log()
    )  # ~Gumbel(0,1)
    gumbels = (logits + gumbels) / temperature  # ~Gumbel(logits,tau)
    y_soft = gumbels.softmax(dim)
    return y_soft.argmax(-1)


def termination_statistics(pred, target, eps=1e-9):
    """Compute episode termination statistics."""
    pred = pred.squeeze(-1)
    target = target.squeeze(-1)
    rate = target.sum() / len(target)
    tp = ((pred > 0.5) & (target == 1)).sum()
    fn = ((pred <= 0.5) & (target == 1)).sum()
    fp = ((pred > 0.5) & (target == 0)).sum()
    recall = tp / (tp + fn + eps)
    precision = tp / (tp + fp + eps)
    f1 = 2 * (precision * recall) / (precision + recall + eps)
    return TensorDict({"termination_rate": rate, "termination_f1": f1})


def decode_reward(pred_logits, cfg):
    """
    将 Reward Head 的 logits 还原为标量奖励值。
    对应你的 two_hot 编码逻辑。
    """
    # 1. 如果 bins 为 0 或 1，通常意味着直接回归（根据你的代码逻辑）
    if cfg.num_bins <= 1:
        # 如果训练时用了 symlog (cfg.num_bins == 1), 这里需要 symexp
        # 如果 cfg.num_bins == 0, 假设直接是原值
        return symexp(pred_logits) if cfg.num_bins == 1 else pred_logits

    # 2. 将 Logits 转换为概率分布 P(x)
    probs = F.softmax(pred_logits, dim=-1)  # [batch, num_bins]

    # 3. 重建 Bins (Support)
    # 你的 two_hot 逻辑是将 [vmin, vmax] 线性切分为 num_bins 份
    # 使用 linspace 生成对应的 symlog 值
    bins = torch.linspace(
        cfg.vmin,
        cfg.vmax,
        cfg.num_bins,
        device=pred_logits.device,
        dtype=pred_logits.dtype,
    )

    # 4. 计算期望值 (在 Symlog 空间)
    # E[z] = sum(p_i * z_i)
    expected_sym_reward = (probs * bins).sum(dim=-1, keepdim=True)

    # 5. 逆变换：从 Symlog 空间还原到原始奖励空间
    real_reward = symexp(expected_sym_reward)

    return real_reward
