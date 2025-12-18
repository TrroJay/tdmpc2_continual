import argparse
import torch
import numpy as np
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout, redirect_stderr


def is_mapping(x):
    return isinstance(x, Mapping) or (hasattr(x, "keys") and hasattr(x, "__getitem__"))


def is_sequence(x):
    return isinstance(x, Sequence) and not isinstance(x, (str, bytes, bytearray))


def shape_of(x):
    try:
        if hasattr(x, "shape"):
            return tuple(x.shape)
        return None
    except Exception:
        return None


# def summarize(x):
#     if isinstance(x, torch.Tensor):
#         return f"Tensor(shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}, numel={x.numel()})"
#     if isinstance(x, np.ndarray):
#         return f"ndarray(shape={x.shape}, dtype={x.dtype})"
#     return type(x).__name__


def summarize(x):
    if isinstance(x, torch.Tensor):
        return f"Tensor(shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}, numel={x.numel()})"
    if isinstance(x, np.ndarray):
        return f"ndarray(shape={x.shape}, dtype={x.dtype})"
    return type(x).__name__


def analyze_trajectories(data, stride=1, target_len=101):
    """
    分析轨迹数据：
    1. 识别数据结构（序列化 vs 扁平化）。
    2. 每隔 stride 个轨迹采样。
    3. 计算奖励和、Terminated状态、长度。
    """
    print("-" * 60)
    print(f"开始轨迹分析 (采样间隔: {stride}, 目标长度: {target_len})")

    # 1. 数据解包：处理嵌套的 buffer_data 结构
    if isinstance(data, dict) and "buffer_data" in data:
        print("检测到 'buffer_data' 包装，正在解包...")
        data = data["buffer_data"]

    # 2. 获取核心 Tensor
    # 兼容 TensorDict 和普通 Dict
    def get_item(obj, key):
        if hasattr(obj, "get"):
            return obj.get(key)  # Dict / TensorDict
        if hasattr(obj, "__getitem__"):
            try:
                return obj[key]
            except:
                return None
        return None

    reward = get_item(
        data, "reward"
    )  # get_item aims to get item from both dict and TensorDict
    terminated = get_item(data, "terminated")
    episode = get_item(data, "episode")

    if reward is None:
        print("错误：未在数据中找到 'reward' 字段，无法分析轨迹。")
        return

    # 确保是 CPU Tensor
    if isinstance(reward, torch.Tensor):
        reward = reward.cpu()
    if isinstance(terminated, torch.Tensor):
        terminated = terminated.cpu()
    if isinstance(episode, torch.Tensor):
        episode = episode.cpu()

    # 3. 根据数据形状选择分析策略

    # 策略 A: 序列化格式 [Episodes, Length, ...]
    # 这种格式下，数据已经按轨迹分好了
    if reward.ndim == 2:
        print("A")
        num_trajs = min(reward.shape[0], 1000)
        actual_len = reward.shape[1]
        print(f"模式识别: 序列化格式 (Shape: {reward.shape})")

        for i in range(0, num_trajs, stride):
            r_seq = reward[i]
            r_seq = r_seq[1:]
            # 如果 terminated 不存在，默认为 False
            t_seq = terminated[i] if terminated is not None else torch.zeros_like(r_seq)

            # 计算统计量
            r_sum = float(r_seq.sum())
            # 只要轨迹中任意一步是 terminated，就认为该轨迹终止了
            is_terminated = bool(t_seq.any())
            # 如果是序列化格式，通常长度是固定的，但有效长度可能由 mask 决定
            # 这里简单返回 Tensor 长度

            print(
                f"轨迹序号 [{i}]: 长度={actual_len}, 奖励总和={r_sum:.4f}, Terminated={is_terminated}"
            )

    # 策略 B: 扁平格式 [N, ...] 且包含 Episode ID
    # 这是 TD-MPC2 在线 Buffer 的常见格式，支持变长轨迹
    elif episode is not None:
        print(f"模式识别: 扁平格式 (含 Episode ID, 总步数: {reward.shape[0]})")
        episode = episode.flatten()  # episode(N,) unchanged
        print("Flattened episode shape:", episode.shape)
        print("head five:", episode[:5].tolist())
        # 获取所有唯一的 episode ID 并排序
        unique_ids = torch.unique(episode).sort()[0]
        print(f"检测到 {len(unique_ids)} 条不同轨迹。")
        print(f"unique_ids: {unique_ids.tolist()}")
        print(f"episode head five: {episode[:5].tolist()}{episode[-5:].tolist()}")

        for i in range(0, 100, 1):  # stride = 5
            eid = unique_ids[i].item()
            mask = episode == eid

            r_seq = reward[mask]
            # print(f"r_seq head five: {r_seq[:5].tolist()}{r_seq[-5:].tolist()}")
            r_seq = r_seq[1:]
            t_seq = (
                terminated[mask] if terminated is not None else torch.zeros_like(r_seq)
            )

            r_sum = float(r_seq.sum())
            is_terminated = bool(t_seq.any())
            length = r_seq.shape[0]

            print(
                f"轨迹序号 [{int(eid)}]: 长度={length}, 奖励总和={r_sum:.4f}, Terminated={is_terminated}"
            )

    # 策略 C: 扁平格式 [N, ...] 但没有 Episode ID
    # 按照用户要求的 101 长度强制切分
    else:
        print(f"模式识别: 扁平格式 (无 ID, 强制按长度 {target_len} 切分)")
        total_steps = reward.shape[0]
        # 计算切分后的轨迹数量
        num_chunks = (total_steps + target_len - 1) // target_len

        for i in range(0, num_chunks, stride):
            start = i * target_len
            end = min(start + target_len, total_steps)

            r_seq = reward[start:end]
            t_seq = (
                terminated[start:end]
                if terminated is not None
                else torch.zeros_like(r_seq)
            )

            r_sum = float(r_seq.sum())
            is_terminated = bool(t_seq.any())
            length = end - start

            print(
                f"轨迹序号 [{i}] (索引 {start}-{end}): 长度={length}, 奖励总和={r_sum:.4f}, Terminated={is_terminated}"
            )

    print("-" * 60)


def analyze_task_emb(tensor):
    """专门分析 Task Embedding Tensor"""
    # 简单的形状检查，防止对不相关的 tensor 报错

    print("\n" + "=" * 60)
    print(f"*** 发现 Task Embedding Tensor (Key匹配, Shape: {tensor.shape}) ***")

    # 确保在 CPU 上计算
    t = tensor.float().cpu()

    # 1. 按维度求平均 (Mean over tasks for each dimension) -> (64,)
    mean_dim = t.mean(dim=0)
    std_dim = t.std(dim=0)

    # 2. Embedding 模长
    norms = t.norm(dim=1)

    print(f"1. 64维按维度求平均 (Mean vector):")
    # 格式化打印，避免一行太长
    mean_list = mean_dim.tolist()
    print(f"   [{', '.join(f'{x:.4f}' for x in mean_list[:8])}, ... (共64维)]")
    print(
        f"   统计: Min={mean_dim.min().item():.4f}, Max={mean_dim.max().item():.4f}, Mean={mean_dim.mean().item():.4f}"
    )

    print(f"2. 维度标准差 (Std vector):")
    print(
        f"   统计: Min={std_dim.min().item():.4f}, Max={std_dim.max().item():.4f}, Mean={std_dim.mean().item():.4f}"
    )

    print(f"3. Embedding 模长统计 (Norms of {t.shape[0]} vectors):")
    print(f"   Mean: {norms.mean().item():.4f}, Std: {norms.std().item():.4f}")
    print(f"   Min:  {norms.min().item():.4f}, Max: {norms.max().item():.4f}")

    print("=" * 60 + "\n")


def inspect(
    obj,
    prefix="",
    depth=0,
    max_depth=5,
    limit=100,
    print_values=False,
    value_numel_thresh=32,
):
    indent = "  " * depth
    if depth > max_depth:
        print(f"{indent}{prefix} <max_depth reached>")
        return
    try:
        if is_mapping(obj):
            keys = list(obj.keys())
            print(f"{indent}{prefix} Mapping(len={len(keys)})")
            for i, k in enumerate(keys[:limit]):
                try:
                    v = obj[k]
                except Exception as e:
                    print(f"{indent}  [{k}] <unreadable: {e}>")
                    continue

                if "_task_emb.weight" in str(k) and isinstance(v, torch.Tensor):
                    analyze_task_emb(v)

                head = f"{indent}  [{k}] -> {summarize(v)}"
                shp = shape_of(v)
                print(head + (f", shape={shp}" if shp else ""))
                inspect(
                    v,
                    prefix=f"[{k}]",
                    depth=depth + 1,
                    max_depth=max_depth,
                    limit=limit,
                    print_values=print_values,
                    value_numel_thresh=value_numel_thresh,
                )
            if len(keys) > limit:
                print(f"{indent}  ... {len(keys)-limit} more keys")
        elif is_sequence(obj):
            print(f"{indent}{prefix} Sequence(len={len(obj)})")
            for i, v in enumerate(obj[:limit]):
                head = f"{indent}  [{i}] -> {summarize(v)}"
                shp = shape_of(v)
                print(head + (f", shape={shp}" if shp else ""))
                inspect(
                    v,
                    prefix=f"[{i}]",
                    depth=depth + 1,
                    max_depth=max_depth,
                    limit=limit,
                    print_values=print_values,
                    value_numel_thresh=value_numel_thresh,
                )
            if len(obj) > limit:
                print(f"{indent}  ... {len(obj)-limit} more items")
        elif isinstance(obj, (torch.Tensor, np.ndarray)):
            if (
                print_values
                and getattr(obj, "numel", lambda: 0)() <= value_numel_thresh
            ):
                print(f"{indent}{prefix} value: {obj}")
        else:
            # 普通对象，尝试枚举可读属性
            attrs = [a for a in dir(obj) if not a.startswith("_")]
            print(f"{indent}{prefix} Object({type(obj).__name__}), attrs={len(attrs)}")
    except Exception as e:
        print(f"{indent}{prefix} <error during inspect: {e}>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--path",
        default="/root/bayes-tmp/liaoyuan/tdmpc2_continual_diff/tdmpc2/logs/mt2-hammer-faucet/1/mt2-hammer-faucet/models/final.pt",
        help=".pt 文件路径",
    )
    # ap.add_argument("--path", default='logs/chunk_0.pt', help=".pt 文件路径")
    ap.add_argument("--max-depth", type=int, default=10, help="递归最大深度")
    ap.add_argument("--limit", type=int, default=100, help="每层最多打印条目数")
    ap.add_argument("--print-values", action="store_true", help="小张量打印具体数值")
    ap.add_argument(
        "--value-numel-thresh", type=int, default=32, help="打印数值的元素数阈值"
    )
    args = ap.parse_args()

    with open(
        "pt_info/agent_mt2-hammer-faucet_mt2-hammer-faucet.log", "w"
    ) as f, redirect_stdout(f), redirect_stderr(f):
        print(f"正在加载文件: {args.path}")
        try:
            obj = torch.load(args.path, map_location="cpu", weights_only=False)
            print("root:", summarize(obj))

            # 执行你要求的轨迹分析
            analyze_trajectories(obj, stride=1, target_len=101)

            print("\n=== 原始结构概览 ===")
            inspect(
                obj,
                max_depth=args.max_depth,
                limit=args.limit,
                print_values=args.print_values,
                value_numel_thresh=args.value_numel_thresh,
            )
        except Exception as e:
            print(f"加载或分析失败: {e}")
            import traceback

            traceback.print_exc()


if __name__ == "__main__":
    main()
