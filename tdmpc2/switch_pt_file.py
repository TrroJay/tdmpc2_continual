import argparse
import torch
import numpy as np
from tensordict import TensorDict

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="buffer_*.pt 路径（OnlineTrainer 保存的快照）")
    ap.add_argument("--target-len", type=int, default=101,
                    help="时间维长度（步数+1），例如 mt80=101, mt30=501")
    ap.add_argument("--save", required=True, help="导出文件路径，比如 data_shard.pt")
    ap.add_argument("--wrap-with-meta", action="store_true",default=True,
                    help="将导出结果包装成包含元信息的 dict（包含原文件的 num_eps/capacity/step/cfg 等）")
    args = ap.parse_args()

    root = torch.load(args.path, map_location="cpu", weights_only=False)
    td = root["buffer_data"]
    obs = td["obs"]           # (N, obs_dim)
    act = td["action"]        # (N, act_dim)
    rew = td["reward"]        # (N,)
    ter = td["terminated"]    # (N,)
    epi = td["episode"].to(torch.long)  # (N,)

    order = torch.argsort(epi, stable=True)
    epi_sorted = epi[order]
    splits = torch.where(epi_sorted[1:] != epi_sorted[:-1])[0] + 1
    groups = torch.tensor_split(order, splits.tolist())

    kept = []
    for g in groups:
        # 要求：长度匹配 target_len 且首条为“初始行”（动作含 NaN）
        if g.numel() != args.target_len:
            continue
        first_a = act[g[0]]
        if not torch.isnan(first_a).any():
            continue
        kept.append(g)

    if len(kept) == 0:
        raise RuntimeError(
            "没有找到满足 target-len 且首行 NaN 动作的轨迹；无法导出步数+1的序列。"
            "请检查在线缓冲是否保留了初始观测行，或调整 --target-len。"
        )

    E = len(kept)
    obs_dim = obs.shape[1]
    act_dim = act.shape[1]
    L = args.target_len

    obs_out = torch.empty(E, L, obs_dim, dtype=obs.dtype)
    act_out = torch.empty(E, L, act_dim, dtype=act.dtype)
    rew_out = torch.empty(E, L, dtype=rew.dtype)
    ter_out = torch.empty(E, L, dtype=ter.dtype)

    for e, g in enumerate(kept):
        obs_out[e] = obs[g]
        act_out[e] = act[g]
        rew_out[e] = rew[g]
        ter_out[e] = ter[g]

    seq_td = TensorDict(
        {
            "obs": obs_out,
            "action": act_out,
            "reward": rew_out,
            "terminated": ter_out,
        },
        batch_size=(E, L),
    )

    if args.wrap_with_meta:
        # 组装包含元信息的字典；不再携带原始的扁平 buffer 以避免重复占用空间
        out = {
            "buffer_data": seq_td,  # 按轨迹对齐后的数据
            "num_eps": int(root.get("num_eps", E)),
            "capacity": int(root.get("capacity", E * L)),
            "step": int(root.get("step", 0)),
            "cfg": root.get("cfg", None),
            "storage_device": root.get("storage_device", "cpu"),
            "meta": {
                "note": "converted from transition-major buffer to episode-major sequences",
                "source_path": args.path,
                "target_len": L,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "kept_episodes": E,
            },
        }
        torch.save(out, args.save)
    else:
        # 仅保存数据 TensorDict（便于 OfflineTrainer 直接读取）
        torch.save(seq_td, args.save)

    print(f"导出成功：{args.save} | 轨迹数={E}, 时间维={L}, obs_dim={obs_dim}, act_dim={act_dim} | "
          f"wrapped_with_meta={args.wrap_with_meta}")

if __name__ == "__main__":
    main()