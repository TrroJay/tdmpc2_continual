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

def summarize(x):
    if isinstance(x, torch.Tensor):
        return f"Tensor(shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}, numel={x.numel()})"
    if isinstance(x, np.ndarray):
        return f"ndarray(shape={x.shape}, dtype={x.dtype})"
    return type(x).__name__

def inspect(obj, prefix="", depth=0, max_depth=5, limit=50, print_values=False, value_numel_thresh=32):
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
                head = f"{indent}  [{k}] -> {summarize(v)}"
                shp = shape_of(v)
                print(head + (f", shape={shp}" if shp else ""))
                inspect(v, prefix=f"[{k}]", depth=depth+1, max_depth=max_depth, limit=limit,
                        print_values=print_values, value_numel_thresh=value_numel_thresh)
            if len(keys) > limit:
                print(f"{indent}  ... {len(keys)-limit} more keys")
        elif is_sequence(obj):
            print(f"{indent}{prefix} Sequence(len={len(obj)})")
            for i, v in enumerate(obj[:limit]):
                head = f"{indent}  [{i}] -> {summarize(v)}"
                shp = shape_of(v)
                print(head + (f", shape={shp}" if shp else ""))
                inspect(v, prefix=f"[{i}]", depth=depth+1, max_depth=max_depth, limit=limit,
                        print_values=print_values, value_numel_thresh=value_numel_thresh)
            if len(obj) > limit:
                print(f"{indent}  ... {len(obj)-limit} more items")
        elif isinstance(obj, (torch.Tensor, np.ndarray)):
            if print_values and getattr(obj, "numel", lambda: 0)() <= value_numel_thresh:
                print(f"{indent}{prefix} value: {obj}")
        else:
            # 普通对象，尝试枚举可读属性
            attrs = [a for a in dir(obj) if not a.startswith("_")]
            print(f"{indent}{prefix} Object({type(obj).__name__}), attrs={len(attrs)}")
    except Exception as e:
        print(f"{indent}{prefix} <error during inspect: {e}>")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default='logs/mw-stick-pull/1/test1/checkpoints/stage_2000000/buffer_2000000.pt', help=".pt 文件路径")
    # ap.add_argument("--path", default='logs/chunk_0.pt', help=".pt 文件路径")
    ap.add_argument("--max-depth", type=int, default=10, help="递归最大深度")
    ap.add_argument("--limit", type=int, default=100, help="每层最多打印条目数")
    ap.add_argument("--print-values", action="store_true", help="小张量打印具体数值")
    ap.add_argument("--value-numel-thresh", type=int, default=32, help="打印数值的元素数阈值")
    args = ap.parse_args()

    with open("stick_pull_pt_info.log", "w") as f, redirect_stdout(f), redirect_stderr(f):
        obj = torch.load(args.path, map_location="cpu", weights_only=False)
        print("root:", summarize(obj))
        inspect(obj, max_depth=args.max_depth, limit=args.limit,
                print_values=args.print_values, value_numel_thresh=args.value_numel_thresh)

if __name__ == "__main__":
    main()