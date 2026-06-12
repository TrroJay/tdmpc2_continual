"""CW10 task definitions and MetaWorld v1-to-v3 name conversion."""

from typing import Dict, List


OFFICIAL_CW10_V1: List[str] = [
    "hammer-v1",
    "push-wall-v1",
    "faucet-close-v1",
    "push-back-v1",
    "stick-pull-v1",
    "handle-press-side-v1",
    "push-v1",
    "shelf-place-v1",
    "window-close-v1",
    "peg-unplug-side-v1",
]

CW10_TASKS: List[str] = [
    "mw-hammer",
    "mw-push-wall",
    "mw-faucet-close",
    "mw-push-back",
    "mw-stick-pull",
    "mw-handle-press-side",
    "mw-push",
    "mw-shelf-place",
    "mw-window-close",
    "mw-peg-unplug-side",
]

TASK_SETS: Dict[str, List[str]] = {
    "CW10": CW10_TASKS,
}


def official_v1_to_mw_v3_name(task_name: str) -> str:
    """Convert an official Continual World v1 task name to the local mw-* name."""
    if task_name.startswith("mw-"):
        return task_name
    for suffix in ("-v1", "-v2", "-v3"):
        if task_name.endswith(suffix):
            task_name = task_name[: -len(suffix)]
            break
    return "mw-" + task_name


def get_tasks(task_suite: str) -> List[str]:
    """Return the task list used by the local baseline runner."""
    if task_suite not in TASK_SETS:
        raise ValueError(f"Unknown task_suite={task_suite}. Available: {list(TASK_SETS)}")
    return list(TASK_SETS[task_suite])

