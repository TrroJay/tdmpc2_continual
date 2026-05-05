from copy import deepcopy
from glob import glob
from pathlib import Path
import re

import torch
from tensordict.tensordict import TensorDict

from common.buffer import Buffer, process_buffer_file


class ContinualBufferLoadingMixin:
    # todo: test Q\R\S and different nums and different Loss
    def select_best_episodes(
        self, td_seq: TensorDict, num_episodes: int, mode="basic"
    ) -> TensorDict:
        """Select the best episodes based on prediction error."""
        print("Selecting best episodes based on prediction error...")

        obs = td_seq["obs"]
        action = td_seq["action"]
        reward = td_seq["reward"]
        terminated = td_seq["terminated"]
        task = td_seq.get("task", None)

        agent_scores = self.agent.cal_episodes_value(
            obs, action, reward, terminated, task, mode=mode
        )

        old_agent_scores = self.old_agent.cal_episodes_value(
            obs, action, reward, terminated, task, mode=mode
        )

        total_scores = old_agent_scores + agent_scores

        if num_episodes > len(total_scores):
            num_episodes = len(total_scores)

        if mode == "slice":
            td_seq = td_seq[:, :-1].reshape(-1)
            total_scores = total_scores.reshape(-1)
            print(
                f"Reshaped for selection: td_seq={td_seq.shape}, scores={total_scores.shape}"
            )

        topk = torch.topk(total_scores, k=num_episodes)
        return td_seq[topk.indices], topk.indices

    def _load_single_dataset(
        self, task_name, task_index, track_size=None, mode="single"
    ) -> (TensorDict, dict):
        base_logs = Path.cwd() / "../../../" / "logs"

        def stage_key(p):
            s = str(p)
            priority = 1 if "processed" in s else 0
            m = re.search(r"stage_([0-9]+)", s)
            if m:
                return int(m.group(1)), priority
            m2 = re.search(r"buffer_([0-9]+).*\.pt", s)
            if m2:
                return int(m2.group(1)), priority
            return 0, priority

        buffer_fps = []
        if track_size is not None:
            specific_pattern = str(
                base_logs
                / task_name
                / "**"
                / "**"
                / "checkpoints"
                / f"stage_{track_size}"
                / f"buffer_{track_size}*.pt"
            )
            buffer_fps = sorted(glob(specific_pattern, recursive=True))
            if not buffer_fps:
                print(
                    f'No buffer file matching track_size={track_size} for task "{task_name}", falling back to any buffer_*.pt'
                )

        if not buffer_fps:
            print(f'Searching for any available buffer file for task "{task_name}"...')
            pattern = str(
                base_logs / task_name / "**" / "checkpoints" / "stage_*" / "buffer_*.pt"
            )
            buffer_fps = sorted(glob(pattern, recursive=True))

        if not buffer_fps:
            raise FileNotFoundError(f'No buffer checkpoint found for task "{task_name}".')

        target_len = 101
        chosen_path = Path(sorted(buffer_fps, key=stage_key)[-1])
        needs_save = False

        if "processed" in chosen_path.name:
            print(f'Found processed buffer checkpoint for task "{task_name}": {chosen_path}')
            chosen = chosen_path
        else:
            processed_path = chosen_path.with_name(f"{chosen_path.stem}_processed.pt")
            if processed_path.exists():
                print(
                    f"Found processed buffer checkpoint (via fallback check): {processed_path}"
                )
                chosen = processed_path
            else:
                print(f'Found raw buffer checkpoint for task "{task_name}": {chosen_path}')
                chosen = chosen_path
                needs_save = True

        td_seq, metadata = process_buffer_file(
            chosen, task_index=task_index, target_len=target_len
        )

        if needs_save:
            processed_path = chosen_path.with_name(f"{chosen_path.stem}_processed.pt")
            print(f"Saving processed buffer to {processed_path}...")
            torch.save(
                {
                    "buffer_data": td_seq,
                    "num_eps": metadata.get("num_eps", td_seq.shape[0]),
                    "capacity": metadata.get("capacity", td_seq.shape[0]),
                    "step": metadata.get("step", 0),
                    "cfg": metadata.get(
                        "cfg",
                        (
                            self.cfg.__dict__
                            if hasattr(self.cfg, "__dict__")
                            else dict(self.cfg)
                        ),
                    ),
                    "storage_device": "cpu",
                },
                processed_path,
            )

        if mode == "glob" and self.cfg.use_glob_buffer:
            td_seq["task"] = torch.full_like(td_seq["task"], task_index)
            print(f"task {task_name} set to {task_index} for glob buffer.")
            td_seq = td_seq[:1000]
            td_seq, _ = self.select_best_episodes(td_seq, num_episodes=250)

        return td_seq, metadata

    def _load_dataset(self, mode="single"):
        """Load dataset for offline training."""
        if mode == "single":
            load_tasks_names = self.tasks
            track_size = [self.cfg.buffer_size]
            if self.cfg.task == "mt2-hammer-faucet":
                buffer_scale = 2
            elif self.cfg.task == "mt5":
                buffer_scale = 5
            else:
                buffer_scale = 1
        elif mode == "glob":
            load_tasks_names = self.cfg.glob_buffer_tasks
            track_size = self.cfg.glob_buffer_len
            buffer_scale = 1
        else:
            raise ValueError(f"Unknown dataset load mode: {mode}")

        for task_index, task in enumerate(load_tasks_names):
            print(f"Starting loading task {task_index} ({task})")

            task_name = task
            if task_name.endswith("v3"):
                task_name = task_name[:-3]
            if not task_name.startswith("mw-"):
                task_name = "mw-" + task_name

            td_seq, metadata = self._load_single_dataset(
                task_name,
                task_index,
                track_size=(track_size[task_index] if track_size[task_index] else None),
                mode=mode,
            )

            torch.cuda.empty_cache()
            E, L = td_seq.shape[:2]

            if mode == "single":
                if task_index == 0:
                    _cfg = deepcopy(self.cfg)
                    _cfg.episode_length = L
                    _cfg.buffer_size = max(
                        _cfg.buffer_size * buffer_scale, int(buffer_scale * E * L)
                    )
                    print("Initializing buffer with capacity:", _cfg.buffer_size)
                    self.buffer = Buffer(_cfg)
                elif getattr(self.buffer.cfg, "episode_length", None) != L:
                    self.buffer.cfg.episode_length = L
                self.buffer.load(td_seq)

            elif mode == "glob":
                if task_index == 0:
                    _cfg = deepcopy(self.cfg)
                    _cfg.episode_length = L
                    _cfg.buffer_size = self.cfg.glob_buffer_size
                    print("Initializing buffer with capacity:", _cfg.buffer_size)
                    self.buffer_glob = Buffer(_cfg)
                elif getattr(self.buffer_glob.cfg, "episode_length", None) != L:
                    self.buffer_glob.cfg.episode_length = L
                self.buffer_glob.load(td_seq)

            print(f"Loaded sequences: episodes={E}, length={L}")
