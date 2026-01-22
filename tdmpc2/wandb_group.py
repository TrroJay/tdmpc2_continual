# import wandb

# # 1. 初始化 API
# api = wandb.Api()

# # 2. 替换为你的 W&B 账号名（或团队名）和项目名
# # 你可以在 W&B 项目页面的 URL 中看到：wandb.ai/<entity>/<project>
# entity = "trrojay-nju"
# project = "tdmpc2-metaworld"

# # 3. 获取该项目下的所有 runs
# runs = api.runs(f"{entity}/{project}")

# print(f"正在扫描项目 {project} 中的试验...")

# count = 0
# for run in runs:F
#     # 4. 检查试验名称中是否包含 "SAC"（忽略大小写建议用 .upper()）
#     if "sac" in run.name.lower():
#         # 5. 修改 group 属性
#         run.group = "SAC_baseline_seed1"

#         # 6. 执行更新同步到云端
#         run.update()

#         print(f"已更新 Run: {run.name} (ID: {run.id}) -> Group: SAC_baseline_seed1")
#         count += 1

# print(f"\n操作完成！共更新了 {count} 个试验。")


# import wandb
# import re
# from collections import defaultdict

# api = wandb.Api()

# # 1. 基础配置
# entity = "trrojay-nju"
# project = "tdmpc2-metaworld"
# group_name = "SAC_baseline_seed1"

# # 2. 获取该 Group 下的所有 runs
# runs = api.runs(f"{entity}/{project}", filters={"group": group_name})

# # 用于存储解析后的数据：{ "任务_方法": [run_object1, run_object2, ...] }
# task_groups = defaultdict(list)

# print("正在解析并解析试验时序...")

# for run in runs:
#     # 使用正则表达式匹配：前缀部分 + __1__ + 时间戳
#     # 匹配模式：(任务和方法名部分)__1__(时间戳)
#     match = re.match(r"(.+?)__1__(\d+)", run.name)

#     if match:
#         base_identity = match.group(1)  # 比如 mw-push__sac_continuous_action_align
#         timestamp = int(match.group(2))  # 1767437582

#         # 将 run 对象和时间戳一起存入，方便后续排序
#         task_groups[base_identity].append({"run": run, "timestamp": timestamp})

# print(f"解析完成，共发现 {len(task_groups)} 种任务与方法的组合。开始重命名...\n")

# # 3. 排序并重命名
# for base_name, run_list in task_groups.items():
#     # 按照时间戳从小到大（从早到晚）排序
#     run_list.sort(key=lambda x: x["timestamp"])

#     print(f"正在处理组合: {base_name}")

#     for i, item in enumerate(run_list):
#         run_obj = item["run"]
#         # 生成新名字，例如：mw-push__sac_continuous_action_align__1
#         new_name = f"{base_name}_1_{i+1}"

#         # 执行更新
#         run_obj.name = new_name
#         run_obj.update()

#         print(f"  [Time:{item['timestamp']}] {run_obj.id} -> {new_name}")

# print("\n所有试验已按时间顺序重命名完成！")

# import wandb

# api = wandb.Api()

# # 1. 配置信息
# entity = "trrojay-nju"
# project = "tdmpc2-metaworld"
# group_name = "SAC_baseline_seed1"

# # 2. 获取该 Group 下的所有 runs
# runs = api.runs(f"{entity}/{project}", filters={"group": group_name})

# print(f"正在简化 Group: {group_name} 中的试验名称...\n")

# count = 0
# for run in runs:
#     old_name = run.name
#     new_name = old_name
    
#     # 3. 替换逻辑（注意：先替换长字符串，再替换短字符串，防止冲突）
#     if "sac_continuous_action_align" in old_name:
#         new_name = old_name.replace("sac_continuous_action_align", "sac_align")
#     elif "sac_continuous_action" in old_name:
#         new_name = old_name.replace("sac_continuous_action", "sac")
    
#     # 4. 如果名称发生了变化，则更新
#     if new_name != old_name:
#         run.name = new_name
#         run.update()
#         print(f"已简化: {old_name} -> {new_name}")
#         count += 1

# print(f"\n操作完成！共简化了 {count} 个试验名称。")

import wandb
import pandas as pd
import numpy as np

# --- 配置区 ---
ENTITY = "trrojay-nju"
PROJECT = "tdmpc2-metaworld"
ORIGINAL_GROUPS = ["SAC_baseline_seed_1", "SAC_baseline_seed1337", "SAC_baseline_seed42"]
NEW_GROUP = "SAC_baseline_integrated"

# Continual World 任务顺序
TASK_ORDER = [
    "mw-hammer", "mw-push-wall", "mw-faucet-close", "mw-push-back", 
    "mw-stick-pull", "mw-handle-press-side", "mw-push", 
    "mw-shelf-place", "mw-window-close", "mw-peg-unplug-side"
]

METRICS = ["eval/episodic_return", "eval/episode_sucess"] # 注意：使用了你提到的拼写 'sucess'

api = wandb.Api()

def process_and_integrate():
    for group_name in ORIGINAL_GROUPS:
        print(f"正在处理 Group: {group_name}...")
        
        # 提取种子值 (从组名中获取 1, 1337, 42)
        seed_suffix = group_name.split('seed')[-1].strip('_')
        new_run_name = f"SAC_baseline_integrated_seed_{seed_suffix}"
        
        # 获取该组下的所有 runs
        runs = api.runs(f"{ENTITY}/{PROJECT}", filters={"group": group_name})
        
        # 将 run 按任务顺序排序
        ordered_runs = []
        for task in TASK_ORDER:
            # 在 run 的名称中匹配任务名
            matched_run = [r for r in runs if task in r.name]
            if matched_run:
                ordered_runs.append((task, matched_run[0]))
            else:
                print(f"警告：在组 {group_name} 中未找到任务 {task} 的 Run")

        # 初始化新的集成 Run
        integrated_run = wandb.init(
            project=PROJECT,
            entity=ENTITY,
            group=NEW_GROUP,
            name=new_run_name,
            job_type="integrated_data"
        )

        global_step_offset = 0  # 用于拼接的时间戳偏移
        step_interval = 1_000_000 # 每个任务占据 1M 步数

        for task_name, run in ordered_runs:
            print(f"  -> 读取任务: {task_name}")
            
            # 读取历史数据，获取前 100 个点
            # 使用 pandas 格式读取以保证索引顺序
            history = run.history(keys=METRICS, samples=1000) # 多取一点防止采样丢失
            history = history.dropna(subset=METRICS).head(100) # 取前100个非空点
            
            if len(history) < 100:
                print(f"    注意：任务 {task_name} 仅找到 {len(history)} 个有效点")

            # 准备均匀映射的横坐标
            # 100个点，在 0 到 1M 之间均匀分布
            num_points = len(history)
            new_steps = np.linspace(0, step_interval, num=num_points, endpoint=True)
            
            # 转换数据并上传
            for i in range(num_points):
                row = history.iloc[i]
                current_total_step = int(global_step_offset + new_steps[i])
                
                # 构建 log 字典
                log_dict = {
                    "eval/epi_return": row["eval/episodic_return"],
                    "eval/epi_success": row["eval/episode_sucess"],
                    "integrated_step": current_total_step, # 自定义步数轴
                    "task_tag": task_name # 方便在 UI 过滤
                }
                
                # 使用自定义步数进行 log
                # 注意：这里我们使用一个新的 key 'integrated_step' 作为横轴
                # 这样可以完全控制展示，不会受 wandb 默认计数器干扰
                integrated_run.log(log_dict)
            
            global_step_offset += (step_interval + 1) # 进入下一个任务的区间

        # 设置新 Run 的 X 轴
        integrated_run.define_metric("eval/epi_*", step_metric="integrated_step")
        integrated_run.finish()
        print(f"完成集成 Run: {new_run_name}\n")

if __name__ == "__main__":
    process_and_integrate()