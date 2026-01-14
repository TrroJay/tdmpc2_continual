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

import wandb

api = wandb.Api()

# 1. 配置信息
entity = "trrojay-nju"
project = "tdmpc2-metaworld"
group_name = "SAC_baseline_seed1"

# 2. 获取该 Group 下的所有 runs
runs = api.runs(f"{entity}/{project}", filters={"group": group_name})

print(f"正在简化 Group: {group_name} 中的试验名称...\n")

count = 0
for run in runs:
    old_name = run.name
    new_name = old_name
    
    # 3. 替换逻辑（注意：先替换长字符串，再替换短字符串，防止冲突）
    if "sac_continuous_action_align" in old_name:
        new_name = old_name.replace("sac_continuous_action_align", "sac_align")
    elif "sac_continuous_action" in old_name:
        new_name = old_name.replace("sac_continuous_action", "sac")
    
    # 4. 如果名称发生了变化，则更新
    if new_name != old_name:
        run.name = new_name
        run.update()
        print(f"已简化: {old_name} -> {new_name}")
        count += 1

print(f"\n操作完成！共简化了 {count} 个试验名称。")