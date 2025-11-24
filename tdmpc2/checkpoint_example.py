#!/usr/bin/env python3
"""
示例：如何使用新增的检查点保存功能

这个文件展示了如何在训练过程中保存agent模型参数和buffer数据。
"""

# 示例用法（在训练循环中）:
"""
# 假设在某个训练器类中
def train(self):
    # ... 训练代码 ...
    
    # 每隔一定步数保存检查点
    if step % checkpoint_freq == 0:
        # 保存当前状态，包括agent模型和buffer数据
        self.logger.save_checkpoint(
            stage=step,           # 当前训练步数或阶段标识
            agent=self.agent,     # 智能体对象，包含模型参数
            buffer=self.buffer    # 经验回放缓冲区对象
        )
    
    # 在任务切换时保存检查点（持续学习场景）
    if task_completed:
        self.logger.save_checkpoint(
            stage=f"task_{current_task_id}_completed",
            agent=self.agent,
            buffer=self.buffer
        )
"""

# 检查点保存的文件结构：
"""
work_dir/
├── checkpoints/
│   ├── stage_1000/
│   │   ├── agent_1000.pt      # Agent模型参数
│   │   └── buffer_1000.pt     # Buffer经验数据
│   ├── stage_2000/
│   │   ├── agent_2000.pt
│   │   └── buffer_2000.pt
│   └── stage_task_1_completed/
│       ├── agent_task_1_completed.pt
│       └── buffer_task_1_completed.pt
"""

# Buffer检查点包含的内容：
"""
buffer_checkpoint = {
    'buffer_data': tensor_data,        # 实际的经验数据
    'num_eps': int,                    # 当前episode数量
    'capacity': int,                   # 缓冲区容量
    'step': int,                       # 保存时的训练步数
    'cfg': config_object,              # 配置信息
    'storage_device': str,             # 存储设备信息
}
"""

def example_load_checkpoint():
    """示例：如何加载检查点"""
    import torch
    from common.buffer import Buffer
    
    # 加载agent检查点
    agent_checkpoint = torch.load('checkpoints/stage_1000/agent_1000.pt')
    # agent.load_state_dict(agent_checkpoint)  # 具体加载方式取决于agent的实现
    
    # 方法1：直接加载buffer检查点（查看内容）
    buffer_checkpoint = torch.load('checkpoints/stage_1000/buffer_1000.pt')
    print(f"Buffer contains {buffer_checkpoint['num_eps']} episodes")
    print(f"Saved at step {buffer_checkpoint['step']}")
    
    # 方法2：使用Buffer类的加载方法（推荐）
    # 首先创建一个新的Buffer实例
    # buffer = Buffer(cfg)  # cfg是配置对象
    # 然后加载检查点
    # success = buffer.load_buffer_checkpoint('checkpoints/stage_1000/buffer_1000.pt')
    # if success:
    #     print("Buffer checkpoint loaded successfully!")
    # else:
    #     print("Failed to load buffer checkpoint!")

def example_continual_learning_workflow():
    """示例：持续学习工作流程"""
    # 这展示了如何在持续学习场景中使用检查点
    
    # 1. 训练第一个任务
    # ... 训练代码 ...
    # logger.save_checkpoint('task_0_finished', agent, buffer)
    
    # 2. 开始训练第二个任务时，可以选择是否加载之前的buffer
    # if load_previous_experience:
    #     buffer.load_buffer_checkpoint('checkpoints/stage_task_0_finished/buffer_task_0_finished.pt')
    #     print("Loaded previous experience for continual learning")
    
    # 3. 继续训练新任务
    # ... 训练代码 ...
    # logger.save_checkpoint('task_1_finished', agent, buffer)
    
    pass

if __name__ == "__main__":
    print("这是一个示例文件，展示如何使用检查点保存功能")
    print("请查看文件内容了解具体用法")
    print("\n主要功能:")
    print("1. save_checkpoint() - 保存agent模型和buffer数据")
    print("2. load_buffer_checkpoint() - 加载buffer检查点")
    print("3. 支持持续学习场景的经验数据管理")