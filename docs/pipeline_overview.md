# Imitate-All 项目流程文档

## 一、项目概述

这是一个**机器人模仿学习 (Imitation Learning)** 项目，基于 **ACT (Action Chunking Transformer)** 算法，使用 MuJoCo 仿真环境中的 Airbot Play 机械臂完成操作任务。

整体流程分为三个阶段：**数据采集 → 训练 → 评估**。

---

## 二、目录结构

```
Imitate-All/
├── configurations/           # 任务配置中心
│   ├── task_configs/         # 各任务的配置（place_block, stack_block, grab 等）
│   │   ├── template.py       # 配置模板，定义默认配置
│   │   ├── place_block.py    # place_block 任务的完整配置
│   │   ├── config_tools/     # 配置工具（basic_configer: 配置加载与合并）
│   │   └── basic_configs/    # 基础配置
│   └── config_augmentation/  # 数据增强配置
├── DISCOVERSE/               # 仿真引擎与数据采集框架（子项目）
│   ├── discoverse/           # 核心库：环境基类、机器人模型、工具函数
│   │   ├── task_base.py      # 任务基类 AirbotPlayTaskBase
│   │   ├── robots_env/       # 机器人环境（AirbotPlayCfg 等）
│   │   └── utils.py          # 工具函数（IK、状态机、时间步等）
│   └── examples/tasks_airbot_play/  # 各任务的数据采集脚本
│       └── place_block.py    # place_block 数据采集逻辑
├── envs/                     # 评估用环境封装
│   ├── airbot_play_mujoco_env.py  # MuJoCo 环境包装器（给评估使用）
│   ├── airbot_play_real_env.py    # 真实机器人环境
│   └── common_env.py              # 通用环境接口
├── policies/                 # 策略实现
│   ├── act/act.py            # ACT 策略（CVAE 编解码器）
│   ├── common/               # 公共模块
│   │   ├── maker.py          # 策略工厂（make_policy, post_init_policies）
│   │   ├── detr/             # DETR 模型（Transformer 骨干）
│   │   └── wrapper.py        # TemporalEnsembling 封装
│   └── diffusion/            # Diffusion 策略
├── data/mcap/                # 采集的训练数据（MCAP 格式）
│   └── place_block/          # place_block 任务数据集
├── my_ckpt/                  # 模型检查点
│   └── place_block/          # 按时间戳组织的检查点
├── policy_train.py           # 训练主脚本
├── policy_evaluate_auto_act.py  # 评估主脚本（ACT 专用）
├── utils/utils.py            # 工具函数（数据加载、GPU 管理等）
└── requirements/             # Python 依赖
```

---

## 三、整体流程

### 流程图

```
┌──────────────────────────────────────────────────────────────────┐
│                        1. 数据采集                                │
│                                                                   │
│  DISCOVERSE/examples/tasks_airbot_play/place_block.py            │
│                                                                   │
│  SimNode(继承 AirbotPlayTaskBase)                                 │
│    ├── domain_randomization() → 随机化方块/碗的位置              │
│    ├── SimpleStateMachine (9 状态) → 执行抓取-放置技能           │
│    ├── check_success() → 判断任务是否成功                        │
│    └── recoder_airbot_play() → 保存动作、观测为 MCAP 文件        │
│                                                                   │
│  输出: data/mcap/place_block/raw_data/XXX/ (MCAP 文件)           │
└──────────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────────┐
│                        2. 训练                                    │
│                                                                   │
│  policy_train.py                                                  │
│                                                                   │
│  参数: -tn place_block (必须指定任务名)                           │
│                                                                   │
│  流程:                                                            │
│    1. get_all_config(args, "train") → 合并默认配置 + 任务配置     │
│       → 从 configurations/task_configs/place_block.py 加载        │
│    2. load_data() → 从 MCAP 文件加载训练/验证数据                 │
│       → state: /follow/arm/joint_state/position (6维)             │
│                + /follow/eef/joint_state/position (1维) = 7维     │
│       → action: /lead/arm/joint_state/position (6维)              │
│                + /lead/eef/joint_state/position (1维) = 7维       │
│    3. make_policy() → 实例化 ACTPolicy (CVAE 模型)                │
│       → ResNet18 骨干 + DETR Transformer 编码器/解码器            │
│    4. train_bc() → 行为克隆训练循环                               │
│       → 损失 = L1_loss + kl_weight × KL_divergence               │
│       → 定期验证 & 保存检查点                                     │
│                                                                   │
│  输出: my_ckpt/place_block/<timestamp>/ckpt/                      │
│        ├── policy_best.ckpt (验证损失最低的模型)                   │
│        ├── policy_last.ckpt (训练结束时的模型)                     │
│        ├── dataset_stats.pkl (数据统计: 均值/标准差)               │
│        └── key_info.pkl (配置快照)                                │
└──────────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────────┐
│                       3. 评估                                     │
│                                                                   │
│  policy_evaluate_auto_act.py                                      │
│                                                                   │
│  参数: -tn place_block -ts <time_stamp>                           │
│                                                                   │
│  流程:                                                            │
│    1. get_all_config(args, "eval") → 加载评估配置                 │
│    2. environment_maker() → 创建 MuJoCo 仿真环境                  │
│       → 复用 DISCOVERSE 的 SimNode，关闭域随机化                  │
│       → 包装 reset/step，添加 success detector（接触判断）        │
│    3. make_policy() → 加载训练好的 ACTPolicy 权重                 │
│       → temporal_agg=True 时使用指数加权 temporal aggregation     │
│    4. eval_bc() → 对每个 rollout 执行推理循环:                    │
│       a. env.reset() → 获取初始观测                               │
│       b. 循环 max_timesteps 次:                                   │
│          - 图像 + qpos → policy() → 预测 action chunk             │
│          - temporal aggregation 平滑动作                          │
│          - 反归一化 → env.step(action) → 获取 reward              │
│       c. 统计 success_rate, avg_return, avg_fps                   │
│       d. 保存视频、轨迹数据到 eval_results/                       │
│                                                                   │
│  输出: eval_results/place_block/<timestamp>/                      │
│        ├── result_policy_best_XXX.mp4 (rollout 视频)              │
│        ├── result_policy_best_XXX.npy (轨迹数据)                  │
│        └── result_policy_best_summary.txt (评估摘要)              │
└──────────────────────────────────────────────────────────────────┘
```

---

## 四、配置系统

### 4.1 配置层次

```
template.py (TASK_CONFIG_DEFAULT)
    ├── common:   通用配置（state_dim, action_dim, camera_names, policy_config, 路径）
    ├── train:    训练配置（学习率, epoch数, 数据加载配置, 并行配置）
    └── eval:     评估配置（fps, max_timesteps, 评估环境, ckpt列表）

place_block.py (继承并覆写 TASK_CONFIG_DEFAULT)
    ├── 定义 policy_maker() → 实例化 ACTPolicy
    ├── 定义 environment_maker() → 创建带 success detector 的 MuJoCo 环境
    ├── 覆写 state_dim=7, action_dim=7, chunk_size=25
    ├── 覆写 MCAP topic 配置
    └── 覆写训练超参数
```

### 4.2 关键配置项说明

| 配置项 | 含义 |
|--------|------|
| `state_dim` / `action_dim` | 状态和动作维度（7 = 6 机械臂关节 + 1 夹爪） |
| `chunk_size` / `num_queries` | ACT 一次预测的动作块长度（25 帧） |
| `temporal_agg` | 是否启用时序聚合（评估时对多个预测加权平均） |
| `temporal_agg_k` | 聚合的指数衰减系数 |
| `kl_weight` | KL 散度损失权重（CVAE 正则化项） |
| `camera_names` | 相机名称列表（如 `["cam_0", "cam_1"]`） |
| `ckpt_dir` | 检查点保存/加载目录 |
| `stats_path` | 数据统计文件路径（包含 qpos/action 的均值和标准差） |

### 4.3 配置加载流程

`basic_configer.py` 中的 `get_all_config()` 负责合并配置：

1. 从 `configurations/task_configs/<task_name>.py` 导入 `TASK_CONFIG`
2. 按 stage（train/eval）提取对应配置段
3. 用命令行参数覆盖配置文件中的值（优先级：命令行 > 配置文件）

---

## 五、数据采集详细流程

### 5.1 核心组件

**文件**: [DISCOVERSE/examples/tasks_airbot_play/place_block.py](DISCOVERSE/examples/tasks_airbot_play/place_block.py)

| 组件 | 说明 |
|------|------|
| `AirbotPlayCfg` | 仿真配置：时间步、渲染参数、相机、场景模型 |
| `AirbotPlayTaskBase` | 任务基类：管理 MuJoCo 仿真生命周期 |
| `SimNode` | 继承基类，实现 `domain_randomization()` 和 `check_success()` |
| `AirbotPlayIK` | 逆运动学求解器，将目标位姿转换为关节角度 |
| `SimpleStateMachine` | 9 状态的状态机，编排抓取-放置动作序列 |
| `recoder_airbot_play()` | 将采集的动作和观测保存为 MCAP 格式 |

### 5.2 状态机序列 (place_block)

| 状态 | 动作描述 |
|------|----------|
| 0 | 移动到方块上方（抬起 10cm） |
| 1 | 下降到方块表面（离表面 2.8cm） |
| 2 | 闭合夹爪抓住方块 |
| 3 | 抓稳（等待 0.35s 稳定） |
| 4 | 提起方块（上升 7cm） |
| 5 | 移动到碗上方（碗上方 13cm） |
| 6 | 降低方块（下降 4cm） |
| 7 | 松开夹爪 |
| 8 | 抬升离开 |

### 5.3 成功判定

- `check_success()`: 碗的姿态正常（碗口朝上），且方块中心与碗中心的水平距离 < 2cm

### 5.4 域随机化

- 方块位置: x 方向 ±12cm, y 方向 ±8cm 随机偏移
- 碗位置: x 方向 ±10cm, y 方向 ±5cm 随机偏移

### 5.5 输出格式

- MCAP 文件，包含：
  - **state topic**: `/follow/arm/joint_state/position` (6维), `/follow/eef/joint_state/position` (1维)
  - **action topic**: `/lead/arm/joint_state/position` (6维), `/lead/eef/joint_state/position` (1维)
  - **camera topic**: `/cam_0/color/image_raw`, `/cam_1/color/image_raw`

---

## 六、训练详细流程

### 6.1 核心组件

**文件**: [policy_train.py](policy_train.py)

| 组件 | 说明 |
|------|------|
| `get_all_config(args, "train")` | 加载训练配置 |
| `load_data()` | 从 MCAP 文件加载数据，构建 DataLoader |
| `make_policy()` | 调用任务配置中定义的 `policy_maker()` |
| `ACTPolicy` | CVAE 策略模型（ResNet18 + DETR Transformer） |
| `train_bc()` | 行为克隆训练循环 |
| `forward_pass()` | 单次前向传播：图像 → 归一化 → 模型预测 |

### 6.2 训练循环

```
for epoch in range(num_epochs):
    # 验证（每 validate_every 个 epoch）
    if step % validate_every == 0:
        policy.eval()
        for batch in val_dataloader:
            loss_dict = policy(qpos, image, action, is_pad)
        if val_loss < min_val_loss → 保存 best checkpoint

    # 训练
    policy.train()
    for batch in train_dataloader:
        loss_dict = policy(qpos, image, action, is_pad)
        loss = loss_dict["l1"] + kl_weight * loss_dict["kl"]
        loss.backward()
        optimizer.step()

    # 定期保存
    if step % save_every == 0:
        ckpt_path = f"policy_epoch_{epoch}_seed_{seed}.ckpt"
        torch.save(policy.state_dict(), ckpt_path)
```

### 6.3 损失函数

- **L1 损失**: 预测动作与真实动作之间的 L1 距离（忽略 padding 部分）
- **KL 散度**: CVAE 潜变量的 KL 正则化，权重由 `kl_weight` 控制
- **总损失** = `l1_loss + kl_weight × kl_divergence`

### 6.4 输出

- `policy_best.ckpt`: 验证损失最低的模型权重
- `policy_last.ckpt`: 最后一个 epoch 的模型权重
- `dataset_stats.pkl`: 数据统计（`qpos_mean`, `qpos_std`, `action_mean`, `action_std`）
- `key_info.pkl`: 训练配置快照
- `train_val_loss_seed_1.png`: 训练曲线图

---

## 七、评估详细流程

### 7.1 核心组件

**文件**: [policy_evaluate_auto_act.py](policy_evaluate_auto_act.py)

| 组件 | 说明 |
|------|------|
| `get_all_config(args, "eval")` | 加载评估配置 |
| `environment_maker()` | 创建带 success detector 的 MuJoCo 仿真环境 |
| `make_policy()` | 加载训练好的 ACTPolicy |
| `eval_bc()` | 评估主循环 |
| `pre_process()` / `post_process()` | 数据归一化/反归一化 |

### 7.2 评估循环

```
for rollout_id in range(max_rollouts):
    ts = env.reset()

    for t in range(max_timesteps):
        # 1. 获取观测
        curr_image = get_image(ts, camera_names)  # 形状 [1, C, H, W]
        qpos = pre_process(ts.observation["qpos"])

        # 2. 模型推理 → action chunk [1, num_queries, action_dim]
        all_actions = policy(qpos, curr_image)

        # 3. Temporal Aggregation (如果启用)
        #    对当前时刻 t，收集所有历史 chunk 中对 t 的预测，
        #    用 exp(-k * i) 加权平均

        # 4. 后处理
        action = post_process(raw_action)     # 反归一化
        action[6] = clamp_gripper(action[6])  # 夹爪饱和处理

        # 5. 执行动作
        ts = env.step(action)

    # 6. 统计
    is_success = highest_reward == env_max_reward and last_reward == env_max_reward
```

### 7.3 Temporal Aggregation 机制

启用 `temporal_agg=True` 时：
- 每一帧都会预测一个新的 action chunk（包含未来 `num_queries` 帧的动作）
- 当前时刻 `t` 的最终动作 = 所有历史 chunk 中对 `t` 的预测的加权平均
- 权重: `w_i = exp(-k * i)`，其中 `k` = `temporal_agg_k`，`i` 越新权重越大
- 夹爪（第 7 维）不参与聚合，直接用最新预测

### 7.4 Success Detector (接触判断)

在 `environment_maker()` 中定义（[place_block.py:100-117](configurations/task_configs/place_block.py)）:

| 条件 | 含义 |
|------|------|
| 机械臂接触方块 | ❌ 失败（抓取过程中触碰到方块） |
| 方块不在碗中（未接触碗） | ❌ 失败（方块未放入碗） |
| 方块接触桌面 | ❌ 失败（方块仍留在桌面） |
| 连续 6 帧（0.3s @ 20fps）满足成功条件 | ✅ 成功 |

### 7.5 输出

- `result_<ckpt_name>_<id>.mp4`: 每个 rollout 的视频
- `result_<ckpt_name>_<id>.npy`: 轨迹数据（qpos 和 action 序列）
- `result_<ckpt_name>_summary.txt`: 评估摘要（成功率、平均回报、失败原因统计）

---

## 八、快速使用指南

### 8.1 数据采集

```bash
cd DISCOVERSE
python examples/tasks_airbot_play/place_block.py \
    --data_idx 0 \
    --data_set_size 50 \
    --auto
```

数据保存到 `data/mcap/place_block/raw_data/`

### 8.2 训练

```bash
python policy_train.py -tn place_block
```

可选参数：
- `-ne <N>`: 设置训练 epoch 数
- `-lr <LR>`: 设置学习率
- `-bs <N>`: 设置 batch size
- `-pcp <path>`: 从预训练检查点继续训练
- `-gth <0-100>`: GPU 空闲阈值

### 8.3 评估

```bash
python policy_evaluate_auto_act.py -tn place_block -ts <YYYYMMDD-HHMMSS>
```

可选参数：
- `-nr <N>`: rollout 次数
- `-mts <N>`: 最大时间步
- `-sd <path>`: 保存目录
- `-ft <filter>`: 动作滤波器类型

---

## 九、关键设计要点

1. **配置与代码分离**: 每个任务通过独立的 `.py` 配置文件管理参数，`template.py` 提供默认值和路径模板。

2. **仿真环境复用**: 数据采集和评估共享同一套 DISCOVERSE 仿真框架。评估时通过 `MujocoEnv` 包装器动态加载数据采集脚本中的 `SimNode` 类。

3. **Success Detector 双轨制**: 数据采集时使用简单的姿态判断 (`check_success`)，评估时使用更精细的接触检测（确保方块脱离桌面、在碗中，且机械臂不触碰）。

4. **Temporal Aggregation**: ACT 的核心推理机制，通过融合多个预测 chunk 的重叠部分来平滑动作轨迹，提升执行稳定性。

5. **MCAP 数据格式**: 使用 ROS2 MCAP 格式存储时序数据，支持结构化 topic 读取和高效视频编码。
