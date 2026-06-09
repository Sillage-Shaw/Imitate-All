"""
任务配置文件：grab
- 双臂Airbot Play系统（2个示教臂 + 2个执行臂）
- 3个相机（env全局相机 + lc左手腕相机 + rc右手腕相机）
- 数据时长：约15秒（300帧 @ 20fps）
- 采集时间：2026-03-05
- 任务：抓取方块

MCAP解析结果：
- 文件大小：约 5-8 MB
- 视频：约 7 MB（3个相机视频附件）
- 消息：7200条 (24频道 × 300帧)
- 相机：3个
- 关节：双臂 (state_dim=14, action_dim=14)
"""

from configurations.task_configs.template import (
    TASK_CONFIG_DEFAULT,
    activator,
    get_task_name,
    is_valid_module_name,
    replace_task_name,
    set_paths,
)


def policy_maker(config: dict, stage=None):
    from policies.act.act import ACTPolicy
    from policies.common.maker import post_init_policies

    policy = ACTPolicy(config)
    post_init_policies([policy], stage, [config["ckpt_path"]])
    return policy


def environment_maker(config: dict):
    from envs.airbot_play_mujoco_env import MujocoEnv

    # 使用自定义的 grab_task 仿真环境
    # 路径格式：模块路径（从项目根目录开始）
    # 注意：需要先创建 assets/model_test/grab_task.py
    return MujocoEnv("assets.model_test.grab_task")


# 图像增强（可选）
@activator(False)  # 改为True启用
def augment_images(image):
    from configurations.task_configs.config_augmentation.image.basic import (
        color_transforms_1,
    )
    return color_transforms_1(image)


# ============ 任务名称和路径配置 ============
TASK_NAME = get_task_name(__file__)  # 自动获取 "grab"
assert is_valid_module_name(TASK_NAME), f"Invalid task name {TASK_NAME}"

# 自动设置路径：data/mcap/grab/, my_ckpt/grab/
replace_task_name(TASK_NAME, stats_name="dataset_stats.pkl", time_stamp="now")

# ============ 公共配置 ============
chunk_size = 25  # ACT的chunk size（可调整：25-100）

# 相机名称（从MCAP附件话题提取）
# 实际话题：/env_camera/{cam_name}/color/image_raw
camera_names = [
    "env",  # 全局相机 → /env_camera/env/color/image_raw
    "lc",   # 左手腕相机 → /env_camera/lc/color/image_raw
    "rc",   # 右手腕相机 → /env_camera/rc/color/image_raw
]

# 双臂配置：state_dim = 14, action_dim = 14
TASK_CONFIG_DEFAULT["common"]["camera_names"] = camera_names
TASK_CONFIG_DEFAULT["common"]["state_dim"] = 14      # 2臂 × 7关节
TASK_CONFIG_DEFAULT["common"]["action_dim"] = 14     # 2臂 × 7关节
TASK_CONFIG_DEFAULT["common"]["policy_config"]["temporal_agg"] = True
TASK_CONFIG_DEFAULT["common"]["policy_config"]["chunk_size"] = chunk_size
TASK_CONFIG_DEFAULT["common"]["policy_config"]["num_queries"] = chunk_size
TASK_CONFIG_DEFAULT["common"]["policy_config"]["kl_weight"] = 10
TASK_CONFIG_DEFAULT["common"]["policy_config"]["policy_maker"] = policy_maker

# ============ 训练配置 ============
TASK_CONFIG_DEFAULT["train"]["data_type"] = "mcap"
TASK_CONFIG_DEFAULT["train"]["load_data"]["num_episodes"] = "ALL"
TASK_CONFIG_DEFAULT["train"]["load_data"]["batch_size_train"] = 4   # 根据GPU调整
TASK_CONFIG_DEFAULT["train"]["load_data"]["batch_size_validate"] = 4
TASK_CONFIG_DEFAULT["train"]["load_data"]["observation_slice"] = None
TASK_CONFIG_DEFAULT["train"]["load_data"]["action_slice"] = None
TASK_CONFIG_DEFAULT["train"]["validate_every"] = 10
# ⚠️ MCAP话题配置（从MCAP文件解析得到）
#
# 双臂执行臂状态话题（4个：左右臂的关节+夹爪）
# 数据格式：FloatArray，每帧300条消息
TASK_CONFIG_DEFAULT["train"]["load_data"]["mcap_state_topics"] = [
    "/left/follow/arm/joint_state/position",  # 左执行臂-关节 (FloatArray[6])
    "/left/follow/eef/joint_state/position",  # 左执行臂-夹爪 (FloatArray[1])
    "/right/follow/arm/joint_state/position", # 右执行臂-关节 (FloatArray[6])
    "/right/follow/eef/joint_state/position", # 右执行臂-夹爪 (FloatArray[1])
]
# 拼接后state_dim = 6+1+6+1 = 14

# 双臂示教臂动作话题（4个：左右臂的关节+夹爪）
# 数据格式：FloatArray，每帧300条消息
TASK_CONFIG_DEFAULT["train"]["load_data"]["mcap_action_topics"] = [
    "/left/lead/arm/joint_state/position",    # 左示教臂-关节 (FloatArray[6])
    "/left/lead/eef/joint_state/position",    # 左示教臂-夹爪 (FloatArray[1])
    "/right/lead/arm/joint_state/position",   # 右示教臂-关节 (FloatArray[6])
    "/right/lead/eef/joint_state/position",   # 右示教臂-夹爪 (FloatArray[1])
]
# 拼接后action_dim = 6+1+6+1 = 14

# 相机话题（从MCAP附件提取）
# 实际话题格式：/env_camera/{cam_name}/color/image_raw
# 数据格式：MP4视频附件，嵌入在MCAP中
TASK_CONFIG_DEFAULT["train"]["load_data"]["mcap_camera_topics"] = [
    f"/env_camera/{cam_name}/color/image_raw" for cam_name in camera_names
]
# 生成的话题列表：
# /env_camera/env/color/image_raw  (约 1.4 MB) - 全局相机
# /env_camera/lc/color/image_raw   (约 1.7 MB) - 左手腕相机
# /env_camera/rc/color/image_raw   (约 4.0 MB) - 右手腕相机

# 训练参数
TASK_CONFIG_DEFAULT["train"]["num_epochs"] = 500
TASK_CONFIG_DEFAULT["train"]["learning_rate"] = 2e-5
TASK_CONFIG_DEFAULT["train"]["pretrain_ckpt_path"] = ""
TASK_CONFIG_DEFAULT["train"]["pretrain_epoch_base"] = "AUTO"

# ============ 评估配置 ============
TASK_CONFIG_DEFAULT["eval"]["start_joint"] = "AUTO"  # 从数据自动获取初始位姿

# 实际数据：300帧 × 20fps = 15秒
# 评估步数设置为350（略大于300帧）
TASK_CONFIG_DEFAULT["eval"]["max_timesteps"] = 350

TASK_CONFIG_DEFAULT["eval"]["robot_num"] = 2          # 双臂
TASK_CONFIG_DEFAULT["eval"]["joint_num"] = 7          # 单臂7关节
TASK_CONFIG_DEFAULT["eval"]["ensemble"] = None
TASK_CONFIG_DEFAULT["eval"]["environments"]["environment_maker"] = environment_maker
TASK_CONFIG_DEFAULT["eval"]["ckpt_names"] = ["policy_best.ckpt"]

# ============ 数据维度说明 ============
"""
数据采集参数（从MCAP解析）：
- episode_length: 300 帧
- duration: 14.97 秒
- fps: 20.04
- cameras: 3个
- arms: 2臂（左+右）

数据维度计算：
- state_dim: 6+1+6+1 = 14
  ├─ 左执行臂关节: 6
  ├─ 左执行臂夹爪: 1
  ├─ 右执行臂关节: 6
  └─ 右执行臂夹爪: 1

- action_dim: 6+1+6+1 = 14
  ├─ 左示教臂关节: 6
  ├─ 左示教臂夹爪: 1
  ├─ 右示教臂关节: 6
  └─ 右示教臂夹爪: 1

图像数据：
- 相机数量: 3
- 单帧图像: (H, W, 3) - 具体尺寸视采集而定
- batch图像: (batch, num_cam, H, W, 3) = (batch, 3, H, W, 3)

训练batch:
- qpos: (batch, 14)
- image: (batch, 3, H, W, 3)
- action: (batch, chunk_size, 14) = (batch, 25, 14)
- is_pad: (batch, chunk_size) = (batch, 25)
"""

# ============ 最终配置 ============
TASK_CONFIG = TASK_CONFIG_DEFAULT
