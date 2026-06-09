"""
实验配置：stack_block - chunk_size 影响
- num_epochs=3000, chunk_size=100
- 只使用前50组数据
"""

from configurations.task_configs.stack_block import (
    policy_maker, environment_maker, augment_images, camera_names,
)
from configurations.task_configs.template import (
    TASK_CONFIG_DEFAULT, is_valid_module_name, replace_task_name,
)

TASK_NAME = "sb_e3k_c100"
assert is_valid_module_name(TASK_NAME), f"Invalid task name {TASK_NAME}"

replace_task_name(TASK_NAME, stats_name="dataset_stats.pkl", time_stamp="now")

chunk_size = 100

TASK_CONFIG_DEFAULT["common"]["camera_names"] = camera_names
TASK_CONFIG_DEFAULT["common"]["state_dim"] = 7
TASK_CONFIG_DEFAULT["common"]["action_dim"] = 7
TASK_CONFIG_DEFAULT["common"]["policy_config"]["temporal_agg"] = True
TASK_CONFIG_DEFAULT["common"]["policy_config"]["chunk_size"] = chunk_size
TASK_CONFIG_DEFAULT["common"]["policy_config"]["num_queries"] = chunk_size
TASK_CONFIG_DEFAULT["common"]["policy_config"]["kl_weight"] = 10
TASK_CONFIG_DEFAULT["common"]["policy_config"]["policy_maker"] = policy_maker

TASK_CONFIG_DEFAULT["train"]["data_type"] = "mcap"
TASK_CONFIG_DEFAULT["train"]["load_data"]["dataset_dir"] = "./data/mcap/stack_block"
TASK_CONFIG_DEFAULT["train"]["load_data"]["num_episodes"] = (0, 50)
TASK_CONFIG_DEFAULT["train"]["load_data"]["batch_size_train"] = 8
TASK_CONFIG_DEFAULT["train"]["load_data"]["batch_size_validate"] = 8
TASK_CONFIG_DEFAULT["train"]["load_data"]["observation_slice"] = None
TASK_CONFIG_DEFAULT["train"]["load_data"]["action_slice"] = None
TASK_CONFIG_DEFAULT["train"]["validate_every"] = 10
TASK_CONFIG_DEFAULT["train"]["load_data"]["mcap_state_topics"] = [
    "/follow/arm/joint_state/position",
    "/follow/eef/joint_state/position",
]
TASK_CONFIG_DEFAULT["train"]["load_data"]["mcap_action_topics"] = [
    "/lead/arm/joint_state/position",
    "/lead/eef/joint_state/position",
]
TASK_CONFIG_DEFAULT["train"]["load_data"]["mcap_camera_topics"] = [
    f"/{cam_name}/color/image_raw" for cam_name in camera_names
]

TASK_CONFIG_DEFAULT["train"]["num_epochs"] = 3000
TASK_CONFIG_DEFAULT["train"]["learning_rate"] = 2e-5
TASK_CONFIG_DEFAULT["train"]["pretrain_ckpt_path"] = ""
TASK_CONFIG_DEFAULT["train"]["pretrain_epoch_base"] = "AUTO"

TASK_CONFIG_DEFAULT["eval"]["fps"] = 20
TASK_CONFIG_DEFAULT["eval"]["max_timesteps"] = 220
TASK_CONFIG_DEFAULT["eval"]["start_joint"] = "AUTO"
TASK_CONFIG_DEFAULT["eval"]["robot_num"] = 1
TASK_CONFIG_DEFAULT["eval"]["joint_num"] = 7
TASK_CONFIG_DEFAULT["eval"]["env_max_reward"] = 1
TASK_CONFIG_DEFAULT["eval"]["temporal_agg_k"] = 0.1
TASK_CONFIG_DEFAULT["eval"]["ensemble"] = None
TASK_CONFIG_DEFAULT["eval"]["environments"]["environment_maker"] = environment_maker
TASK_CONFIG_DEFAULT["eval"]["ckpt_names"] = ["policy_best.ckpt"]

TASK_CONFIG = TASK_CONFIG_DEFAULT
