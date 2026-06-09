"""
任务配置文件：stack_block
- 单臂 AIRBOT Play（MuJoCo 仿真）
- 2 个相机（cam_0 侧视角, cam_1）
- 数据来源：DISCOVERSE 仿真采集，已转换为 MCAP 格式
- state_dim=7, action_dim=7 (arm 6 + eef 1)
"""

from configurations.task_configs.template import (
    TASK_CONFIG_DEFAULT,
    activator,
    get_task_name,
    is_valid_module_name,
    replace_task_name,
)


def policy_maker(config: dict, stage=None):
    from policies.act.act import ACTPolicy
    from policies.common.maker import post_init_policies

    policy = ACTPolicy(config)
    post_init_policies([policy], stage, [config["ckpt_path"]])
    return policy


def environment_maker(config: dict):
    import collections
    import dm_env as dm
    import numpy as np
    import sys as _sys  # stderr 输出绕过 redirect_stdout

    from discoverse.utils import get_body_tmat
    from envs.airbot_play_mujoco_env import MujocoEnv

    env = MujocoEnv("DISCOVERSE.examples.tasks_airbot_play.stack_block")
    env.exec_node.domain_randomization = lambda: None  # 关闭域随机化

    STABLE_FRAMES = 6        # 连续稳定帧数 (0.3s @ 20fps)

    state = {"stable_count": 0, "last_fail_reason": "", "max_stable": 0,
             "_frame": 0, "_diag_frame": 10}

    mj_model = env.exec_node.mj_model

    def _geom_set(body_name):
        try:
            bid = mj_model.body(body_name).id
        except Exception:
            return set()
        return {i for i in range(mj_model.ngeom) if mj_model.geom_bodyid[i] == bid}

    G = {  # 所有参与判定的几何体集合
        "B": _geom_set("block_blue"),
        "G": _geom_set("block_green"),
        "R": _geom_set("block_red"),
        "T": _geom_set("table"),
        "M": set().union(*[_geom_set(n) for n in
              ("left", "right", "link1", "link2", "link3", "link4", "link5", "link6")]),
    }

    print(f"[success-detector] T={len(G['T'])} B={len(G['B'])} "
          f"G={len(G['G'])} R={len(G['R'])} M={len(G['M'])}", file=_sys.stderr)

    def _touch(a, b):
        """G[a] 与 G[b] 是否至少有一对 geom 接触"""
        if not G[a] or not G[b]:
            return False
        mj_data = env.exec_node.mj_data
        for i in range(mj_data.ncon):
            g1, g2 = mj_data.contact[i].geom[0], mj_data.contact[i].geom[1]
            if (g1 in G[a] and g2 in G[b]) or (g1 in G[b] and g2 in G[a]):
                return True
        return False

    def _touch_any(a, bs):
        return any(_touch(a, b) for b in bs)

    def _die(reason=""):
        if state["stable_count"] > state["max_stable"]:
            state["max_stable"] = state["stable_count"]
        state["stable_count"] = 0
        state["last_fail_reason"] = reason
        if state["_frame"] == state["_diag_frame"]:
            pairs = {f"{a}-{b}": _touch(a, b) for a, b in
                     [("B","T"),("G","T"),("R","T"),("G","B"),("G","R"),("R","B")]}
            pairs["M-any"] = _touch_any("M", ["B","G","R"])
            mj_data = env.exec_node.mj_data
            print(f"\n[success-detector DIAG] fail={reason}  "
                  f"max_stable={state['max_stable']}  ncon={mj_data.ncon}",
                  file=_sys.stderr)
            for k, v in pairs.items():
                print(f"  contact {k}: {v}", file=_sys.stderr)
            for i in range(min(5, mj_data.ncon)):
                g1, g2 = mj_data.contact[i].geom[0], mj_data.contact[i].geom[1]
                n1, n2 = mj_model.body(mj_model.geom_bodyid[g1]).name, \
                         mj_model.body(mj_model.geom_bodyid[g2]).name
                print(f"  contact[{i}]: {n1} <-> {n2}", file=_sys.stderr)
            print("", file=_sys.stderr)
        return False

    def check_success():
        # 机械臂离开方块
        if _touch_any("M", ["B", "G", "R"]):
            return _die("robot_touching")

        # 必须存在的接触（按叠放顺序）
        for a, b, tag in [("B","T","blue_not_on_table"),
                          ("G","B","green_not_on_blue"),
                          ("G","R","green_not_on_red")]:
            if not _touch(a, b):
                return _die(tag)

        # 必须不存在的接触（禁止关系）
        for a, b, tag in [("G","T","green_on_table"),
                          ("R","T","red_on_table"),
                          ("R","B","red_on_blue")]:
            if _touch(a, b):
                return _die(tag)

        state["stable_count"] += 1
        state["last_fail_reason"] = ""
        if state["stable_count"] > state["max_stable"]:
            state["max_stable"] = state["stable_count"]
        return state["stable_count"] >= STABLE_FRAMES

    camera_names = config["camera_names"]
    _orig_reset = env.reset
    _orig_step = env.step
    # _orig_get_obs = env._get_obs

    def remap(ts):
        state["_frame"] += 1  # 始终计数，不受 step_type 影响
        if state["_frame"] == 1:
            # 新 episode 首帧（reset 之后第一次 step），重置稳定性
            state["stable_count"] = 0
            state["last_fail_reason"] = ""
            state["max_stable"] = 0
        reward = float(check_success())
        obs = ts.observation
        old_imgs = obs["images"]
        cam_ids = sorted(old_imgs.keys())
        new_imgs = {camera_names[i]: old_imgs[cam_ids[i]] for i in range(min(len(cam_ids), len(camera_names)))}
        new_obs = collections.OrderedDict()
        new_obs["qpos"] = obs["qpos"]
        new_obs["images"] = new_imgs
        return dm.TimeStep(step_type=ts.step_type, reward=reward, discount=ts.discount, observation=new_obs)

    env.reset = lambda **kw: remap(_orig_reset(**kw))
    env.step = lambda action, **kw: remap(_orig_step(action, **kw))
    # env._get_obs = lambda: remap(_orig_get_obs())
    return env


@activator(False)
def augment_images(image):
    return image


# ============ 任务名称和路径配置 ============
TASK_NAME = get_task_name(__file__)
assert is_valid_module_name(TASK_NAME), f"Invalid task name {TASK_NAME}"

replace_task_name(TASK_NAME, stats_name="dataset_stats.pkl", time_stamp="now")

# ============ 公共配置 ============
chunk_size = 25
camera_names = ["cam_0", "cam_1"]

TASK_CONFIG_DEFAULT["common"]["camera_names"] = camera_names
TASK_CONFIG_DEFAULT["common"]["state_dim"] = 7
TASK_CONFIG_DEFAULT["common"]["action_dim"] = 7
TASK_CONFIG_DEFAULT["common"]["policy_config"]["temporal_agg"] = True
TASK_CONFIG_DEFAULT["common"]["policy_config"]["chunk_size"] = chunk_size
TASK_CONFIG_DEFAULT["common"]["policy_config"]["num_queries"] = chunk_size
TASK_CONFIG_DEFAULT["common"]["policy_config"]["kl_weight"] = 10
TASK_CONFIG_DEFAULT["common"]["policy_config"]["policy_maker"] = policy_maker

# ============ 训练配置 ============
TASK_CONFIG_DEFAULT["train"]["data_type"] = "mcap"
TASK_CONFIG_DEFAULT["train"]["load_data"]["num_episodes"] = "ALL"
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

# ============ 评估配置 ============
TASK_CONFIG_DEFAULT["eval"]["fps"] = 20  # 与数据采集 render_set.fps 一致
TASK_CONFIG_DEFAULT["eval"]["max_timesteps"] = 220
TASK_CONFIG_DEFAULT["eval"]["start_joint"] = "AUTO"
TASK_CONFIG_DEFAULT["eval"]["robot_num"] = 1
TASK_CONFIG_DEFAULT["eval"]["joint_num"] = 7
TASK_CONFIG_DEFAULT["eval"]["env_max_reward"] = 1
TASK_CONFIG_DEFAULT["eval"]["ensemble"] = None
TASK_CONFIG_DEFAULT["eval"]["environments"]["environment_maker"] = environment_maker
TASK_CONFIG_DEFAULT["eval"]["ckpt_names"] = ["policy_best.ckpt"]

# ============ 最终配置 ============
TASK_CONFIG = TASK_CONFIG_DEFAULT
