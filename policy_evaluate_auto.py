import argparse
import inspect
import logging
import os
import pickle
import time
from collections import defaultdict
from typing import Dict

import numpy as np
import torch
from tqdm import tqdm

from configurations.task_configs.config_tools.basic_configer import (
    basic_parser,
    get_all_config,
)
from envs.common_env import CommonEnv, get_image
from policies.common.maker import make_policy
from utils.utils import save_eval_results, set_seed, AvCoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(args):
    all_config = get_all_config(args, "eval")
    set_seed(all_config["seed"])
    ckpt_names = all_config["ckpt_names"]

    # make environment
    env_config = all_config["environments"]
    env_maker = env_config.pop("environment_maker")
    env = env_maker(all_config)
    assert env is not None, "Environment is not created..."

    results = []
    for ckpt_name in ckpt_names:
        success_rate, avg_return = eval_bc(all_config, ckpt_name, env)
        results.append([ckpt_name, success_rate, avg_return])

    for ckpt_name, success_rate, avg_return in results:
        logger.info(f"{ckpt_name}: {success_rate=} {avg_return=}")


def get_ckpt_path(ckpt_dir, ckpt_name, stats_path):
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    raw_ckpt_path = ckpt_path
    if not os.path.exists(ckpt_path):
        ckpt_dir = os.path.dirname(ckpt_dir)
        ckpt_path = os.path.join(ckpt_dir, ckpt_name)
        logger.warning(
            f"Warning: not found ckpt_path: {raw_ckpt_path}, try {ckpt_path}..."
        )
        if not os.path.exists(ckpt_path):
            ckpt_dir = os.path.dirname(stats_path)
            ckpt_path = os.path.join(ckpt_dir, ckpt_name)
            logger.warning(
                f"Warning: also not found ckpt_path: {ckpt_path}, try {ckpt_path}..."
            )
    return ckpt_path


def eval_bc(config, ckpt_name, env: CommonEnv):
    ckpt_dir = config["ckpt_dir"]
    stats_path = config["stats_path"]
    save_dir = config["save_dir"]
    max_timesteps = config["max_timesteps"]
    camera_names = config["camera_names"]
    max_rollouts = config["num_rollouts"]
    policy_config: dict = config["policy_config"]
    state_dim = policy_config["state_dim"]
    action_dim = policy_config["action_dim"]
    temporal_agg = policy_config["temporal_agg"]
    num_queries = policy_config["num_queries"]
    dt = 1 / config["fps"]
    image_mode = config.get("image_mode", 0)
    save_all = config.get("save_all", False)
    save_time_actions = config.get("save_time_actions", False)
    filter_type = config.get("filter", None)
    ensemble: dict = config.get("ensemble", None)
    save_dir = save_dir if save_dir != "AUTO" else ckpt_dir
    result_prefix = "result_" + ckpt_name.split("/")[-1].split(".")[0]

    ckpt_path = get_ckpt_path(ckpt_dir, ckpt_name, stats_path)
    policy_config["ckpt_path"] = ckpt_path

    # make and configure policies
    if ensemble is None:
        logger.info("policy_config:", policy_config)
        policy_config["max_timesteps"] = max_timesteps
        policy = make_policy(policy_config, "eval")
    else:
        raise NotImplementedError("ensemble not supported in auto eval")

    # add action filter
    if filter_type is not None:
        from OneEuroFilter import OneEuroFilter

        filter_config = {
            "freq": config["fps"],
            "mincutoff": 0.01,
            "beta": 0.05,
            "dcutoff": 0.5,
        }
        filters = [OneEuroFilter(**filter_config) for _ in range(action_dim)]

    # init pre/post process functions
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)
    pre_process = lambda s_qpos: (s_qpos - stats["qpos_mean"]) / stats["qpos_std"]
    post_process = lambda a: a * stats["action_std"] + stats["action_mean"]

    # evaluation loop
    if hasattr(policy, "eval"):
        policy.eval()
    env_max_reward = config.get("env_max_reward", 0)

    episode_returns = []
    highest_rewards = []
    total_fps = []

    logger.info(f"Starting auto evaluation: {max_rollouts} rollouts, {max_timesteps} steps each")

    # 收集所有 rollout 的失败原因日志
    all_fail_logs = []

    for rollout_id in range(max_rollouts):
        all_time_actions = torch.zeros(
            [max_timesteps, max_timesteps + num_queries, action_dim]
        ).cuda()
        qpos_history = torch.zeros((1, max_timesteps, state_dim)).cuda()
        qpos_list = []
        action_list = []
        rewards = []
        fail_reasons = []
        gripper_cmd = 0.04  # 初始默认张开夹爪
        time_base = int(1e6)
        coder = AvCoder(time_base=time_base)
        factor = int(1e9 / time_base)

        # 捕获 check_success 的 print 输出
        import io
        from contextlib import redirect_stdout

        with torch.inference_mode():
            buf = io.StringIO()
            with redirect_stdout(buf):
                ts = env.reset()
            if hasattr(policy, "reset"):
                policy.reset()

            time_metrics = defaultdict(list)
            pbar = tqdm(range(max_timesteps), desc=f"Rollout {rollout_id + 1}/{max_rollouts}", leave=False)
            for t in pbar:
                rollout_start_time = time.perf_counter()

                if save_dir != "":
                    coder.encode_frame(
                        np.concatenate(list(ts.observation["images"].values()), axis=1),
                        timestamp=time.time_ns() // factor,
                    )

                curr_image = get_image(ts, camera_names, image_mode)
                qpos_numpy = np.array(ts.observation["qpos"])
                qpos = pre_process(qpos_numpy)
                qpos = torch.from_numpy(qpos).float().cuda().unsqueeze(0)
                qpos_history[:, t] = qpos

                start_time = time.perf_counter()
                target_t = t % num_queries
                if temporal_agg or target_t == 0:
                    all_actions: torch.Tensor = policy(qpos, curr_image)
                time_metrics["prediction"].append(time.perf_counter() - start_time)

                start_time = time.perf_counter()
                all_time_actions[[t], t : t + num_queries] = all_actions
                index = 0 if temporal_agg else target_t
                raw_action = all_actions[:, index].squeeze(0).cpu().numpy()
                action = post_process(raw_action)

                # 只滤波前 6 个机械臂关节，不滤波夹爪
                if filter_type is not None:
                    for i, filt in enumerate(filters[:6]):
                        action[i] = filt(action[i], time.time())

                # 夹爪动作滞回二值化，避免模型输出中间值或在阈值附近抖动
                raw_gripper = action[6]

                if raw_gripper > 0.025:
                    gripper_cmd = 0.04  # 张开
                elif raw_gripper < 0.015:
                    gripper_cmd = 0.0  # 闭合

                action[6] = gripper_cmd
                time_metrics["postprocess"].append(time.perf_counter() - start_time)

                time_delta = dt - (time.perf_counter() - rollout_start_time)
                sleep_time = max(0, time_delta)

                # 捕获 check_success 的 debug print
                buf = io.StringIO()
                with redirect_stdout(buf):
                    ts: dm_env.TimeStep = env.step(action, sleep_time=sleep_time)
                fail_msg = buf.getvalue().strip()
                if fail_msg:
                    fail_reasons.append(f"[t={t}] {fail_msg}")

                qpos_list.append(qpos_numpy)
                action_list.append(action)
                rewards.append(ts.reward)

                # 更新进度条后缀
                cur_reward = ts.reward if ts.reward is not None else 0
                pbar.set_postfix(reward=cur_reward, refresh=False)

            pbar.close()

        # metrics for this rollout
        if hasattr(env, "time_metrics"):
            time_metrics.update(env.time_metrics)
        ave_time_costs = {k: float(np.mean(v)) for k, v in time_metrics.items()}
        fps = 1 / np.sum(list(ave_time_costs.values()))
        total_fps.append(fps)

        rewards_arr = np.array(rewards)
        episode_return = np.sum(rewards_arr[rewards_arr != None])
        episode_returns.append(episode_return)
        episode_highest_reward = np.max(rewards_arr)
        highest_rewards.append(episode_highest_reward)
        is_success = episode_highest_reward == env_max_reward

        # 保存该 rollout 的失败日志
        rollout_fail_log_path = None
        if fail_reasons:
            if save_dir != "":
                os.makedirs(save_dir, exist_ok=True)
                rollout_fail_log_path = os.path.join(save_dir, f"{result_prefix}_{rollout_id}_fail.log")
                with open(rollout_fail_log_path, "w") as f:
                    f.write("\n".join(fail_reasons))
            all_fail_logs.append((rollout_id, fail_reasons))

        logger.info(
            f"Rollout {rollout_id}: return={episode_return:.1f}, "
            f"highest_reward={episode_highest_reward}, success={is_success}, fps={fps:.1f}"
        )

        # saving evaluation results
        if save_dir != "":
            dataset_name = f"{result_prefix}_{rollout_id}"
            save_eval_results(
                save_dir, dataset_name, rollout_id, [], qpos_list, action_list,
                camera_names, dt, all_time_actions, save_all=save_all,
                save_time_actions=save_time_actions,
            )
            video_path = f"{os.path.join(save_dir, dataset_name)}.mp4"
            coder.end(video_path)
            logger.info(f"Video saved to {video_path}")

    # summary
    num_rollouts = len(highest_rewards)
    if num_rollouts > 0:
        highest_rewards_arr = np.array(highest_rewards)
        success_rate = np.mean(highest_rewards_arr == env_max_reward)
        avg_return = np.mean(episode_returns)
        avg_fps = np.mean(total_fps)

        num_success = int(np.sum(highest_rewards_arr == env_max_reward))
        num_failure = num_rollouts - num_success

        summary_lines = [
            f"\n{'='*50}",
            f"Evaluation Summary: {ckpt_name}",
            f"{'='*50}",
            f"Total rollouts: {num_rollouts}",
            f"Success: {num_success}  Failure: {num_failure}",
            f"Success rate: {success_rate * 100:.1f}%",
            f"Average return: {avg_return:.2f}",
            f"Average FPS: {avg_fps:.1f}",
            f"Max timesteps: {max_timesteps}",
            f"{'='*50}",
            "",
            "Per-rollout results:",
        ]
        for i, (ret, hr) in enumerate(zip(episode_returns, highest_rewards)):
            mark = "OK" if hr == env_max_reward else "FAIL"
            summary_lines.append(f"  [{i:3d}] return={ret:6.1f}  highest_reward={hr}  {mark}")

        summary_str = "\n".join(summary_lines)
        logger.info(summary_str)

        # save to file
        if save_dir != "":
            summary_path = os.path.join(save_dir, f"{result_prefix}_summary.txt")
            with open(summary_path, "w") as f:
                f.write(summary_str)
                # 写入失败原因统计
                if all_fail_logs:
                    f.write("\n\nFail reasons:\n")
                    fail_reason_counts = defaultdict(int)
                    for _rid, reasons in all_fail_logs:
                        for r in reasons:
                            # 提取失败原因关键词
                            key = r.split("] ", 1)[-1].split()[0] if "] " in r else r.split()[0]
                            fail_reason_counts[key] += 1
                    for reason, cnt in sorted(fail_reason_counts.items(), key=lambda x: -x[1]):
                        f.write(f"  {reason}: {cnt} times\n")
                    f.write(f"\nPer-rollout fail reasons ({len(all_fail_logs)} rollouts with fails):\n")
                    for _rid, reasons in all_fail_logs:
                        f.write(f"\n  Rollout {_rid} ({len(reasons)} fails):\n")
                        # 只写入前 10 条和最后 5 条
                        show_reasons = reasons[:10] + (["  ..."] if len(reasons) > 15 else []) + (reasons[-5:] if len(reasons) > 15 else [])
                        for r in show_reasons:
                            f.write(f"    {r}\n")
            logger.info(f"Summary saved to {summary_path}")
    else:
        success_rate = 0
        avg_return = 0

    return success_rate, avg_return


def eval_parser(parser: argparse.ArgumentParser = None):
    if parser is None:
        parser = basic_parser()
    parser.add_argument("-nr", "--num_rollouts", action="store", type=int, help="Number of evaluation rollouts", required=False)
    parser.add_argument("-mts", "--max_timesteps", action="store", type=int, help="max_timesteps", required=False)
    parser.add_argument("-ts", "--time_stamp", action="store", type=str, help="time_stamp", required=False)
    parser.add_argument("-sd", "--save_dir", action="store", type=str, help="save_dir", required=False)
    parser.add_argument("-sa", "--save_all", action="store_true", help="save_all")
    parser.add_argument("-sta", "--save_time_actions", action="store_true", help="save_time_actions")
    parser.add_argument("-ft", "--filter", action="store", type=str, help="filter_type", required=False)
    parser.add_argument("-cf", "--env_config_path", action="store", type=str, help="env_config_path", required=False)


if __name__ == "__main__":
    parser = basic_parser()
    eval_parser(parser)
    args = parser.parse_args()
    main(vars(args))
