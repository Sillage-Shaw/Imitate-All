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
    # ACT temporal aggregation 的指数加权系数。
    # k 越大，越偏向最新预测；k 越小，动作越平滑。
    temporal_agg_k = config.get("temporal_agg_k", 0.05)
    print(temporal_agg_k)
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
        logger.info("policy_config: %s", policy_config)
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
    success_flags = []
    total_fps = []

    logger.info(f"Starting auto evaluation: {max_rollouts} rollouts, {max_timesteps} steps each")

    # 收集所有 rollout 的失败原因日志
    all_fail_logs = []

    for rollout_id in range(max_rollouts):
        all_time_actions = torch.zeros(
            [max_timesteps, max_timesteps + num_queries, action_dim]
        ).cuda()

        # 记录 all_time_actions 中哪些位置已经被 policy 预测填充过。
        # 不要用 all_time_actions != 0 来判断，因为归一化后的 action 可能本来就接近 0。
        all_time_actions_mask = torch.zeros(
            [max_timesteps, max_timesteps + num_queries],
            dtype=torch.bool,
            device=all_time_actions.device,
        )
        gripper_cmd = 0.04
        # 夹爪滞回状态，避免连续回归输出 0.015~0.025 之类的中间值导致半开半闭。
        qpos_history = torch.zeros((1, max_timesteps, state_dim)).cuda()
        qpos_list = []
        action_list = []
        rewards = []
        fail_reasons = []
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
            pbar = tqdm(range(max_timesteps), desc=f"Rollout {rollout_id + 1}/{max_rollouts}", leave=False, mininterval=0.5)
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

                if temporal_agg:
                    # ACT temporal aggregation 模式：每一帧都预测一个 action chunk。
                    # all_actions shape: [1, num_queries, action_dim]
                    all_actions: torch.Tensor = policy(qpos, curr_image)
                    all_time_actions[t, t : t + num_queries] = all_actions.squeeze(0)
                    all_time_actions_mask[t, t : t + num_queries] = True
                else:
                    # 非 aggregation 模式：每 num_queries 帧预测一次 chunk，后续帧按 target_t 取用。
                    if target_t == 0:
                        all_actions: torch.Tensor = policy(qpos, curr_image)

                time_metrics["prediction"].append(time.perf_counter() - start_time)

                start_time = time.perf_counter()

                if temporal_agg:
                    # 取出所有历史 chunk 对当前时刻 t 的 action 预测，并做指数加权平均。
                    # 例如 t=30 时，来自 t=6..30 的 chunk 都可能对当前 t 有预测。
                    actions_for_curr_step = all_time_actions[: t + 1, t]
                    valid_mask = all_time_actions_mask[: t + 1, t]
                    actions_for_curr_step = actions_for_curr_step[valid_mask]

                    if actions_for_curr_step.shape[0] == 0:
                        # 理论上不会发生；兜底使用当前 chunk 的第 0 个动作。
                        raw_action = all_actions[:, 0].squeeze(0).detach().cpu().numpy()
                    else:
                        # actions_for_curr_step 的顺序是：旧预测 -> 新预测
                        n = actions_for_curr_step.shape[0]

                        # 更接近官方 ACT 的权重写法
                        weights = torch.exp(
                            -temporal_agg_k * torch.arange(
                                n,
                                device=actions_for_curr_step.device,
                                dtype=actions_for_curr_step.dtype,
                            )
                        )
                        weights = weights / weights.sum()

                        # 前 6 个机械臂关节使用 temporal aggregation
                        raw_action_agg = (actions_for_curr_step * weights[:, None]).sum(dim=0)

                        # 第 7 维夹爪不要平均，直接用最新 chunk 对当前时刻的预测
                        # 避免夹爪开合被平滑成中间值，导致抓取/释放时机错误
                        raw_action_latest = actions_for_curr_step[-1]

                        raw_action = raw_action_agg.clone()
                        raw_action[6] = raw_action_latest[6]

                        raw_action = raw_action.detach().cpu().numpy()
                else:
                    raw_action = all_actions[:, target_t].squeeze(0).detach().cpu().numpy()

                # 反归一化 action。
                # 反归一化 action。
                action = post_process(raw_action).astype(np.float32)

                # 只滤波前 6 个机械臂维度，不滤波夹爪。
                # 夹爪是开/合动作，滤波会把开合拖成中间值，容易导致不闭合或不松开。
                if filter_type is not None:
                    now = time.time()
                    for i, filt in enumerate(filters[:6]):
                        action[i] = filt(action[i], now)

                # 夹爪不做状态机、不做阈值锁定、不根据方块位置改动作。
                # 这里只做物理范围裁剪：0.0=闭合，0.04=张开。
                raw_gripper = float(action[6])
                cmd_gripper = raw_gripper
                if raw_gripper < 0.003:
                    cmd_gripper = 0.0

                # 可选：只在模型已经非常明确要打开时，才饱和到最大打开
                if raw_gripper > 0.037:
                    cmd_gripper = 0.04


                action[6] = cmd_gripper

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
        episode_last_reward = rewards_arr[-1] if len(rewards_arr) > 0 else 0
        highest_rewards.append(episode_highest_reward)
        is_success = (episode_highest_reward == env_max_reward
                      and episode_last_reward == env_max_reward)
        success_flags.append(is_success)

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
        success_arr = np.array(success_flags)
        success_rate = np.mean(success_arr.astype(float))
        avg_return = np.mean(episode_returns)
        avg_fps = np.mean(total_fps)

        num_success = int(np.sum(success_arr))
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
        for i, (ret, hr, ok) in enumerate(zip(episode_returns, highest_rewards, success_flags)):
            mark = "OK" if ok else "FAIL"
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
