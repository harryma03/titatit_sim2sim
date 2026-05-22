import argparse
import os
import time
from pathlib import Path

import imageio
import mujoco
import mujoco.viewer
import numpy as np
import yaml

from utils import MujocoRenderUtils

try:
    import pygame
    _HAS_PYGAME = True
except ImportError:
    pygame = None
    _HAS_PYGAME = False


def _init_pygame():
    """初始化 pygame 键盘控制窗口"""
    if not _HAS_PYGAME:
        print("pygame 未安装，键盘控制不可用。安装: python -m pip install pygame")
        return None
    pygame.init()
    screen = pygame.display.set_mode((200, 100))
    pygame.display.set_caption("Keyboard Control - TITAT")
    return screen


ROOT_DIR = Path(__file__).resolve().parents[1]


def resolve_path(path_text):
    """将配置中的 {ROOT_DIR} 替换为实际路径"""
    return Path(path_text.replace("{ROOT_DIR}", str(ROOT_DIR))).expanduser().resolve()


def quat_rotate_inverse(q, v):
    """将向量 v 从世界坐标系旋转到机体坐标系"""
    q = np.asarray(q, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    q_w = q[0]
    q_vec = q[1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return a - b + c


def projected_gravity(q):
    """将重力向量旋转到机体坐标系，得到 projected gravity"""
    return quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0], dtype=np.float32))


def load_onnx_session(policy_path):
    """加载 ONNX 模型并创建推理会话"""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "Python 包 onnxruntime 未安装，ONNX 推理需要先安装它，例如："
            " python -m pip install onnxruntime"
        ) from exc

    providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(policy_path), providers=providers)


class OnnxPolicy:
    """ONNX 策略推理封装"""

    def __init__(self, policy_path, num_obs, history_len):
        self.session = load_onnx_session(policy_path)
        self.inputs = self.session.get_inputs()
        self.outputs = self.session.get_outputs()
        self.input_names = [item.name for item in self.inputs]
        self.output_name = self.outputs[0].name
        self.num_obs = num_obs
        self.history_len = history_len

        if len(self.inputs) not in (1, 2):
            raise RuntimeError(f"只支持 1 或 2 输入 ONNX，当前输入数: {len(self.inputs)}")

    def __call__(self, obs, obs_history):
        """执行 ONNX 推理

        Args:
            obs: 当前观测 (num_obs,)
            obs_history: 观测历史 (history_len, num_obs)
        Returns:
            action: 策略输出的动作 (num_actions,)
        """
        obs = obs.astype(np.float32, copy=False)
        obs_history = obs_history.astype(np.float32, copy=False)
        if len(self.inputs) == 1:
            # 单输入: 直接将历史展平
            input_data = {self.input_names[0]: obs_history.reshape(1, -1)}
        else:
            # 双输入: 当前观测 + 历史
            input_data = {
                self.input_names[0]: obs.reshape(1, self.num_obs),
                self.input_names[1]: obs_history.reshape(1, self.history_len, self.num_obs),
            }
        action = self.session.run([self.output_name], input_data)[0]
        return np.asarray(action, dtype=np.float32).reshape(-1)


class CommandState:
    """命令状态管理，支持键盘控制

    支持两种键盘模式:
    1. pygame 模式: 检测按键持续按下状态 (推荐)
    2. MuJoCo key_callback 模式: 检测按键按下事件 (备用)
    """

    def __init__(self, cmd_init, cmd_limits, cmd_step):
        self.cmd = np.asarray(cmd_init, dtype=np.float32)
        self.cmd_limits = np.asarray(cmd_limits, dtype=np.float32)
        self.cmd_step = np.asarray(cmd_step, dtype=np.float32)

    def clamp(self):
        self.cmd = np.clip(self.cmd, self.cmd_limits[:, 0], self.cmd_limits[:, 1])

    def from_pygame_keys(self, keys):
        """从 pygame 按键状态更新命令 (参考示例 deploy_go2.py 第49-59行)

        Args:
            keys: pygame.key.get_pressed() 返回的按键状态数组
        """
        if keys[pygame.K_w]:
            self.cmd[0] = self.cmd_limits[0, 1]
        elif keys[pygame.K_s]:
            self.cmd[0] = self.cmd_limits[0, 0]
        else:
            self.cmd[0] = 0.0

        if keys[pygame.K_a]:
            self.cmd[1] = self.cmd_limits[1, 1]
        elif keys[pygame.K_d]:
            self.cmd[1] = self.cmd_limits[1, 0]
        else:
            self.cmd[1] = 0.0

        if keys[pygame.K_q]:
            self.cmd[2] = self.cmd_limits[2, 1]
        elif keys[pygame.K_e]:
            self.cmd[2] = self.cmd_limits[2, 0]
        else:
            self.cmd[2] = 0.0

        # X 或 R 键归零
        if keys[pygame.K_x] or keys[pygame.K_r]:
            self.cmd[:] = 0.0

    def on_key(self, key):
        """MuJoCo key_callback: W/S=vx, A/D=vy, Q/E=yaw, X/R=zero"""
        key = chr(key).lower() if 0 <= key < 256 else ""
        if key == "w":
            self.cmd[0] += self.cmd_step[0]
        elif key == "s":
            self.cmd[0] -= self.cmd_step[0]
        elif key == "a":
            self.cmd[1] += self.cmd_step[1]
        elif key == "d":
            self.cmd[1] -= self.cmd_step[1]
        elif key == "q":
            self.cmd[2] += self.cmd_step[2]
        elif key == "e":
            self.cmd[2] -= self.cmd_step[2]
        elif key in ("x", "r"):
            self.cmd[:] = 0.0
        self.clamp()


def make_index_map(source_names, target_names):
    """创建从 source 顺序到 target 顺序的索引映射"""
    missing = [name for name in target_names if name not in source_names]
    if missing:
        raise RuntimeError(f"关节名不匹配，缺少: {missing}")
    return np.array([source_names.index(name) for name in target_names], dtype=np.int64)


def get_mujoco_joint_names(model):
    """按 qpos/qvel 中的 DOF 顺序读取 MuJoCo 关节名。"""
    joint_items = []
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        joint_items.append((model.jnt_qposadr[joint_id], name))
    return [name for _, name in sorted(joint_items)]


def get_mujoco_actuator_joint_names(model):
    """按 ctrl 顺序读取 actuator 绑定的关节名。"""
    actuator_joint_names = []
    for actuator_id in range(model.nu):
        joint_id = model.actuator_trnid[actuator_id, 0]
        actuator_joint_names.append(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        )
    return actuator_joint_names


def validate_mujoco_order(model, cfg):
    """确认 qpos/qvel 和 ctrl 顺序都与 YAML 中的 Mujoco 顺序一致。"""
    expected = list(cfg["mujoco_joint_names"])
    actual_joints = get_mujoco_joint_names(model)
    actual_actuator_joints = get_mujoco_actuator_joint_names(model)

    if actual_joints != expected:
        raise RuntimeError(
            "MuJoCo qpos/qvel 关节顺序与配置不一致:\n"
            f"  config: {expected}\n"
            f"  model : {actual_joints}"
        )
    if actual_actuator_joints != expected:
        raise RuntimeError(
            "MuJoCo ctrl actuator 顺序与配置不一致:\n"
            f"  config: {expected}\n"
            f"  model : {actual_actuator_joints}"
        )


def apply_action_filter(action_mj, previous_action_mj, cfg):
    """对齐训练中的 _low_pass_action_filter: last_action * 0.2 + action * 0.8。"""
    filter_cfg = cfg.get("action_filter", {})
    if not filter_cfg.get("enabled", False):
        return action_mj.copy()
    return (
        previous_action_mj * filter_cfg.get("last_action_weight", 0.2)
        + action_mj * filter_cfg.get("current_action_weight", 0.8)
    ).astype(np.float32)


def build_observation(data, cmd, action_model, cfg, idx_mj_to_model):
    """构建策略观测

    参考训练代码 legged_robot.py compute_observations() (第359-406行):
    obs = [base_ang_vel * scale, projected_gravity, cmd * cmd_scale,
           (dof_pos - default) * dof_pos_scale, dof_vel * dof_vel_scale, last_action]

    注意: 轮子关节 (wheel_indices) 的 dof_pos 被置零 (参考第360行)
    """
    num_actions = cfg["num_actions"]
    obs = np.zeros(cfg["num_obs"], dtype=np.float32)

    q = data.qpos[3:7].copy()
    dof_pos_mj = data.qpos[7 : 7 + num_actions].copy().astype(np.float32)
    dof_vel_mj = data.qvel[6 : 6 + num_actions].copy().astype(np.float32)
    base_ang_vel = quat_rotate_inverse(q, data.qvel[3:6])

    # 将 Mujoco 关节顺序映射到模型顺序
    dof_pos_model = dof_pos_mj[idx_mj_to_model]
    dof_vel_model = dof_vel_mj[idx_mj_to_model]
    default_angles = np.asarray(cfg["default_angles"], dtype=np.float32)

    # 轮子关节 dof_pos 置零 (参考训练代码第360行)
    wheel_indices = np.asarray(cfg["wheel_indices"], dtype=np.int64)
    dof_pos_model[wheel_indices] = default_angles[wheel_indices]

    # 构建观测 (参考训练代码第362-369行)
    obs[0:3] = base_ang_vel * cfg["ang_vel_scale"]
    obs[3:6] = projected_gravity(q)
    obs[6:9] = cmd * np.asarray(cfg["cmd_scale"], dtype=np.float32)
    obs[9 : 9 + num_actions] = (dof_pos_model - default_angles) * cfg["dof_pos_scale"]
    obs[9 + num_actions : 9 + 2 * num_actions] = dof_vel_model * cfg["dof_vel_scale"]
    obs[9 + 2 * num_actions : 9 + 3 * num_actions] = action_model
    return obs


def compute_torques(action_mj, data, cfg, idx_model_to_mj):
    """计算关节力矩

    参考训练代码 legged_robot.py _compute_torques() (第661-711行):
    - 非轮子关节: 标准 PD 控制 (第697行)
      torques = kp * (joint_pos_target - dof_pos) - kd * dof_vel
    - 轮子关节 (indices 3,7,11,15): 速度控制模式 (第707行)
      torques = kp_factor * 10 * actions_scaled - 0.5 * kd_factor * dof_vel
    - 髋关节缩放 (第677行): actions_scaled[:, [0,4,8,12]] *= hip_scale_reduction
    - 力矩限制 (第711行): clip(torques, -torque_limits, torque_limits)
    """
    num_actions = cfg["num_actions"]
    q = data.qpos[7 : 7 + num_actions].copy().astype(np.float32)
    dq = data.qvel[6 : 6 + num_actions].copy().astype(np.float32)

    default_mj = np.asarray(cfg["default_angles"], dtype=np.float32)[idx_model_to_mj]
    kps_mj = np.asarray(cfg["kps"], dtype=np.float32)[idx_model_to_mj]
    kds_mj = np.asarray(cfg["kds"], dtype=np.float32)[idx_model_to_mj]
    limits_mj = np.asarray(cfg["torque_limits"], dtype=np.float32)[idx_model_to_mj]

    # 部署时 domain-rand kp_factor/kd_factor 取 1.0。
    wheel_kp_scale = cfg.get("wheel_kp_scale", 10.0)
    wheel_kd_scale = cfg.get("wheel_kd_scale", 0.5)

    # 获取轮子关节在 Mujoco 顺序中的索引
    wheel_indices_mj = np.asarray(cfg["wheel_indices"], dtype=np.int64)
    wheel_indices_mj = idx_model_to_mj[wheel_indices_mj]

    # 动作缩放
    action_scaled = action_mj * cfg["action_scale"]
    # 髋关节缩放 (参考训练代码第677行)
    hip_names = [cfg["model_joint_names"][i] for i in cfg["hip_indices"]]
    hip_indices_mj = make_index_map(cfg["mujoco_joint_names"], hip_names)
    action_scaled[hip_indices_mj] *= cfg["hip_scale_reduction"]

    # 非轮子关节: 标准 PD 控制 (参考训练代码第697行)
    target_q = default_mj + action_scaled
    tau = kps_mj * (target_q - q) - kds_mj * dq

    # 轮子关节: 速度/力矩式控制 (参考训练代码第707行)
    # 训练代码: kp_factor * 10 * actions_scaled - 0.5 * kd_factor * dof_vel
    # 注意: 训练代码中 kp_factor/kd_factor 是域随机化增益 (默认=1.0)
    # 部署时 wheel_kp_scale=10.0 对应训练代码中的 10, wheel_kd_scale=0.5 对应 0.5
    # 不要额外乘以 kps_mj! 训练代码中轮子关节用的是 kp_factor(1.0) 而非 p_gains(25)
    tau[wheel_indices_mj] = (
        wheel_kp_scale * action_scaled[wheel_indices_mj]
        - wheel_kd_scale * dq[wheel_indices_mj]
    )
    return np.clip(tau, -limits_mj, limits_mj)


def reset_pose(model, data, cfg, idx_model_to_mj):
    """重置机器人到初始位姿"""
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = np.array([0.0, 0.0, 0.44], dtype=np.float32)
    data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    default_mj = np.asarray(cfg["default_angles"], dtype=np.float32)[idx_model_to_mj]
    data.qpos[7 : 7 + cfg["num_actions"]] = default_mj
    mujoco.mj_forward(model, data)


def parse_args():
    parser = argparse.ArgumentParser(description="MuJoCo ONNX 策略部署")
    parser.add_argument("--config", default="deploy_mujoco/configs/titatit_onnx.yaml",
                        help="YAML 配置文件路径")
    parser.add_argument("--duration", type=float, default=None,
                        help="仿真持续时间 (秒)")
    parser.add_argument("--cmd", type=float, nargs=3, metavar=("VX", "VY", "WZ"),
                        default=None, help="初始命令 [vx, vy, yaw_rate]")
    parser.add_argument("--save-video", action="store_true",
                        help="保存仿真视频")
    parser.add_argument("--no-viewer", action="store_true",
                        help="无头模式 (不启动可视化窗口)")
    parser.add_argument("--scene", type=str, default=None,
                        choices=["flat", "stairs", "slope", "obstacles", "combined"],
                        help="选择测试场景 (覆盖 YAML 中的 xml_path)")
    return parser.parse_args()


def main():
    args = parse_args()

    # ---------- 加载配置 ----------
    config_path = resolve_path(args.config)
    with open(config_path, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if args.duration is not None:
        cfg["simulation_duration"] = args.duration
    if args.cmd is not None:
        cfg["cmd_init"] = args.cmd

    # ---------- 场景选择 (--scene 覆盖 YAML 中的 xml_path) ----------
    scene_map = {
        "flat":      "{ROOT_DIR}/deploy_mujoco/titatit_description/scenes/flat.xml",
        "stairs":    "{ROOT_DIR}/deploy_mujoco/titatit_description/scenes/stairs.xml",
        "slope":     "{ROOT_DIR}/deploy_mujoco/titatit_description/scenes/slope.xml",
        "obstacles": "{ROOT_DIR}/deploy_mujoco/titatit_description/scenes/obstacles.xml",
        "combined":  "{ROOT_DIR}/deploy_mujoco/titatit_description/scenes/combined.xml",
    }
    if args.scene is not None:
        cfg["xml_path"] = scene_map[args.scene]
        print(f"Scene: {args.scene} -> {cfg['xml_path']}")

    # ---------- 加载 Mujoco 模型 ----------
    xml_path = resolve_path(cfg["xml_path"])
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    model.opt.timestep = cfg["simulation_dt"]
    validate_mujoco_order(model, cfg)

    # ---------- 关节顺序映射 ----------
    idx_mj_to_model = make_index_map(cfg["mujoco_joint_names"], cfg["model_joint_names"])
    idx_model_to_mj = make_index_map(cfg["model_joint_names"], cfg["mujoco_joint_names"])

    # ---------- 重置位姿 ----------
    reset_pose(model, data, cfg, idx_model_to_mj)

    # ---------- 加载 ONNX 策略 ----------
    policy_path = resolve_path(cfg["policy_path"])
    policy = OnnxPolicy(policy_path, cfg["num_obs"], cfg["history_len"])
    command = CommandState(cfg["cmd_init"], cfg["cmd_range"], cfg["cmd_step"])
    print("Keyboard: W/S=vx, A/D=vy, Q/E=yaw, X/R=zero command")
    print(f"ONNX inputs: {policy.input_names}, output: {policy.output_name}")

    # ---------- 初始化状态 ----------
    num_actions = cfg["num_actions"]
    action_model = np.zeros(num_actions, dtype=np.float32)
    action_mj = np.zeros(num_actions, dtype=np.float32)
    previous_action_mj = np.zeros(num_actions, dtype=np.float32)
    obs = build_observation(data, command.cmd, action_model, cfg, idx_mj_to_model)
    obs_history = np.zeros((cfg["history_len"], cfg["num_obs"]), dtype=np.float32)

    # ---------- 视频录制设置 ----------
    renderer = None
    writer = None
    frame_skip = 1
    render_utils = MujocoRenderUtils(cfg["video_fps"], model.opt.timestep)
    if args.save_video:
        renderer = mujoco.Renderer(model, height=360, width=640)
        video_dir = ROOT_DIR / "deploy_mujoco" / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / f"{policy_path.stem}_cmd_{command.cmd[0]}_{command.cmd[1]}_{command.cmd[2]}.mp4"
        writer = imageio.get_writer(video_path, fps=cfg["video_fps"])
        frame_skip = max(1, int((1.0 / model.opt.timestep) / cfg["video_fps"]))
        print(f"Video: {video_path}")

    # ---------- 初始化 pygame (可视化模式) ----------
    pygame_screen = None
    if not args.no_viewer:
        pygame_screen = _init_pygame()

    # ---------- 主循环 ----------
    counter = 0
    start = time.time()
    last_print_time = 0.0

    def step_once(viewer=None):
        """单步仿真，包含策略推理、力矩计算、物理步进和渲染"""
        nonlocal counter, action_model, action_mj, previous_action_mj, obs, obs_history, last_print_time

        # 策略推理 (每 control_decimation 步执行一次)
        if counter % cfg["control_decimation"] == 0:
            # pygame 键盘控制 (参考示例 deploy_go2.py 第168-170行)
            if pygame_screen is not None:
                pygame.event.pump()
                keys = pygame.key.get_pressed()
                command.from_pygame_keys(keys)

            obs = build_observation(data, command.cmd, action_model, cfg, idx_mj_to_model)
            policy_action_model = policy(obs, obs_history)
            action_model = policy_action_model
            raw_action_mj = policy_action_model[idx_model_to_mj]
            action_mj = apply_action_filter(raw_action_mj, previous_action_mj, cfg)
            previous_action_mj = raw_action_mj.copy()

            # 更新观测历史
            obs_history[:-1] = obs_history[1:]
            obs_history[-1] = obs

            # 打印状态
            now = time.time()
            if now - last_print_time > 0.1:
                local_vel = quat_rotate_inverse(data.qpos[3:7], data.qvel[:3])
                local_ang_vel = quat_rotate_inverse(data.qpos[3:7], data.qvel[3:6])
                print(
                    f"Vx={local_vel[0]: .2f} Vy={local_vel[1]: .2f} Wz={local_ang_vel[2]: .2f} | "
                    f"Cmd={command.cmd[0]: .2f},{command.cmd[1]: .2f},{command.cmd[2]: .2f}",
                    end="\r",
                )
                last_print_time = now

        # 计算力矩并步进物理
        data.ctrl[:] = compute_torques(action_mj, data, cfg, idx_model_to_mj)
        mujoco.mj_step(model, data)
        render_utils.update(command.cmd, data)

        # 视频录制
        if writer is not None and counter % frame_skip == 0:
            renderer.update_scene(data, camera=viewer.cam if viewer is not None else None)
            render_utils.update_external_rendering(renderer, ctype="renderer")
            writer.append_data(renderer.render())

        counter += 1

    try:
        if args.no_viewer:
            # 无头模式
            while counter * model.opt.timestep < cfg["simulation_duration"]:
                step_once()
        else:
            # 可视化模式 (使用 pygame 键盘控制，无需 key_callback)
            with mujoco.viewer.launch_passive(model, data) as viewer:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
                viewer.cam.distance = 2.0
                viewer.cam.elevation = -20.0
                viewer.cam.azimuth = 60.0

                while viewer.is_running() and time.time() - start < cfg["simulation_duration"]:
                    step_start = time.time()
                    step_once(viewer)
                    render_utils.update_external_rendering(viewer, ctype="viewer")
                    viewer.sync()
                    sleep_time = model.opt.timestep - (time.time() - step_start)
                    if sleep_time > 0:
                        time.sleep(sleep_time)
    finally:
        if writer is not None:
            writer.close()
        if pygame_screen is not None:
            pygame.quit()
        print()


if __name__ == "__main__":
    main()
