"""
PiPER 机械臂数据集录制脚本
==========================

用法:
    在本文件 "用户配置" 区域修改参数后, 直接运行
    (robodiff)$ python demo_real_robot.py

键盘录制按键 (聚焦 OpenCV 窗口后再按):
    C          开始录制当前 episode
    S          停止录制当前 episode
    Q          退出程序
    Backspace  删除最近一次录制的 episode

游戏手柄 (Single_Arm_Gamepad_2d / _7d 模式下生效):
    A 键        触发机械臂急停
    B 键        终止程序
    十字键 ↑    开始录制当前 episode    (与键盘 C 等价)
    十字键 ↓    停止录制当前 episode    (与键盘 S 等价)
    Y 键        删除最近一次录制         (与键盘 Backspace 等价)
    左摇杆      X / Y 平移               (仅 _2d / _7d)
    左扳机      Z 平移                   (仅 _7d)
    右摇杆      RX / RY 旋转             (仅 _7d)
    右扳机      RZ 旋转                  (仅 _7d)
    十字键 ←→   手爪 闭合 / 张开         (仅 _7d)

"""

import time
from multiprocessing.managers import SharedMemoryManager

import cv2
import numpy as np
import scipy.spatial.transform as st
from tqdm import tqdm

from diffusion_policy.common.precise_sleep import precise_wait
# 录制端把 7D 末端位姿打包成 10D action 写入 replay buffer:
#   [x, y, z, rot6d_0..5, gripper]
# 这一步在 env.exec_actions 内部会被解码回 7D 发给机械臂。
from diffusion_policy.common.rotation_util import rpy_to_rot6d_np
from diffusion_policy.real_world.gamepad_controller import GamepadController
from diffusion_policy.real_world.keystroke_counter import (
    KeystrokeCounter, Key, KeyCode,
)
from diffusion_policy.real_world.real_env import RealEnv


# ==================================================================== #
#                            用户配置                                  #
#         修改完直接 python demo_real_robot.py 即可                    #
# ==================================================================== #

# 数据集保存目录
OUTPUT_DIR = 'real_world_dataset_record/data_record_test_20260522_Gamepad'

# 可视化哪一路 RealSense 相机 (0, 1, 2, ...)
VIS_CAMERA_IDX = 1

# 是否在程序启动时把机械臂初始化到 J_INIT 位姿
INIT_JOINTS = True

# 启动初始位姿 [x, y, z (mm), rx, ry, rz (deg)]
#   INIT_JOINTS=True 时启动会让机械臂运动到这个位姿, 并在到位后做夹爪夹持力初始化
#   INIT_JOINTS=False 时此参数被忽略
#   注意: 必须落在机械臂可达工作空间内, 否则规划失败 / 自动急停
J_INIT = [300, 0, 210.0, 179.0, 0.0, 180.0]

# 机械臂运动速度百分比 (1-100), 越大越快
# 录制时通常用 50-60
PERCENT_OF_SPEED = 50

# 夹爪夹持力 (SDK 单位 0.001 N/m, 范围 0-5000), 在 piper_controller 主循环里每次 GripperCtrl 都会用此值
GRIPPER_EFFORT = 1500

# 控制循环 / 数据记录帧率 (Hz)
# PiPER 机械臂不需要指定目标动作完成时间, 可以一帧一帧发送, 这里同时也是录制频率
FREQUENCY = 10

# 命令延迟 (s), 用于补偿采样到下发指令之间的时间差
COMMAND_LATENCY = 0.01

# 机械臂 CAN 接口名称, 后续接入第二个名称可扩展为双臂
ROBOT_CAN_NAME = 'Piper_Arm'

# 控制 / 录制模式 (三选一)
#   'test'                   仅启动环境, 不下发动作, 用于调试摄像头 / 机械臂连接
#   'Single_Arm_Gamepad_2d'  单臂 - 手柄操控, 仅 X / Y 平面平移 (类似 pushT 任务)
#   'Single_Arm_Gamepad_7d'  单臂 - 手柄操控, 7D 末端位姿 (xyz + rpy + 手爪)
CONTROL_TYPE = 'Single_Arm_Gamepad_7d'

# 手柄按键索引 (gamepad_controller.BUTTON_MAP)
# A=0, B=1, C=2, X=3, Y=4, Z=5
# 注: evdev 命名与各家手柄上印刷的物理键并不严格对应,
#     如果你的手柄上按 Y 实际触发的不是 idx 4, 把下面这个值改成实际触发的索引
GAMEPAD_BTN_A = 0          # 急停
GAMEPAD_BTN_B = 1          # 终止程序
GAMEPAD_BTN_Y = 3          # 删除最近一次录制

# -------------------- 夹爪 action 二值化 (action_10d[9]) --------------------
# 启用后, 录制端把 0-70mm 的连续夹爪开度量化为 {0.0, 1.0} 写入 replay buffer,
# 推理 / 下发端再由 env 内部解码为 {0mm, GRIPPER_BINARY_OPEN_MM}.
# 这是 RT-1 / ALOHA 等系统的常用做法, 二值化夹爪通常显著提升抓取成功率:
#   策略只需学习"开 / 合"两种状态, 不必预测连续值, 也不会在阈值附近半开半合.
#
# 录制时采用双阈值滞回, 避免手爪值贴近阈值时在 buffer 里写出来回切换的 0/1 噪声:
#   gripper_mm <  GRIPPER_BINARIZE_CLOSE_BELOW_MM  →  0.0  (闭合)
#   gripper_mm >  GRIPPER_BINARIZE_OPEN_ABOVE_MM   →  1.0  (张开)
#   两者之间                                        →  保持上一帧
# obs 中的 _griper_position 仍是连续 mm, 不变.
GRIPPER_BINARIZE_ACTION = True            # False = 仍写连续 mm (旧行为)
GRIPPER_BINARIZE_CLOSE_BELOW_MM = 55.0    # 录制时低于此 mm 写 0.0
GRIPPER_BINARIZE_OPEN_ABOVE_MM  = 60.0    # 录制时高于此 mm 写 1.0
GRIPPER_BINARY_OPEN_MM = 68.0             # 推理 / 下发时, 1.0 解码为多少 mm

# ==================================================================== #


VALID_CONTROL_TYPES = (
    'test',
    'Single_Arm_Gamepad_2d',
    'Single_Arm_Gamepad_7d',
)

# 这些模式都启用手柄进程 (用于按键录制控制 + 摇杆遥控)
GAMEPAD_ENABLED_TYPES = (
    'Single_Arm_Gamepad_2d',
    'Single_Arm_Gamepad_7d',
)


def binarize_gripper_mm(
    gripper_mm: float,
    last_binary: float,
    close_below_mm: float,
    open_above_mm: float,
) -> float:
    """把 mm 单位的夹爪开度 (0~70mm) 量化为 {0.0, 1.0}, 双阈值滞回.

    在 close_below_mm 与 open_above_mm 之间的"死区"返回 last_binary,
    避免反馈值贴近阈值时 0/1 反复跳变.
    """
    if gripper_mm < close_below_mm:
        return 0.0
    if gripper_mm > open_above_mm:
        return 1.0
    return last_binary


def main():
    # 校验配置
    assert CONTROL_TYPE in VALID_CONTROL_TYPES, (
        f"CONTROL_TYPE 必须是 {VALID_CONTROL_TYPES} 之一, 当前是 {CONTROL_TYPE!r}"
    )

    # 是否需要开启手柄进程
    use_gamepad = CONTROL_TYPE in GAMEPAD_ENABLED_TYPES

    # 创建一个共享内存管理器 (SharedMemoryManager) 实例
    with SharedMemoryManager() as shm_manager:
        # 同时进入键盘监听 / 手柄 / RealEnv 上下文
        with KeystrokeCounter() as key_counter, \
             GamepadController(shm_manager=shm_manager, openG=use_gamepad) as gl, \
             RealEnv(
                output_dir=OUTPUT_DIR,
                robot_can_name=ROBOT_CAN_NAME,
                obs_image_resolution=(1280, 720),
                frequency=FREQUENCY,
                init_joints=INIT_JOINTS,
                enable_multi_cam_vis=True,
                record_raw_video=True,
                thread_per_video=3,
                video_crf=21,
                shm_manager=shm_manager,
                control_typeA=CONTROL_TYPE,
                gripper_binary=GRIPPER_BINARIZE_ACTION,
                gripper_binary_open_mm=GRIPPER_BINARY_OPEN_MM,
                percent_of_speed=PERCENT_OF_SPEED,
                gripper_effort=GRIPPER_EFFORT,
                j_init=J_INIT,
             ) as env:

            dt = 1 / FREQUENCY
            # 设置 OpenCV 的线程数为 1, 避免多线程引发的潜在问题
            cv2.setNumThreads(1)

            # 等 RealSense 相机稳定
            time.sleep(1.0)
            print('Ready!')
            time.sleep(1.0)

            # 取一次当前位姿作为目标位姿初值
            state = env.get_robot_state()
            arm_pose = state['Piper_Arm_eef_pose']
            griper_pose = state['Piper_Arm_griper_position']
            # 拼成 7D: [x, y, z, rx, ry, rz(deg), gripper(mm)]
            target_pose = np.concatenate([np.asarray(arm_pose).ravel(), [griper_pose]])
            # 用四元数对象跟踪旋转状态, 避免欧拉角不连续 (7D 模式使用)
            target_rot = st.Rotation.from_euler('xyz', target_pose[3:6], degrees=True)

            # 夹爪二值化滞回的初值: 启动时若已张开则记 1.0, 否则记 0.0
            # (中间死区也按 "未张开" 处理, 与 close_below 的语义保持一致)
            last_gripper_binary = (
                1.0 if float(griper_pose) > GRIPPER_BINARIZE_OPEN_ABOVE_MM else 0.0
            )

            # 手柄模式: 准备按键边沿检测的 flag 与单行刷新的 tqdm
            pbar = None
            if use_gamepad:
                button_A_up_updateflag = 1
                button_A_down_updateflag = 1
                button_B_up_updateflag = 1
                button_B_down_updateflag = 1
                button_Y_up_updateflag = 1
                button_Y_down_updateflag = 1
                # 十字键上下不是按钮而是 axis, 自己维护上一帧值做边沿检测
                last_dpad_y = 0.0
                # total=0 + 自定义 bar_format, 退化成单行动态文本输出
                pbar = tqdm(total=0, bar_format='{desc}', leave=True)

            # 获取当前的单调时间戳, 实际给出的是系统开机秒数 (浮点)
            t_start = time.monotonic()
            iter_idx = 0
            stop = False
            is_recording = False

            # 主循环, 直到下达停止命令退出程序
            while not stop:
                # 通过固定的时间间隔 dt 保证每次循环严格按指定频率 (10Hz) 执行
                # 周期开始 → 采样遥控器数据 → 机械臂收到数据 → 动作完成目标
                #   0.0s            0.08s              0.1s              0.2s
                t_cycle_end = t_start + (iter_idx + 1) * dt
                t_sample = t_cycle_end - COMMAND_LATENCY
                t_command_target = t_cycle_end + dt

                # 拉一次观测
                obs = env.get_obs()

                # 处理键盘按键: C 开始 / S 停止 / Backspace 删除 / Q 退出
                press_events = key_counter.get_press_events()
                for key_stroke in press_events:
                    if key_stroke == KeyCode(char='q'):
                        stop = True
                    elif key_stroke == KeyCode(char='c'):
                        # (iter_idx + 2) 表示未来两个周期后的时间点, 确保 episode 开始时
                        # 所有传感器数据的时间戳能正确对齐;
                        # 把基于单调时间的时刻转换为系统时间 (time.time())
                        env.start_episode(
                            t_start + (iter_idx + 2) * dt - time.monotonic() + time.time()
                        )
                        key_counter.clear()
                        is_recording = True
                        print('Recording!')
                    elif key_stroke == KeyCode(char='s'):
                        env.end_episode()
                        key_counter.clear()
                        is_recording = False
                        print('Stopped.')
                    elif key_stroke == Key.backspace:
                        env.drop_episode()
                        key_counter.clear()
                        is_recording = False
                stage = key_counter[Key.space]

                # 摄像头数据可视化
                vis_img = obs[f'camera_{VIS_CAMERA_IDX}'][-1, :, :, ::-1].copy()
                episode_id = env.replay_buffer.n_episodes
                text = f'Episode: {episode_id}, Stage: {stage}'
                if is_recording:
                    text += ', Recording!'

                window_name = f'main_vis_camera_idx {VIS_CAMERA_IDX}'
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 640, 360)  # 16:9 的四分之一屏幕尺寸
                cv2.putText(
                    vis_img,
                    text,
                    (10, 30),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=1,
                    thickness=2,
                    color=(255, 255, 255),
                )
                cv2.imshow(winname=window_name, mat=vis_img)
                cv2.pollKey()

                # 精确等到采样时间点
                precise_wait(t_sample)

                # 不同模式下的动作来源 & 下发
                if use_gamepad:
                    # 拉一次手柄状态
                    gl_state = gl.get_motion_state_transformed()

                    # ---- 通用手柄按键 (两种 gamepad 模式都生效) ----

                    # A 键: 急停
                    if gl.get_button_down(GAMEPAD_BTN_A) and button_A_down_updateflag == 1:
                        print("A键被摁下 ! 触发机械臂急停")
                        button_A_down_updateflag = 0
                        button_A_up_updateflag = 1
                        env.robot_emergency_stop()
                    if gl.get_button_up(GAMEPAD_BTN_A) and button_A_up_updateflag == 1:
                        button_A_up_updateflag = 0
                        button_A_down_updateflag = 1

                    # B 键: 终止程序
                    if gl.get_button_down(GAMEPAD_BTN_B) and button_B_down_updateflag == 1:
                        print("B键被摁下 ! 启动终止程序")
                        button_B_down_updateflag = 0
                        button_B_up_updateflag = 1
                        stop = True
                    if gl.get_button_up(GAMEPAD_BTN_B) and button_B_up_updateflag == 1:
                        button_B_up_updateflag = 0
                        button_B_down_updateflag = 1

                    # 十字键上 / 下: 开始 / 停止录制 (axis, 自己做边沿检测)
                    dpad_y = gl_state[7]
                    # 上方向: -1 (evdev HAT0Y 上=-1, 下=+1, 中立=0)
                    if last_dpad_y > -0.5 and dpad_y <= -0.5:
                        print("十字键 ↑ ! 开始录制")
                        env.start_episode(
                            t_start + (iter_idx + 2) * dt - time.monotonic() + time.time()
                        )
                        is_recording = True
                    if last_dpad_y < 0.5 and dpad_y >= 0.5:
                        print("十字键 ↓ ! 停止录制")
                        env.end_episode()
                        is_recording = False
                    last_dpad_y = dpad_y

                    # Y 键: 删除最近一次录制
                    if gl.get_button_down(GAMEPAD_BTN_Y) and button_Y_down_updateflag == 1:
                        print("Y键被摁下 ! 删除最近一次录制")
                        button_Y_down_updateflag = 0
                        button_Y_up_updateflag = 1
                        env.drop_episode()
                        is_recording = False
                    if gl.get_button_up(GAMEPAD_BTN_Y) and button_Y_up_updateflag == 1:
                        button_Y_up_updateflag = 0
                        button_Y_down_updateflag = 1

                    # Gamepad 2D / 7D: 手柄遥控, 在累积的 target_pose 上做增量更新

                    # 平移增量 (mm / period): 左摇杆 X/Y, 左扳机 Z
                    # 注意: 手柄轴向到机械臂基座坐标的映射, 此处做了一次坐标变换
                    dpos = np.array([
                        -gl_state[1],
                        -gl_state[0],
                         gl_state[2],
                    ]) * (100 / FREQUENCY)
                    # 旋转增量 (deg / period): 右摇杆 RX/RY, 右扳机 RZ (×5 加速)
                    drot = np.array([
                        -gl_state[3],
                         gl_state[4],
                         gl_state[5] * 5.0,
                    ]) * (20 / FREQUENCY)

                    target_pose_old = np.copy(target_pose)  # 越界回退用的副本
                    Over_area = '            '

                    if CONTROL_TYPE == 'Single_Arm_Gamepad_2d':
                        # 2D 模式: 仅左摇杆控制 XY 平面平移, 带工作区圆环限制
                        # 基础参考圆心: j_init = [350, 0, 185.0, 180.0, 0.0, -120.0]
                        target_pose[:2] += dpos[:2]
                        distance_sq = target_pose[0] ** 2 + target_pose[1] ** 2
                        if distance_sq > 420 ** 2 or distance_sq < 100 ** 2:
                            target_pose[:] = target_pose_old
                            Over_area = '超出移动范围'
                    else:
                        # 7D 模式: 左摇杆 XY + 左扳机 Z + 右摇杆 RX/RY + 右扳机 RZ + 十字键左右控制手爪
                        target_pose[:3] += dpos
                        # 四元数累积旋转增量, 避免欧拉角直接相加的奇点问题
                        delta_rot = st.Rotation.from_euler('xyz', drot, degrees=True)
                        target_rot = delta_rot * target_rot
                        # 直接输出截断到 [-180°, 180°] 的欧拉角,
                        # piper_controller 内部会在插值器入口做一次连续化解绕, 发送前再截断,
                        # 固件收到的始终是合法值
                        target_pose[3:6] = target_rot.as_euler('xyz', degrees=True)
                        # 手爪: 十字键右 (+1) = 张开, 左 (-1) = 闭合, 速度 20 mm/s
                        dpad_x = gl_state[6]
                        target_pose[6] = float(np.clip(
                            target_pose[6] + dpad_x * (20.0 / FREQUENCY),
                            0.0, 70.0,
                        ))

                    # 把 7D target_pose ([xyz, rpy_deg, gripper]) 打包成 10D action
                    # ([xyz, rot6d, gripper]), 统一以 Rotation 6D 表示送入 env;
                    # env.exec_actions 内部会解码回 7D 再发给机械臂。
                    if GRIPPER_BINARIZE_ACTION:
                        last_gripper_binary = binarize_gripper_mm(
                            float(target_pose[6]), last_gripper_binary,
                            GRIPPER_BINARIZE_CLOSE_BELOW_MM,
                            GRIPPER_BINARIZE_OPEN_ABOVE_MM,
                        )
                        gripper_action = last_gripper_binary
                    else:
                        gripper_action = float(target_pose[6])
                    action_10d = np.concatenate([
                        target_pose[:3],
                        rpy_to_rot6d_np(target_pose[3:6], degrees=True),
                        [gripper_action],
                    ])

                    if GRIPPER_BINARIZE_ACTION:
                        grip_repr = f"{target_pose[6]:4.1f}mm→{int(last_gripper_binary)}"
                    else:
                        grip_repr = f"{target_pose[6]:4.1f}mm"
                    pbar.set_description(
                        f"位置: X{target_pose[0]:6.1f} Y{target_pose[1]:6.1f} Z{target_pose[2]:6.1f}mm  |  "
                        f"姿态: RX{target_pose[3]:6.1f} RY{target_pose[4]:6.1f} RZ{target_pose[5]:6.1f}°  |  "
                        f"手爪: {grip_repr} {Over_area}"
                    )

                    # 手柄模式把 10D action 喂给 env, 由 env 解码并下发到机械臂。
                    env.exec_actions(
                        actions=[action_10d],   # 10D: [xyz(3), rot6d(6), gripper(1)]
                        timestamps=[t_command_target - time.monotonic() + time.time()],
                        stages=[stage],
                    )
                # 'test' 模式走到这里什么动作都不下发, 仅做摄像头 + 机械臂状态轮询

                # 精确等到周期结束, 进入下一帧
                precise_wait(t_cycle_end)
                iter_idx += 1


if __name__ == '__main__':
    main()
