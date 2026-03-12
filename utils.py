#动态调整学习率
import math
import gym
import numpy as np
import json
import cv2
import pygame
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import HParam
#动态学习率调整函数，用于平滑地降低学习率

def get_space_dim(space):
    if isinstance(space, gym.spaces.Box):
        return int(np.prod(space.shape))
    elif isinstance(space, gym.spaces.Dict):
        # 对每个子空间递归求维度然后累加
        return sum(get_space_dim(subspace) for subspace in space.spaces.values())
    else:
        raise NotImplementedError(f"暂不支持该类型: {type(space)}")

def lr_schedule(initial_value: float, end_value: float, rate: float):
    #学习率衰减函数
    # print(initial_value)
    # print(end_value)
    # print(rate)
    def func(progress_remaining:float):
        if progress_remaining <= 0:
            return end_value

        return end_value + (initial_value - end_value) * (10**(rate * math.log10(progress_remaining)))

    func.__str__ = lambda: f"lr_schedule({initial_value}, {end_value}, {rate})"
    lr_schedule.__str__ = lambda: f"lr_schedule({initial_value}, {end_value}, {rate})"

    return func

class VideoRecorder():
    def __init__(self, filename, frame_size, fps=30):
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.video_writer = cv2.VideoWriter(filename, fourcc, int(fps), (frame_size[1], frame_size[0]))

    def add_frame(self, frame):
        self.video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def release(self):
        self.video_writer.release()

    def __del__(self):
        self.release()

#保存最近 horizon 步的观测和动作历史,并将历史观测和动作拼接，作为新观测返回
class HistoryWrapperObsDict(gym.Wrapper):
    def __init__(self, env: gym.Env, horizon: int = 2, obs_key: str = 'vae_latent') -> object:
        self.obs_key = obs_key  # 观测字典中需要处理的键
        # 验证观测空间类型（必须是Box类型）
        assert isinstance(env.observation_space.spaces[obs_key], gym.spaces.Box)

        # 获取原始观测和动作空间
        wrapped_obs_space = env.observation_space.spaces[self.obs_key]
        wrapped_action_space = env.action_space

        # 计算新观测空间的上下界（重复horizon次原始空间的边界）
        low_obs = np.repeat(wrapped_obs_space.low, horizon, axis=-1)  # 观测历史的下界
        high_obs = np.repeat(wrapped_obs_space.high, horizon, axis=-1)  # 观测历史的上界
        low_action = np.repeat(wrapped_action_space.low, horizon, axis=-1)  # 动作历史的下界
        high_action = np.repeat(wrapped_action_space.high, horizon, axis=-1)  # 动作历史的上界

        # 拼接观测历史和动作历史的边界，作为新的观测空间边界
        low = np.concatenate((low_obs, low_action))
        high = np.concatenate((high_obs, high_action))
        # 更新环境的观测空间
        env.observation_space.spaces[obs_key] = gym.spaces.Box(
            low=low, high=high, dtype=wrapped_obs_space.dtype
        )

        super().__init__(env)

        # 初始化历史存储变量
        self.horizon = horizon  # 历史长度
        self.obs_history = np.zeros(low_obs.shape, low_obs.dtype)  # 观测历史缓存
        self.action_history = np.zeros(low_action.shape, low_action.dtype)  # 动作历史缓存

    def _create_obs_from_history(self):
        """拼接观测历史和动作历史，生成新的观测"""
        return np.concatenate((self.obs_history, self.action_history))

    def reset(self):
        """重置环境时，清空历史并初始化第一个观测"""
        self.obs_history[...] = 0  # 清空观测历史
        self.action_history[...] = 0  # 清空动作历史
        obs_dict = self.env.reset()  # 调用原始环境的reset
        obs = obs_dict[self.obs_key]
        # 将初始观测存入历史的最后位置
        self.obs_history[..., -obs.shape[-1]:] = obs
        # 更新观测字典
        obs_dict[self.obs_key] = self._create_obs_from_history()
        return obs_dict

    def step(self, action):
        """执行动作后，更新历史并返回包含历史的新观测"""
        # 调用原始环境的step
        obs_dict, reward, done, info = self.env.step(action)
        obs = obs_dict[self.obs_key]
        last_ax_size = obs.shape[-1]  # 观测的最后一个维度大小

        # 滚动观测历史（移除最旧的观测，加入新观测）
        self.obs_history = np.roll(self.obs_history, shift=-last_ax_size, axis=-1)
        self.obs_history[..., -obs.shape[-1]:] = obs

        # 滚动动作历史（移除最旧的动作，加入新动作）
        self.action_history = np.roll(self.action_history, shift=-action.shape[-1], axis=-1)
        self.action_history[..., -action.shape[-1]:] = action

        # 更新观测字典
        obs_dict[self.obs_key] = self._create_obs_from_history()
        return obs_dict, reward, done, info


#即重复执行同一个动作 skip 次，只返回最后一帧的观测，同时累加奖励
class FrameSkip(gym.Wrapper):
    def __init__(self,env:gym.Env,skip:int = 4):
        super().__init__(env)
        self._skip = skip

    def step(self, action: np.ndarray):
        total_reward = 0.0  # 累计奖励
        done = None
        for _ in range(self._skip):
            # 重复执行动作
            obs, reward, done, info = self.env.step(action)
            total_reward += reward
            if done:  # 如果环境终止，提前退出循环
                break
        # 返回最后一帧的观测和累计奖励
        return obs, total_reward, done, info

    def reset(self):
        """重置环境，直接调用原始环境的reset"""
        return self.env.reset()

class HParamCallback(BaseCallback):
    def __init__(self,config):
        super().__init__()
        self.config=config

    def _on_rollout_start(self) -> None:
        #处理超参数格式，确保能被TensorBoard准确记录
        hparam_dict={}
        for k,v in self.config.items():
            # 字符串数字转为int（如"100"→100）
            if isinstance(v, str) and v.isnumeric():
                hparam_dict[k] = int(v)
            # 嵌套字典转为字符串（避免JSON序列化问题）
            elif isinstance(v, dict):
                hparam_dict[k] = dict()
                for k_inner, v_inner in v.items():
                    hparam_dict[k][k_inner] = v_inner.__str__()
                hparam_dict[k] = str(hparam_dict[k])
            # 其他类型转为字符串
            else:
                hparam_dict[k] = v.__str__()

        metric_dict = {
            "rollout/ep_len_mean": 0,  # 平均回合长度
            "train/value_loss": 0,     # 价值函数损失
        }

        # 将超参数和关联指标记录到TensorBoard
        self.logger.record(
            "hparams",  # 记录的标签（对应TensorBoard的HPARAMS页）
            HParam(hparam_dict, metric_dict),  # 封装超参数和指标
            exclude=("stdout", "log", "json", "csv")  # 排除其他日志输出
        )

    def _on_step(self) -> bool:
        return True

class TensorboardCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        # 当回合结束时（dones[0]为True，即第一个环境的回合结束）
        if self.locals['dones'][0]:
            # 从环境返回的info字典中提取自定义指标并记录
            self.logger.record("custom/total_reward", self.locals['infos'][0]['total_reward'])  # 总奖励
            self.logger.record("custom/routes_completed", self.locals['infos'][0]['routes_completed'])  # 完成的路线数
            self.logger.record("custom/total_distance", self.locals['infos'][0]['total_distance'])  # 总距离
            self.logger.record("custom/avg_center_dev", self.locals['infos'][0]['avg_center_dev'])  # 平均中心偏差
            self.logger.record("custom/avg_speed", self.locals['infos'][0]['avg_speed'])  # 平均速度
            self.logger.record("custom/mean_reward", self.locals['infos'][0]['mean_reward'])  # 平均奖励
            # 将记录的指标写入TensorBoard（按当前时间步）
            self.logger.dump(self.num_timesteps)
        # 返回True表示继续训练
        return True

def parse_wrapper_class(wrapper_class_str:str):
    #分割类名和参数
    wrap_class, wrap_params = wrapper_class_str.split("_", 1)
    #分割参数列表
    wrap_params = wrap_params.split("_")
    #数字参数转化为int类型
    wrap_params = [int(param) if param.isnumeric() else param for param in wrap_params]

    if wrap_class == "HistoryWrapperObsDict":
        return HistoryWrapperObsDict, wrap_params
    elif wrap_class == "FrameSkip":
        return FrameSkip, wrap_params

def write_json(data,path):
    config_dict = {}
    with open(path, 'w', encoding='utf-8') as f:
        for k, v in data.items():
            if isinstance(v, str) and v.isnumeric():
                config_dict[k] = int(v)
            elif isinstance(v, dict):
                config_dict[k] = dict()
                for k_inner, v_inner in v.items():
                    config_dict[k][k_inner] = v_inner.__str__()
                config_dict[k] = str(config_dict[k])
            else:
                config_dict[k] = v.__str__()
        json.dump(config_dict, f, indent=4)


class VideoRecorderCallback(BaseCallback):
    def __init__(self, video_path, frame_size, video_length=-1, fps=30, skip_frame=1, verbose=0):
        super().__init__(verbose)
        self.video_recorder = VideoRecorder(video_path, frame_size, fps)
        self.max_length = video_length
        self.skip_frame = skip_frame

    def _on_step(self) -> bool:
        # Add frame to video
        if self.max_length != -1 and self.num_timesteps > self.max_length:
            self.video_recorder.release()
            return False
        # Skip every 4 frames to reduce video size
        if self.num_timesteps % self.skip_frame != 0:
            return True
        display = self.training_env.unwrapped.envs[0].env.display
        frame = np.array(pygame.surfarray.array3d(display), dtype=np.uint8).transpose([1, 0, 2])

        self.video_recorder.add_frame(frame)
        return True

    def _on_training_end(self) -> None:
        self.video_recorder.release()
