import torch as th
from stable_baselines3.common.noise import NormalActionNoise
import numpy as np
from utils import lr_schedule

algorithm_params={
    "PPO":dict(
        learning_rate=lr_schedule(1e-4,1e-6,2),#学习率调整函数
        gamma=0.98,#奖励衰减系数
        gae_lambda=0.95,#优势函数估计参数
        clip_range=0.2,
        ent_coef=0.05,#熵正则化系数
        n_epochs=10,#采样后的训练轮数
        n_steps=1024,#一次采样的步数
        policy_kwargs=dict(activation_fn=th.nn.ReLU,
                           net_arch=[dict(pi=[500, 300], vf=[500, 300])])#激活函数为relu，策略网络和价值网络的层数和神经网络单元数
    ),
     "SAC_BEST": dict(
         learning_rate=lr_schedule(1e-4, 5e-7, 2),
         buffer_size=300000,
         batch_size=256,
         ent_coef='auto',
         gamma=0.98,
         tau=0.02,
         train_freq=64,
         gradient_steps=64,
         learning_starts=10000,
         use_sde=True,
         policy_kwargs=dict(log_std_init=-3, net_arch=[500, 300]),
     ),
    "DDPG": dict(
        gamma=0.98,
        buffer_size=200000,
        learning_starts=100,
        action_noise=NormalActionNoise(mean=np.zeros(2), sigma=0.5 * np.ones(2)),
        gradient_steps=-1,
        learning_rate=lr_schedule(5e-4, 1e-6, 2),
        policy_kwargs=dict(net_arch=[400, 300]),
    ),
}

states = {
    "1": ["steer", "throttle", "speed", "angle_next_waypoint", "maneuver"],
    "2": ["steer", "throttle", "speed",  "maneuver"],
    "3": ["steer", "throttle", "speed", "waypoints"],
    "4": ["steer", "throttle", "speed", "angle_next_waypoint", "maneuver", "distance_goal"],
    "5": ["steer", "throttle", "speed", "waypoints","imu_data",
          "angle_next_waypoint", "maneuver","altitude_data","Lidar_data"],
    "6": ["steer","waypoints", "throttle","angle_next_waypoint","maneuver"],
    "7": ["altitude_data","Lidar_data","maneuver","angle_next_waypoint","steer","throttle","waypoints"],
    "8": ["altitude_data","Lidar_data","maneuver","angle_next_waypoint","steer","throttle","waypoints","speed"],
}

reward_params = {
    "reward_fn_5_default":dict(
        early_stop=True,
        min_speed=20.0,  # km/h
        max_speed=35.0,  # km/h
        target_speed=25.0,  # kmh
        max_distance=2.0,  # Max distance from center before terminating
        max_std_center_lane=0.4,
        max_angle_center_lane=60,

        penalty_reward=-10,
    ),
    "reward_fn_5_best": dict(
        early_stop=True,
        min_speed=20.0,  # km/h
        max_speed=35.0,  # km/h
        target_speed=25.0,  # kmh
        max_distance=2.0,  # Max distance from center before terminating
        max_std_center_lane=0.35,
        max_angle_center_lane=90,
        penalty_reward=-10,
    ),
}

_CONFIG_1={
    "algorithm":"PPO",
    "algorithm_param":algorithm_params["PPO"],
    "state":states['3'],
    "vae_model":"vae_64",
    "action_smoothing":0.75,
    "reward_fn": "reward_fn5",
    "reward_params":reward_params["reward_fn_5_default"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}

_CONFIG_BEST={
    "algorithm": "SAC",
    "algorithm_param": algorithm_params["SAC_BEST"],
    "state": states["5"],
    "vae_model": "vae_64_augmentation",
    "action_smoothing": 0.75,
    "reward_fn": "reward_fn5",
    "reward_params": reward_params["reward_fn_5_best"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}
_CONFIG_2 = {
    "algorithm": "DDPG",
    "algorithm_param": algorithm_params["DDPG"],
    "state": states["5"],
    "vae_model": "vae_64",
    "action_smoothing": 0.75,
    "reward_fn": "reward_fn5",
    "reward_params": reward_params["reward_fn_5_default"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}

_CONFIG_4={
    "algorithm":"PPO",
    "algorithm_param":algorithm_params["PPO"],
    "state":states['5'],
    "vae_model":"vae_64",
    "action_smoothing":0.75,
    "reward_fn": "reward_fn5",
    "reward_params":reward_params["reward_fn_5_default"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}
#状态消融专属配置
_CONFIG_5={
    "algorithm":"PPO",
    "algorithm_param":algorithm_params["PPO"],
    "state":states['6'],
    "vae_model":"vae_64",
    "action_smoothing":0.75,
    "reward_fn": "reward_fn5",
    "reward_params":reward_params["reward_fn_5_default"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}
_CONFIG_6 = {
    "algorithm": "DDPG",
    "algorithm_param": algorithm_params["DDPG"],
    "state": states["8"],
    "vae_model": None,
    "action_smoothing": 0.75,
    "reward_fn": "reward_fn5",
    "reward_params": reward_params["reward_fn_5_default"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}
_CONFIG_7={
    "algorithm": "SAC",
    "algorithm_param": algorithm_params["SAC_BEST"],
    "state": states["5"],
    "vae_model": None,
    "action_smoothing": 0.75,
    "reward_fn": "reward_fn5",
    "reward_params": reward_params["reward_fn_5_best"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}

CONFIGS = {
    "1": _CONFIG_1,
    "2": _CONFIG_2,
    "3": _CONFIG_BEST,
    "4": _CONFIG_4,
    "5": _CONFIG_5,
    "6": _CONFIG_6,
    "7": _CONFIG_7,
}

CONFIG = None

def set_config(config_name):
    global CONFIG
    CONFIG = CONFIGS[config_name]


def get_config():
    return CONFIG
