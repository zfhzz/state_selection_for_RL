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
         learning_starts=100,
         use_sde=True,
         policy_kwargs=dict(log_std_init=-3, net_arch=[500, 300]),
     ),
    "DDPG": dict(
        gamma=0.98,
        buffer_size=200000,
        learning_starts=10000,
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
          "angle_next_waypoint", "maneuver","altitude_data","lidar_data"],
    "6": ["steer","waypoints", "throttle","angle_next_waypoint","maneuver"],
    "7": ["altitude_data","lidar_data","maneuver","angle_next_waypoint","steer","throttle","waypoints"],
    "8": ["altitude_data","lidar_data","maneuver","steer","throttle","waypoints","speed"],
    "9": ["altitude_data","lidar_data","steer","throttle","waypoints","speed"],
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

_CONFIG_3={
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
    "state": states["7"],
    "vae_model": None,
    "action_smoothing": 0.75,
    "reward_fn": "reward_fn5",
    "reward_params": reward_params["reward_fn_5_best"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}
_CONFIG_8={
    "algorithm": "SAC",
    "algorithm_param": algorithm_params["SAC_BEST"],
    "state": states["8"],
    "vae_model": None,
    "action_smoothing": 0.75,
    "reward_fn": "reward_fn5",
    "reward_params": reward_params["reward_fn_5_best"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}
_CONFIG_9={
    "algorithm": "SAC",
    "algorithm_param": algorithm_params["SAC_BEST"],
    "state": states["9"],
    "vae_model": "vae_64_augmentation",
    "action_smoothing": 0.75,
    "reward_fn": "reward_fn5",
    "reward_params": reward_params["reward_fn_5_best"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}
_CONFIG_10={
    "algorithm": "SAC",
    "algorithm_param": algorithm_params["SAC_BEST"],
    "state": states["8"],
    "vae_model": "vae_64_augmentation",
    "action_smoothing": 0.75,
    "reward_fn": "reward_fn5",
    "reward_params": reward_params["reward_fn_5_best"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}
_CONFIG_11={
    "algorithm": "SAC",
    "algorithm_param": algorithm_params["SAC_BEST"],
    "state": states["7"],
    "vae_model": "vae_64_augmentation",
    "action_smoothing": 0.75,
    "reward_fn": "reward_fn5",
    "reward_params": reward_params["reward_fn_5_best"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}

_CONFIG_12 = {
    "algorithm": "DDPG",
    "algorithm_param": algorithm_params["DDPG"],
    "state": states["8"],
    "vae_model": "vae_64",
    "action_smoothing": 0.75,
    "reward_fn": "reward_fn5",
    "reward_params": reward_params["reward_fn_5_default"],
    "obs_res": (160, 80),
    "seed": 100,
    "wrappers": []
}
CONFIGS = {
    "1": _CONFIG_1,
    "2": _CONFIG_2,
    "3": _CONFIG_3,
    "4": _CONFIG_4,
    "5": _CONFIG_5,
    "6": _CONFIG_6,
    "7": _CONFIG_7,
    "8": _CONFIG_8,
    "9": _CONFIG_9,
    "10":_CONFIG_10,
    "11":_CONFIG_11,
    "12":_CONFIG_12,
}

CONFIG = None
#DDPG
# feature_weights_critic = {
#     "altitude_data": 0.9946517944335938,
#     "angle_next_waypoint": 0.6033046841621399,
#     "imu_data": 0.1627999097108841,
#     "invalid_var_0": 0.00882963091135025,
#     "invalid_var_1": 0.011714855208992958,
#     "invalid_var_2": 0.010921134613454342,
#     "Lidar_data": 0.9994789958000183,
#     "maneuver": 0.9895426630973816,
#     "speed": 0.9579286575317383,
#     "steer": 0.9289872050285339,
#     "throttle": 0.9944193959236145,
#     "vae_latent": 0.5902103781700134,
#     "waypoints": 0.9947283864021301,
# }
#
# feature_weights_actor = {
#     "altitude_data": 0.8142852187156677,
#     "angle_next_waypoint": 0.9932556748390198,
#     "imu_data": 0.11016122251749039,
#     "invalid_var_0": 0.10350504517555237,
#     "invalid_var_1": 0.024675412103533745,
#     "invalid_var_2": 0.021998625248670578,
#     "Lidar_data": 0.7175610065460205,
#     "maneuver": 0.9862673282623291,
#     "speed": 0.8173254728317261,
#     "steer": 0.9989685416221619,
#     "throttle": 0.9978266358375549,
#     "vae_latent": 0.3314960300922394,
#     "waypoints": 0.23197148740291595,
# }
#SAC
feature_weights_critic = {
    "altitude_data": 0.9962235689163208,
    "angle_next_waypoint": 0.9888145327568054,
    "imu_data": 0.49465155601501465,
    "invalid_var_0": 0.02397884987294674,
    "invalid_var_1": 0.015113797970116138,
    "invalid_var_2": 0.0176237765699625,
    "Lidar_data": 0.8142852187156677,
    "maneuver": 0.9932286143302917,
    "speed": 0.44172903895378113,
    "steer": 0.9912761449813843,
    "throttle": 0.9967185854911804,
    "vae_latent": 0.49306240677833557,
    "waypoints": 0.9639168977737427,
}

feature_weights_actor = {
    "altitude_data": 0.9932556748390198,
    "angle_next_waypoint": 0.9923030734062195,
    "imu_data": 0.5871341228485107,
    "invalid_var_0": 0.10350504517555237,
    "invalid_var_1": 0.09429684281349182,
    "invalid_var_2": 0.09469428658485413,
    "Lidar_data": 0.8142852187156677,
    "maneuver": 0.921623945236206,
    "speed": 0.5164821147918701,
    "steer": 0.9911620616912842,
    "throttle": 0.9949691295623779,
    "vae_latent": 0.5860557556152344,
    "waypoints": 0.6110145449638367,
}

def set_config(config_name):
    global CONFIG
    CONFIG = CONFIGS[config_name]


def get_config():
    return CONFIG
