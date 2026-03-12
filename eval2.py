import os
import argparse
import numpy as np
import config
import pandas as pd
import subprocess
from utils import lr_schedule

parser = argparse.ArgumentParser(description="Eval a CARLA agent")
parser.add_argument("--host", default="localhost", type=str, help="IP of the host server (default: 127.0.0.1)")
parser.add_argument("--port", default=2000, type=int, help="TCP port to listen to (default: 2000)")
# parser.add_argument("--model", type=str, default="", required=True, help="Path to a model evaluate")
parser.add_argument("--model", type=str, default="D:\VLM-RL\pythonProject\Data\old_tensorboard\PPO_config4_MADA_(10,20,30)_range(-1,1)_Town2\model_1000000_steps.zip", help="Path to a model evaluate")
parser.add_argument("--no_render", action="store_false", help="If True, render the environment")
parser.add_argument("--fps", type=int, default=15, help="FPS to render the environment")
parser.add_argument("--no_record_video", action="store_false", help="If True, record video of the evaluation")
parser.add_argument("--config", type=str, default="4", help="Config to use (default: 1)")

args = vars(parser.parse_args())
config.set_config(args["config"])

from SBRL import PPO,SAC

from carla_env.wrappers import vector, get_displacement_vector
from carla_env.envs.carla_route_env import CarlaRouteEnv
from carla_env.state_commons import create_encode_state_fn, load_vae
from carla_env.rewards import reward_functions
from utils import parse_wrapper_class,VideoRecorder


from config import CONFIG
from vae.utils.misc import LSIZE
from eval_plots import plot_eval, summary_eval

def run_eval(env, model, model_path=None, record_video=False):
    model_name = os.path.basename(model_path)
    log_path = os.path.join(os.path.dirname(model_path), 'eval')
    os.makedirs(log_path, exist_ok=True)
    video_path = os.path.join(log_path, model_name.replace(".zip", "_eval.avi"))
    csv_path = os.path.join(log_path, model_name.replace(".zip", "_eval.csv"))
    print(model_path)

    model_id = f"{model_path.split(os.sep)[-2]}-{model_name.split('_')[-2]}"
    # vec_env = model.get_env()
    state = env.reset()
    rendered_frame = env.render(mode="rgb_array")

    columns = ["model_id", "episode", "step", "throttle", "steer", "vehicle_location_x", "vehicle_location_y",
               "reward", "distance", "speed", "center_dev", "angle_next_waypoint", "waypoint_x", "waypoint_y",
               "route_x", "route_y"]
    df = pd.DataFrame(columns=columns)

    # Init video recording
    if record_video:
        print("Recording video to {} ({}x{}x{}@{}fps)".format(video_path, *rendered_frame.shape,int(env.fps)))
        video_recorder = VideoRecorder(video_path,frame_size=rendered_frame.shape,fps=env.fps)
        video_recorder.add_frame(rendered_frame)
    else:
        video_recorder = None

    episode_idx = 0
    # While non-terminal state
    print("Episode ", episode_idx)
    saved_route = False
    while episode_idx < 4:
        env.extra_info.append("Evaluation")
        action, _states = model.predict(state, deterministic=True)
        state, reward, dones, info = env.step(action)
        if env.step_count >= 150 and env.current_waypoint_index == 0:
            dones = True

        # Save route at the beginning of the episode
        if not saved_route:
            initial_heading = np.deg2rad(env.vehicle.get_transform().rotation.yaw)
            initial_vehicle_location = vector(env.vehicle.get_location())
            # Save the route to plot them later
            for way in env.route_waypoints:
                route_relative = get_displacement_vector(initial_vehicle_location,
                                                         vector(way[0].transform.location),
                                                         initial_heading)
                new_row = pd.DataFrame([['route', env.episode_idx, route_relative[0], route_relative[1]]],
                                       columns=["model_id", "episode", "route_x", "route_y"])
                df = pd.concat([df, new_row], ignore_index=True)
            saved_route = True

        vehicle_relative = get_displacement_vector(initial_vehicle_location, vector(env.vehicle.get_location()),
                                                   initial_heading)
        waypoint_relative = get_displacement_vector(initial_vehicle_location,
                                                    vector(env.current_waypoint.transform.location), initial_heading)

        new_row = pd.DataFrame(
            [[model_id, env.episode_idx, env.step_count, env.vehicle.control.throttle, env.vehicle.control.steer,
              vehicle_relative[0], vehicle_relative[1], reward,
              env.distance_traveled,
              env.vehicle.get_speed(), env.distance_from_center,
              np.rad2deg(env.vehicle.get_angle(env.current_waypoint)),
              waypoint_relative[0], waypoint_relative[1], None, None
              ]], columns=columns)
        df = pd.concat([df, new_row], ignore_index=True)

        # Add frame
        rendered_frame = env.render(mode="rgb_array")
        if record_video:
            video_recorder.add_frame(rendered_frame)
        if dones:
            state = env.reset()
            episode_idx += 1
            saved_route = False
            print("Episode ", episode_idx)

    # Release video
    if record_video:
        video_recorder.release()

    df.to_csv(csv_path, index=False)
    plot_eval([csv_path])
    summary_eval(csv_path)


if __name__ == "__main__":
    model_path=args['model']

    algorithm_dict = {"PPO": PPO}
    if CONFIG["algorithm"] not in algorithm_dict:
        raise ValueError("Invalid algorithm name")

    AlgorithmRL = algorithm_dict[CONFIG["algorithm"]]
    vae = None
    # 加载vae模型
    if CONFIG["vae_model"]:
        vae = load_vae(f'.\\vae\\log_dir\\{CONFIG["vae_model"]}', 64)

    '一些比较关键的设置'
    invalid_variable = [10,20,30]  # 无关变量的维度如[10,20,30,40]
    invalid_range = [-1,1]  # 无关变量的范围,只有两个维度 如[-1,1]
    "DAFS:原论文当中的方法,只对critic网络做权重重分配"
    "DAFS_AC:对Actor和Critic同时做权重分配"
    state_selection_pattern = "MADA"  # 是否启动DAFS状态选择算法
    extend_dim = 1  # 启动维度扩展，主要扩展一维向量
    use_normalization = False  # 是否启动向量标准化
    town = 2
    # 加载state
    observation_space, encode_state_fn, decode_vae_fn, seg_state_dict = create_encode_state_fn(vae, CONFIG["state"],
                                                                                               invalid_variable,
                                                                                               invalid_range,
                                                                                               extend_dim,
                                                                                               use_normalization)

    env = None
    env = CarlaRouteEnv(obs_res=CONFIG["obs_res"], host=args["host"], port=args["port"],
                        reward_fn=reward_functions[CONFIG["reward_fn"]],
                        observation_space=observation_space, start_carla=True,
                        encode_state_fn=encode_state_fn, decode_vae_fn=decode_vae_fn,
                        fps=args["fps"], action_smoothing=CONFIG["action_smoothing"],eval=True,
                        action_space_type='continuous', activate_spectator=True, activate_render=True, town=town)

    # #给环境加包装
    for wrapper_class_str in CONFIG["wrappers"]:
        wrap_class, wrap_params = parse_wrapper_class(wrapper_class_str)
        env = wrap_class(env, *wrap_params)

    model = AlgorithmRL.load(model_path, env=env, device='cuda',seg_state_dict=seg_state_dict,state_selection_pattern=state_selection_pattern,learning_rate=lr_schedule(1e-4,1e-6,2))


    run_eval(env, model, model_path, record_video=args['no_record_video'])

    result = subprocess.run('netstat -ano | findstr ":2000"', shell=True, capture_output=True, text=True)

    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 5:
            pid = parts[-1]
            print(f"正在结束占用2000端口的进程 PID: {pid}")
            os.system(f"taskkill /PID {pid} /F")