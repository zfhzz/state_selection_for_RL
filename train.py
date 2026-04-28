import warnings
import os

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import subprocess
import argparse
import config
import time
import numpy as np
import pandas as pd

start_time = time.time()
print(f"[INFO] 训练开始时间：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

parser = argparse.ArgumentParser(description="Trains a CARLA agent")
parser.add_argument("--host",default="localhost",type=str,help="启动carla的IP地址,一般在本地跑的话应该就是(127.0.0.1)")
parser.add_argument("--port",default=2000,type=int,help="启动carla的端口号")
parser.add_argument("--total_timesteps",type=int,default=1e6,help="总的训练步数")
parser.add_argument("--no_render",action="store_false",help="是否采用无渲染模式")
parser.add_argument("--fps", type=int, default=15, help="环境帧数")
parser.add_argument("--num_checkpoints", type=int, default=10, help="检查点频率")
parser.add_argument("--config",type=str,default="2",help="采用的算法config")
parser.add_argument("--reload_model", type=str, default="", help="Path to a model to reload")

args = vars(parser.parse_args())
config.set_config(args["config"])

# from stable_baselines3 import SAC,PPO,DDPG
# from stable_baselines3.common.logger import configure

from config import CONFIG, feature_weights_critic
from carla_env.envs.carla_route_env import CarlaRouteEnv
from carla_env.state_commons import load_vae,create_encode_state_fn
from carla_env.rewards import reward_functions
from utils import parse_wrapper_class,write_json,HParamCallback,TensorboardCallback,get_space_dim

from  SBRL import PPO,DDPG,SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import CheckpointCallback
log_dir='tensorboard'
os.makedirs(log_dir, exist_ok=True)
reload_model = args["reload_model"]
total_timesteps = args["total_timesteps"]

seed = CONFIG["seed"]

algorithm_dict = {"PPO": PPO,"SAC":SAC,"DDPG":DDPG}

if CONFIG["algorithm"] not in algorithm_dict:
    raise ValueError("Invaild algorithm name")

#获取RL算法
AlgorithmRL = algorithm_dict[CONFIG["algorithm"]]
vae=None
#加载vae模型
if CONFIG["vae_model"]:
    vae = load_vae(f'.\\vae\\log_dir\\{CONFIG["vae_model"]}', 64)

'一些比较关键的设置'
invalid_variable=[10,20,30] #无关变量的维度如[10,20,30,40]
invalid_range=[-1,1] #无关变量的范围,只有两个维度 如[-1,1]
"DAFS:原论文当中的方法,只对critic网络做权重重分配"
"DAFS_AC:对Actor和Critic同时做权重分配"
"SAN_local:局部自注意力模块"
"SAN_global:全局自注意力模块"
"DAFS_AC_full_state"
"MADA：Multi-head Action-Decoupled Adaptive 将动作拆分,critic还是保持不变"
"MADAA：Multi-head Action-Decoupled Adaptive-atonic 将动作拆分到原子级别的动作"
#SAC,DDPG
"DAFS:只修改了Q(s,a)当中的s为s'"
"DAFS_AC:将修改过后的s'输入到critic当中，生成新的a',利用Q(s',a')取拟合targetQ"
"fixed_feature"
"E2E"
"E2E_AC"
state_selection_pattern="E2E_AC"
state_selection_num = 9
extend_dim=1 #启动维度扩展，主要扩展一维向量
use_normalization=False #是否启动向量标准化
town=2
#加载state
observation_space, encode_state_fn, decode_vae_fn,seg_state_dict= create_encode_state_fn(vae, CONFIG["state"],invalid_variable,invalid_range,extend_dim,use_normalization)

# --- 权重字典转化为有序数值列表 (List/Tensor) ---
# 1. 确定当前状态包含的所有特征，并按字典序排序
# 注意：CONFIG["state"] 是特征名列表，vae_latent 和 invalid_var 是额外加入的
all_active_features = list(CONFIG["state"])
if CONFIG["vae_model"]:
    all_active_features.append("vae_latent")
if invalid_variable:
    for i in range(len(invalid_variable)):
        all_active_features.append(f"invalid_var_{i}")

# 2. 关键：执行字典序排序，确保与 Gym 的 Dict 空间对齐
sorted_feature_names = sorted(all_active_features)

# 3. 构造数值列表格式的字典
# 结果形式为 {"actor": [0.99, 0.51, ...], "critic": [0.99, 0.44, ...]}
feature_weights_num_dict = {
    "actor": [config.feature_weights_actor.get(name, 1.0) for name in sorted_feature_names],
    "critic": [config.feature_weights_critic.get(name, 1.0) for name in sorted_feature_names]
}

# 打印转换结果，方便调试
if state_selection_pattern == "fixed_feature":
    print(f"[INFO] 特征排序顺序: {sorted_feature_names}")
    print(f"[INFO] Actor 数值权重: {feature_weights_num_dict['actor']}")
    print(f"[INFO] Critic 数值权重: {feature_weights_num_dict['critic']}")


env=None
env = CarlaRouteEnv(obs_res=CONFIG["obs_res"], host=args["host"], port=args["port"],
                    reward_fn=reward_functions[CONFIG["reward_fn"]],
                    observation_space=observation_space,start_carla=True,
                    encode_state_fn=encode_state_fn, decode_vae_fn=decode_vae_fn,
                    fps=args["fps"], action_smoothing=CONFIG["action_smoothing"],
                    action_space_type='continuous', activate_spectator=True, activate_render=True,town=town)

# #给环境加包装
for wrapper_class_str in CONFIG["wrappers"]:
    wrap_class, wrap_params = parse_wrapper_class(wrapper_class_str)
    env = wrap_class(env, *wrap_params)

if reload_model == "":
    model = AlgorithmRL('MultiInputPolicy',env,verbose=1,
                        seed=seed,tensorboard_log=log_dir,
                        device='cuda',**CONFIG["algorithm_param"],
                        seg_state_dict=seg_state_dict,
                        state_selection_pattern=state_selection_pattern,
                        state_selection_num=state_selection_num,
                        feature_weights_actor=feature_weights_num_dict['actor'],
                        feature_weights_critic=feature_weights_num_dict['critic']
                        )
    model_suffix = f"{int(time.time())}_id{args['config']}"
else:
    model = AlgorithmRL.load(reload_model, env=env, device='cuda', seed=seed, **CONFIG["algorithm_param"])
    model_suffix = f"{reload_model.split('/')[-2].split('_')[-1]}_finetuning"

'存储文件夹明明'

'1.算法名字'
model_name = CONFIG["algorithm"]
model_name += "_config"+args["config"]
'2采用了DAFS算法做状态选择'
if state_selection_pattern!="":
    model_name+="_"+state_selection_pattern
    if state_selection_pattern == "E2E" or state_selection_pattern == "E2E_AC":
        model_name+=f"_{state_selection_num}"
'3无关变量的维度'
if len(invalid_variable) > 0:
    model_name+="_("
    for i in range(len(invalid_variable)):
        model_name+=f"{invalid_variable[i]}"
        if i != len(invalid_variable)-1:
            model_name+=','
    model_name+=")"
'4无关变量的维度'
if len(invalid_range) > 0:
    model_name+="_range("
    for i in range(len(invalid_range)):
        model_name+=f"{invalid_range[i]}"
        if i != len(invalid_range)-1:
            model_name+=','
    model_name+=")"
'5是否采用维度归一化'
if use_normalization:
    model_name+="_Normalization"
'6维度扩展'
if extend_dim > 1:
    model_name += f"_ext{extend_dim}"
'7城镇名字'
model_name+=f"_Town{town}"
'8防止重名机制'
new_model_name=model_name
model_dir = os.path.join(log_dir, model_name)
new_model_dir=model_dir
num=2
while os.path.exists(new_model_dir):
    new_model_name=model_name+f"_{num}"
    new_model_dir=os.path.join(log_dir,new_model_name)
    num+=1
model_name=new_model_name
model_dir=new_model_dir
new_logger = configure(model_dir, ["stdout", "csv", "tensorboard"])
model.set_logger(new_logger)
write_json(CONFIG, os.path.join(model_dir, 'config.json'))

#
model.learn(
    total_timesteps=total_timesteps,  # 总训练步数
    callback=[
        HParamCallback(CONFIG),  # 记录超参数到TensorBoard
        TensorboardCallback(1),  # 记录自定义指标到TensorBoard
        CheckpointCallback(      # 定期保存模型 checkpoint
            save_freq=total_timesteps // args["num_checkpoints"],  # 保存频率（每多少步保存一次）
            save_path=model_dir,  # 保存路径
            name_prefix="model"   # 模型文件前缀
        )
    ],
    reset_num_timesteps=False,  # 不重置时间步计数器（适用于微调预训练模型的场景）
    save_path=model_dir,
)
success_csv_path = os.path.join(model_dir, "success_states.csv")
# 将列表转换为 DataFrame
# 注意：env.success_states 可能是个 list，这里直接转换
df_success = pd.DataFrame(env.success_states, columns=["is_success"])
# 保存为 CSV
df_success.to_csv(success_csv_path, index=False)
print(f"Success states saved to: {success_csv_path}")

end_time = time.time()
elapsed = end_time - start_time
h, m, s = int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)
print(f"[INFO] 训练结束时间：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
print(f"[INFO] 总运行时间：{h:02d}小时 {m:02d}分钟 {s:02d}秒")


result = subprocess.run('netstat -ano | findstr ":2000"', shell=True, capture_output=True, text=True)

for line in result.stdout.splitlines():
    parts = line.split()
    if len(parts) >= 5:
        pid = parts[-1]
        print(f"正在结束占用2000端口的进程 PID: {pid}")
        os.system(f"taskkill /PID {pid} /F")
