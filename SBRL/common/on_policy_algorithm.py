import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, Union

import numpy as np
import torch as th
from gymnasium import spaces

from SBRL.common.base_class import BaseAlgorithm
from SBRL.common.buffer import BaseBuffer,RolloutBuffer,DictRolloutBuffer
from SBRL.common.policies import ActorCriticPolicy
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import obs_as_tensor, safe_mean
from stable_baselines3.common.vec_env import VecEnv


SelfOnPolicyAlgorithm = TypeVar("SelfOnPolicyAlgorithm", bound="OnPolicyAlgorithm")

class OnPolicyAlgorithm(BaseAlgorithm):
    rollout_buffer: RolloutBuffer
    policy: ActorCriticPolicy
    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule],
        n_steps: int,
        gamma: float,
        gae_lambda: float,
        ent_coef: float,
        vf_coef: float,
        max_grad_norm: float,
        use_sde: bool,
        sde_sample_freq: int,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        monitor_wrapper: bool = True,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        supported_action_spaces: Optional[Tuple[Type[spaces.Space], ...]] = None,
        seg_state_dict:Dict[str, int] = None,
        state_selection_pattern: str = None
    ):
        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            support_multi_env=True,
            seed=seed,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            supported_action_spaces=supported_action_spaces,
            seg_state_dict=seg_state_dict,
        )

        self.n_steps = n_steps
        '则扣因子γ'
        self.gamma = gamma
        '优势函数估计因子lamda'
        self.gae_lambda = gae_lambda
        '熵系数'
        self.ent_coef = ent_coef
        'value_function系数'
        self.vf_coef = vf_coef
        '默认为0.5'
        self.max_grad_norm = max_grad_norm
        self.state_selection_pattern = state_selection_pattern
        if _init_setup_model:
            self._setup_model()

    "初始化buffer、policy以及optimizer"
    def _setup_model(self) -> None:
        '如果学习率是浮点数，则直接返回，如果不是浮点的话确保其可被调用'
        self._setup_lr_schedule()
        '设置随机种子'
        self.set_random_seed(self.seed)

        "更具space的类型选择不同的buffer实例化"
        buffer_cls = DictRolloutBuffer if isinstance(self.observation_space,spaces.Dict) else RolloutBuffer

        self.rollout_buffer = buffer_cls(
            self.n_steps,
            self.observation_space,
            self.action_space,
            device=self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs
        )
        # print(self.action_space)
        # print(self.observation_space)
        # print(self.use_sde)
        # print(type(self.policy_class))

        self.policy = self.policy_class(  # type: ignore[assignment]
            self.observation_space, self.action_space, self.lr_schedule, use_sde=self.use_sde, **self.policy_kwargs,seg_state_dict=self.seg_state_dict,state_selection_pattern=self.state_selection_pattern
        )
        self.policy=self.policy.to(self.device)
        self.print_trainable_parameters(self.policy)


    def print_trainable_parameters(self,model):
        print("\n=== 优化器包含的参数列表 ===")
        total_params = 0
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"层名: {name:40s} | 形状: {str(param.shape):20s} | 参数量: {param.numel()}")
                total_params += param.numel()
        print("-" * 80)
        print(f"总可训练参数量: {total_params}")

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        assert self._last_obs is not None, "No previous observation was provided"
        # Switch to eval mode (this affects batch norm / dropout)
        self.policy.set_training_mode(False)

        n_steps = 0
        rollout_buffer.reset()

        "在采样开始钱"
        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            "如果到了权重刷新间隔就重置一下噪声"
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                self.policy.reset_noise(env.num_envs)

            with th.no_grad():
                '采样'
                obs_tensor = obs_as_tensor(self._last_obs,self.device)
                if self.state_selection_pattern=="DAFS":
                    actions,values,log_probs = self.policy.forward_D_AFS(obs_tensor)
                elif self.state_selection_pattern == "DAFS_AC" or self.state_selection_pattern=="DAFS_AC_full_state":
                    actions,values,log_probs = self.policy.forward_D_AFS_AC(obs_tensor)
                elif self.state_selection_pattern == "SAN_local":
                    actions,values,log_probs = self.policy.forward_SAN_local(obs_tensor)
                elif self.state_selection_pattern == "SAN_global":
                    actions,values,log_probs = self.policy.forward_SAN_global(obs_tensor)
                elif self.state_selection_pattern == "MADA" or self.state_selection_pattern=="MADAA":
                    actions,values,log_probs = self.policy.forward_MADA(obs_tensor)
                else:
                    actions,values,log_probs = self.policy(obs_tensor)

            actions = actions.cpu().numpy()
            clipped_actions = actions
            '防止动作越界'
            if isinstance(self.action_space, spaces.Box):
                clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            "step(s)->next(s),r,done,infos"
            new_obs, rewards, dones, infos  = env.step(clipped_actions)
            self.num_timesteps += env.num_envs

            "更新全局计数器"
            callback.update_locals(locals())
            "提前终止函数"
            if callback.on_step() is False:
                return False

            self._update_info_buffer(infos)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)

            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]  # type: ignore[arg-type]
                    rewards[idx] += self.gamma * terminal_value

            rollout_buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs
            )
            self._last_obs = new_obs  # type: ignore[assignment]
            self._last_episode_starts = dones

        with th.no_grad():
            '再计算一次values值，作为优势函数估计的终点'
            values=self.policy.predict_values(obs_as_tensor(new_obs,self.device))
        '计算优势函数'
        rollout_buffer.compute_returns_and_advantage(last_values=values,dones=dones)

        callback.on_rollout_end()

        return True


    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        state_dicts = ["policy", "policy.optimizer"]

        return state_dicts, []

    def train(self)->None:
        "根据算法不同实现方式也不同"
        raise NotImplementedError

    def learn(
        self: SelfOnPolicyAlgorithm,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "OnPolicyAlgorithm",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    )->SelfOnPolicyAlgorithm:

        iteration = 0

        total_timesteps, callback = self._setup_learn(
            total_timesteps,
            callback,
            reset_num_timesteps,
            tb_log_name,
            progress_bar,
        )

        callback.on_training_start(locals(),globals())

        assert self.env is not None

        while self.num_timesteps < total_timesteps:
            "收集step数据"
            continue_training = self.collect_rollouts(self.env,callback,self.rollout_buffer,n_rollout_steps=self.n_steps)

            if continue_training is False:
                break;

            iteration+=1
            "更新学习率"
            self._update_current_progress_remaining(self.num_timesteps,total_timesteps)

            if log_interval is not None and iteration % log_interval == 0:
                assert self.ep_info_buffer is not None
                time_elapsed = max((time.time_ns() - self.start_time) / 1e9, sys.float_info.epsilon)
                fps = int((self.num_timesteps - self._num_timesteps_at_start) / time_elapsed)
                self.logger.record("time/iterations", iteration, exclude="tensorboard")
                if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
                    # 计算最近 100 个回合的平均奖励 (ep_rew_mean)
                    self.logger.record("rollout/ep_rew_mean", safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]))
                    # 计算最近 100 个回合的平均长度 (ep_len_mean)
                    self.logger.record("rollout/ep_len_mean", safe_mean([ep_info["l"] for ep_info in self.ep_info_buffer]))
                self.logger.record("time/fps", fps)
                self.logger.record("time/time_elapsed", int(time_elapsed), exclude="tensorboard")
                self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
                self.logger.dump(step=self.num_timesteps)
            "训练参数"
            self.train()

        callback.on_training_end()
        return self


    def learn_with_DAFS(
        self: SelfOnPolicyAlgorithm,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "OnPolicyAlgorithm",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    )->SelfOnPolicyAlgorithm:

        iteration = 0

        total_timesteps, callback = self._setup_learn(
            total_timesteps,
            callback,
            reset_num_timesteps,
            tb_log_name,
            progress_bar,
        )

        callback.on_training_start(locals(),globals())
        assert self.env is not None

        while self.num_timesteps < total_timesteps:
            "收集step数据"
            continue_training = self.collect_rollouts(self.env,callback,self.rollout_buffer,n_rollout_steps=self.n_steps)

            if continue_training is False:
                break;

            iteration+=1
            "更新学习率"
            self._update_current_progress_remaining(self.num_timesteps,total_timesteps)

            if log_interval is not None and iteration % log_interval == 0:
                assert self.ep_info_buffer is not None
                time_elapsed = max((time.time_ns() - self.start_time) / 1e9, sys.float_info.epsilon)
                fps = int((self.num_timesteps - self._num_timesteps_at_start) / time_elapsed)
                self.logger.record("time/iterations", iteration, exclude="tensorboard")
                if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
                    # 计算最近 100 个回合的平均奖励 (ep_rew_mean)
                    self.logger.record("rollout/ep_rew_mean", safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]))
                    # 计算最近 100 个回合的平均长度 (ep_len_mean)
                    self.logger.record("rollout/ep_len_mean", safe_mean([ep_info["l"] for ep_info in self.ep_info_buffer]))
                self.logger.record("time/fps", fps)
                self.logger.record("time/time_elapsed", int(time_elapsed), exclude="tensorboard")
                self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
                self.logger.dump(step=self.num_timesteps)
            "训练参数"
            self.train()

        callback.on_training_end()
        return self
