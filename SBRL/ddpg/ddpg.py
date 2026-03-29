# 四个网络:Q(s,a) μ(s) Target_Q,Target_μ
# 训练流程:
# 1、利用Actor网络选择动作,并添加噪声at=μ(s)+N
# 2、执行at并得到经验回放池子D(st,rt,at,st+1)
# 3、从D中采样利用如下式子进行参数更新
# yi=ri+γTarget_Q(si+1,Target_μ(si+1))
# L_cirtic=MSE(yi,Q(si,ai))
# L_actor=exp[-Q(si,μ(si))]
# 4、定期进行梯度软更新

from typing import Any, Dict, Optional, Tuple, Type, TypeVar, Union,List

import torch as th

from SBRL.TD3.td3 import TD3
from SBRL.TD3.policies import TD3Policy
from stable_baselines3.common.noise import ActionNoise
from SBRL.common.buffer import ReplayBuffer
from stable_baselines3.common.type_aliases import GymEnv,MaybeCallback,Schedule

SelfDDPG = TypeVar("SelfDDPG", bound="DDPG")

class DDPG(TD3):
    def __init__(
        self,
        policy: Union[str, Type[TD3Policy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 1e-3,
        buffer_size: int = 1_000_000,  # 1e6
        learning_starts: int = 100,
        batch_size: int = 100,
        tau: float = 0.005,
        gamma: float = 0.99,
        train_freq: Union[int, Tuple[int, str]] = (1, "episode"),
        gradient_steps: int = -1,
        action_noise: Optional[ActionNoise] = None,
        replay_buffer_class: Optional[Type[ReplayBuffer]] = None,
        replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
        optimize_memory_usage: bool = False,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        seg_state_dict: Dict[str, int] = None,
        state_selection_pattern: str = None,
        feature_weights_actor: List[float] = None,
        feature_weights_critic: List[float] = None,
        state_selection_num: int = None
    ):
        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=tau,
            gamma=gamma,
            train_freq=train_freq,
            gradient_steps=gradient_steps,
            action_noise=action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            optimize_memory_usage=optimize_memory_usage,
            # Remove all tricks from TD3 to obtain DDPG:
            # we still need to specify target_policy_noise > 0 to avoid errors
            policy_delay=1,
            target_noise_clip=0.0,
            target_policy_noise=0.1,
            _init_setup_model=False,
            seg_state_dict=seg_state_dict,
            state_selection_pattern=state_selection_pattern,
            feature_weights_actor=feature_weights_actor,
            feature_weights_critic=feature_weights_critic,
            state_selection_num=state_selection_num,
        )

        # Use only one critic
        if "n_critics" not in self.policy_kwargs:
            self.policy_kwargs["n_critics"] = 1

        if _init_setup_model:
            self._setup_model()

    def learn(
        self: SelfDDPG,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 4,
        tb_log_name: str = "DDPG",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
        save_path: str = None,
    ) -> SelfDDPG:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
            save_path=save_path
        )
