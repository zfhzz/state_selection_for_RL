import os
import csv
import warnings
from typing import Any, ClassVar, Dict, Optional, Type, TypeVar, Union

import numpy as np
import torch as th
from gymnasium import spaces
from torch.nn import functional as F

from SBRL.common.on_policy_algorithm import OnPolicyAlgorithm, SelfOnPolicyAlgorithm
from SBRL.common.policies import BasePolicy,ActorCriticPolicy,ActorCriticCnnPolicy,MultiInputActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import explained_variance, get_schedule_fn

SelfPPO = TypeVar("SelfPPO", bound="PPO")

# PPO的流程:
# 1用old_policy和环境校核n_steps次,采样并计算优势函数以及Return
# 2计算损失函数
# r=new_poclicy/old_policy
# A为优势函数,在采样完成之后计算
# Lclip=E[min(rA,clip(r,1-a,1+a)A)]
# Lvf=E[Mse[V(st)-R(st)]]
# Ls=E[entory[policy(a|st)]]
# L=Lclip+c1Lvf + c2Ls
# 3利用buffer当中的数据更新K次policy,总的参数更新次数为K*n_steps/mini_batch


class PPO(OnPolicyAlgorithm):
    policy_aliases: ClassVar[Dict[str, Type[BasePolicy]]] = {
        "MlpPolicy": ActorCriticPolicy,
        "CnnPolicy": ActorCriticCnnPolicy,
        "MultiInputPolicy": MultiInputActorCriticPolicy,
    }
    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]], #policy类型
        env: Union[GymEnv, str], #环境
        learning_rate: Union[float, Schedule] = 3e-4, #学习率(float,)
        n_steps: int = 2048, #在线采样的buffer_size
        batch_size: int = 64,#一个mini_batch的size
        n_epochs: int = 10,#训练次数
        gamma: float = 0.99,#则扣因子
        gae_lambda: float = 0.95,#优势函数计算
        clip_range: Union[float, Schedule] = 0.2,#PPO最经典的clip值
        clip_range_vf: Union[None, float, Schedule] = None,#对Critic冶金学了clip
        normalize_advantage: bool = True,#是否对奖励进行标准化
        ent_coef: float = 0.0,#熵系数，对应PPO原文当中的C2系数
        vf_coef: float = 0.5,#VF系数，对应PPO原文当中的C1系数
        max_grad_norm: float = 0.5,#梯度限速器
        use_sde: bool = False,#相较于传统的在动作熵加噪声，这里的sde方法在网络上加噪声
        sde_sample_freq: int = -1,#重置噪声的频率
        target_kl: Optional[float] = None,#KL散度阈值，如果新旧策略的KL散度差距大于1.5 target_kl,则提前终止训练
        stats_window_size: int = 100,#保留的信息窗口大小
        tensorboard_log: Optional[str] = None,#数据保存位置
        policy_kwargs: Optional[Dict[str, Any]] = None,#网络参数,其中包括网络的层数、维度以及对应的激活函数
        verbose: int = 0,#日志信息的详细程度
        seed: Optional[int] = None,#初始化种子
        device: Union[th.device, str] = "auto",#设备
        _init_setup_model: bool = True,#是否初始化模型
        seg_state_dict=None,#状态分割dict,例如[20,30,40]这种
        state_selection_pattern: str = None #是否启动D_AFS算法
    ):
        super().__init__(
            policy,
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            seed=seed,
            _init_setup_model=False,
            seg_state_dict=seg_state_dict,
            state_selection_pattern=state_selection_pattern,
            supported_action_spaces=(
                spaces.Box,
                spaces.Discrete,
                spaces.MultiDiscrete,
                spaces.MultiBinary,
            ),
        )
        if normalize_advantage:
            assert (
                batch_size > 1
            ),"`batch_size` 必须大于1."
        if self.env is not None:
            buffer_size = self.env.num_envs * self.n_steps
            assert buffer_size > 1 or (
                not normalize_advantage
            ), f"`n_steps * n_envs` 必须大于1. 当前 n_steps={self.n_steps} and n_envs={self.env.num_envs}"
            '能按照mnim_batch的大小正常采样多少轮'
            untruncated_batches = buffer_size // batch_size
            if buffer_size % batch_size > 0:
                warnings.warn(
                    f"当前的batch_size为{batch_size},"
                    f"但由于 `RolloutBuffer` 的大小 `n_steps * n_envs = {buffer_size}`,"
                    f"再经过 {untruncated_batches} 个 mini-batches,"
                    f"会有一个mnin_batch大小为{buffer_size % batch_size}\n"
                )
            self.stop_point=0
            self.batch_size = batch_size
            self.n_epochs = n_epochs
            self.clip_range = clip_range
            self.clip_range_vf = clip_range_vf
            self.normalize_advantage = normalize_advantage
            self.target_kl = target_kl

        if _init_setup_model:
            print("PPO初始化模型")
            self._setup_model()

    def _setup_model(self) -> None:
        '设置模型、replayerbuffer以及学习率'
        super()._setup_model()
        self.clip_range = get_schedule_fn(self.clip_range)
        if self.clip_range_vf is not None:
            if isinstance(self.clip_range_vf, (float, int)):
                assert self.clip_range_vf > 0, "`clip_range_vf` must be positive, " "pass `None` to deactivate vf clipping"

            self.clip_range_vf = get_schedule_fn(self.clip_range_vf)

    def train(self) ->None:
        self.policy.set_training_mode(True)
        "更新优化器的学习率"
        self._update_learning_rate(self.policy.optimizer)
        "更新clip"
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []


        continue_training = True
        weight_means_critic=[]
        weight_means_actor=[]
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions=rollout_data.actions.long().flatten()

                if self.use_sde:
                    self.policy.reset_noise(self.batch_size)
                "用当前最新的策略得到对应的V(st)，loga和熵"
                values, log_prob, entropy, group_weights_critic,group_weights_actor = self.policy.evaluate_actions(rollout_data.observations, actions)
                if group_weights_critic is not None:
                    # 如果是 [Batch, Groups]，说明是 Local，需要在 Batch 维度(dim=0)取平均
                    if group_weights_critic.dim() > 1:
                        weight_mean = group_weights_critic.mean(dim=0).detach()
                    # 如果是 [Groups]，说明是 Global，不需要取平均，直接拿来用
                    else:
                        weight_mean = group_weights_critic.detach()
                    weight_means_critic.append(weight_mean)

                weight_means_steer=[]
                weight_means_throttle=[]
                if group_weights_actor is not None:
                    if self.state_selection_pattern == "MADA" or self.state_selection_pattern=="MADAA":
                        if isinstance(group_weights_actor, list):
                            group_weights_actor_tensor = th.stack(group_weights_actor)
                            weight_mean_pi = group_weights_actor_tensor.mean(dim=1).detach()
                        else:
                            weight_mean_pi = group_weights_actor.mean(dim=0).detach()
                        weight_means_steer.append(weight_mean_pi[0])  # 转向头权重
                        weight_means_throttle.append(weight_mean_pi[1])  # 油门头权重
                    else:
                        # 普通模式保持原样
                        weight_mean_pi = group_weights_actor.mean(dim=0).detach()
                        weight_means_actor.append(weight_mean_pi)

                values = values.flatten()
                advantages = rollout_data.advantages

                "优势函数标准化"
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                "利用采样池子当中的策略熵进行更新"
                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                "Lclip"
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                "如果启动clip_vf"
                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )

                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())
                "ppo原文当中的总损失函数"
                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                with th.no_grad():
                    "新旧策略的KL散度对比"
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                '当KL散度的值大于1.5的时候'
                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()

                th.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates+=1
            if not continue_training:
                break
        if self.state_selection_pattern=="DAFS" or self.state_selection_pattern=="SAN_local" or self.state_selection_pattern=="SAN_global":
            if len(weight_means_critic) > 0:
                stacked_weights = th.stack(weight_means_critic)
                global_mean_weights = th.mean(stacked_weights, dim=0)
                weight_data = global_mean_weights.detach().cpu().numpy().tolist()
                file_path = os.path.join(self.save_path, "weight.csv")
                file_exists = os.path.isfile(file_path)
                with open(file_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        if self.policy.seg_state_dict is not None:
                            headers = list(self.policy.seg_state_dict.keys())
                            writer.writerow(headers)
                        else:
                            print("警告: seg_state_dict 为空，无法写入表头")
                    writer.writerow(weight_data)

        if self.state_selection_pattern=="DAFS_AC" or self.state_selection_pattern=="DAFS_AC_full_state":
            if len(weight_means_critic) > 0:
                stacked_weights = th.stack(weight_means_critic)
                global_mean_weights = th.mean(stacked_weights, dim=0)
                weight_data = global_mean_weights.detach().cpu().numpy().tolist()
                file_path = os.path.join(self.save_path, "weight_critic.csv")
                file_exists = os.path.isfile(file_path)
                with open(file_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        if self.policy.seg_state_dict is not None:
                            # --- 分支处理表头 ---
                            if self.state_selection_pattern == "DAFS_AC_full_state":
                                # 全状态模式：展开所有维度
                                headers = []
                                for group_name, dim_size in self.policy.seg_state_dict.items():
                                    if dim_size == 1:
                                        headers.append(group_name)
                                    else:
                                        for i in range(dim_size):
                                            headers.append(f"{group_name}_{i}")
                            else:
                                headers = list(self.policy.seg_state_dict.keys())
                            writer.writerow(headers)
                        else:
                            print("警告: seg_state_dict 为空，无法写入表头")
                    writer.writerow(weight_data)

            if len(weight_means_actor) > 0:
                stacked_weights = th.stack(weight_means_actor)
                global_mean_weights = th.mean(stacked_weights, dim=0)
                weight_data = global_mean_weights.detach().cpu().numpy().tolist()
                file_path = os.path.join(self.save_path, "weight_actor.csv")
                file_exists = os.path.isfile(file_path)
                with open(file_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        if self.policy.seg_state_dict is not None:
                            # --- 分支处理表头 ---
                            if self.state_selection_pattern == "DAFS_AC_full_state":
                                # 全状态模式：展开所有维度
                                headers = []
                                for group_name, dim_size in self.policy.seg_state_dict.items():
                                    if dim_size == 1:
                                        headers.append(group_name)
                                    else:
                                        for i in range(dim_size):
                                            headers.append(f"{group_name}_{i}")
                            else:
                                headers = list(self.policy.seg_state_dict.keys())
                            writer.writerow(headers)
                        else:
                            print("警告: seg_state_dict 为空，无法写入表头")
                    writer.writerow(weight_data)

        if self.state_selection_pattern=="MADA" or self.state_selection_pattern=="MADAA":
            if len(weight_means_critic) > 0:
                stacked_weights = th.stack(weight_means_critic)
                global_mean_weights = th.mean(stacked_weights, dim=0)
                weight_data = global_mean_weights.detach().cpu().numpy().tolist()
                file_path = os.path.join(self.save_path, "weight.csv")
                file_exists = os.path.isfile(file_path)
                with open(file_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        if self.policy.seg_state_dict is not None:
                            headers = list(self.policy.seg_state_dict.keys())
                            writer.writerow(headers)
                        else:
                            print("警告: seg_state_dict 为空，无法写入表头")
                    writer.writerow(weight_data)

            action_info = [
                {"name": "steer", "data": weight_means_steer},
                {"name": "throttle", "data": weight_means_throttle}
            ]
            for info in action_info:
                action_name = info["name"]
                data_list = info["data"]
                if len(data_list) > 0:
                    stacked = th.stack(data_list)
                    global_mean = th.mean(stacked, dim=0)
                    weight_data = global_mean.detach().cpu().numpy().tolist()
                    file_path = os.path.join(self.save_path, f"weight_actor_{action_name}.csv")
                    file_exists = os.path.isfile(file_path)
                    with open(file_path, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        if not file_exists:
                            if self.state_selection_pattern == "MADAA":
                                headers = []
                                for group_name, dim_size in self.policy.seg_state_dict.items():
                                    if dim_size == 1:
                                        headers.append(group_name)
                                    else:
                                        for i in range(dim_size):
                                            headers.append(f"{group_name}_{i}")
                            else:
                                headers = list(self.policy.seg_state_dict.keys())
                            writer.writerow(headers)

                        # 写入该动作头的权重数据
                        writer.writerow(weight_data)

        self.stop_point=self.stop_point+1
        explained_var = explained_variance(self.rollout_buffer.values.flatten(),self.rollout_buffer.returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)



    def learn(
        self: SelfPPO,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "PPO",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
        save_path:str=None,
    ) -> SelfPPO:
        self.save_path=save_path
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar
        )

