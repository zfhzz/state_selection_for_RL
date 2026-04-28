from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type, TypeVar, Union

from SBRL.common.off_policy_algorithm import OffPolicyAlgorithm
import numpy as np
import torch as th
from gymnasium import spaces

from SBRL.common.buffer import ReplayBuffer
from SBRL.common.policies import BasePolicy,ContinuousCritic
from SBRL.TD3.policies import Actor,CnnPolicy,MlpPolicy,MultiInputPolicy,TD3Policy
from stable_baselines3.common.type_aliases import GymEnv,MaybeCallback,Schedule
from stable_baselines3.common.noise import ActionNoise
from stable_baselines3.common.utils import get_parameters_by_name,polyak_update
from torch.nn import functional as F
import os
import csv
SelfTD3 = TypeVar("SelfTD3", bound="TD3")

class TD3(OffPolicyAlgorithm):
    policy_aliases: ClassVar[Dict[str, Type[BasePolicy]]] = {
        "MlpPolicy": MlpPolicy,
        "CnnPolicy": CnnPolicy,
        "MultiInputPolicy": MultiInputPolicy,
    }
    policy: TD3Policy
    actor: Actor
    actor_target: Actor
    critic: ContinuousCritic
    critic_target: ContinuousCritic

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
        policy_delay: int = 2,
        target_policy_noise: float = 0.2,
        target_noise_clip: float = 0.5,
        stats_window_size: int = 100,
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
        state_selection_num: int = None,
    ):
        super().__init__(
            policy,
            env,
            learning_rate,
            buffer_size,
            learning_starts,
            batch_size,
            tau,
            gamma,
            train_freq,
            gradient_steps,
            action_noise=action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            sde_support=False,
            optimize_memory_usage=optimize_memory_usage,
            supported_action_spaces=(spaces.Box,),
            support_multi_env=True,
            seg_state_dict=seg_state_dict,
            state_selection_pattern=state_selection_pattern,
            feature_weights_actor=feature_weights_actor,
            feature_weights_critic=feature_weights_critic,
            state_selection_num=state_selection_num,
        )
        self.policy_delay = policy_delay
        self.target_noise_clip = target_noise_clip
        self.target_policy_noise = target_policy_noise

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super()._setup_model()
        self._create_aliases()
        self.actor_batch_norm_stats = get_parameters_by_name(self.actor, ["running_"])
        self.critic_batch_norm_stats = get_parameters_by_name(self.critic, ["running_"])
        self.actor_batch_norm_stats_target = get_parameters_by_name(self.actor_target, ["running_"])
        self.critic_batch_norm_stats_target = get_parameters_by_name(self.critic_target, ["running_"])


    def _create_aliases(self)->None:
        self.actor=self.policy.actor
        self.actor_target = self.policy.actor_target
        self.critic=self.policy.critic
        self.critic_target=self.policy.critic_target

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.actor.optimizer, self.critic.optimizer])

        actor_losses, critic_losses = [], []
        group_weights_critic_history = []
        group_weights_actor_history = []

        # --- 统一化处理：获取静态权重 Tensor ---
        device = self.device
        fixed_w_actor = self.policy.actor_fixed_weights
        fixed_w_critic = self.policy.critic_fixed_weights

        if self.state_selection_pattern == "fixed_feature":
            if hasattr(self.policy, "actor_fixed_weights"):
                fixed_w_actor = self.policy.actor_fixed_weights
            if hasattr(self.policy, "critic_fixed_weights"):
                fixed_w_critic = self.policy.critic_fixed_weights


        alpha = 0.0
        if self.state_selection_pattern == "E2E":
            T_total = 100000  # 对应论文中的 T
            warmup = 100000
            alpha = min(0.99, max(0.0, (self._n_updates - warmup) / T_total))

        for _ in range(gradient_steps):
            self._n_updates += 1
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            # ==========================================
            # A. 计算 Target Q 值 (在虚拟世界中评估)
            # ==========================================
            with th.no_grad():
                # 1. Target Actor 决定下一动作 (DAFS_AC 使用自己的滤镜)
                if self.state_selection_pattern == "DAFS_AC":
                    next_features_a = self.actor_target.extract_features(replay_data.next_observations, self.actor_target.features_extractor)
                    next_weights_a, _ = self.policy.StateSelectionMoudleActor(next_features_a)
                    next_s_prime_actor = next_weights_a * next_features_a
                    next_actions = self.actor_target(replay_data.next_observations, features=next_s_prime_actor)
                elif self.state_selection_pattern == "E2E_AC":
                    next_features_a = self.actor.extract_features(replay_data.next_observations,self.actor.features_extractor)
                    next_weights_a = self.policy.get_expanded_gamma(self.policy.StateSelectionMoudleActor)
                    next_s_prime_actor = next_weights_a * next_features_a
                    next_actions = self.actor_target(replay_data.next_observations, features=next_s_prime_actor)
                elif self.state_selection_pattern == "fixed_feature":
                    next_features_a = self.actor_target.extract_features(replay_data.next_observations,
                                                                         self.actor_target.features_extractor)
                    next_actions = self.actor_target(replay_data.next_observations,
                                                     features=fixed_w_actor * next_features_a)
                else:
                    next_actions = self.actor_target(replay_data.next_observations)

                # 给动作加平滑噪声 (TD3 独有)
                noise = replay_data.actions.clone().data.normal_(0, self.target_policy_noise)
                noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)
                next_actions = (next_actions + noise).clamp(-1, 1)

                # 2. Target Critic 在自己的虚拟世界评估双 Q 值
                if self.state_selection_pattern in ["DAFS", "DAFS_AC"]:
                    next_features_c = self.critic_target.extract_features(replay_data.next_observations, self.critic_target.features_extractor)
                    next_weights_c, _ = self.policy.StateSelectionMoudleCritic(next_features_c)
                    next_s_prime_critic = next_weights_c * next_features_c
                    next_q_values = th.cat(self.critic_target.get_q_values(next_s_prime_critic, next_actions), dim=1)
                elif self.state_selection_pattern == "fixed_feature":
                    next_features_c = self.critic_target.extract_features(replay_data.next_observations,self.critic_target.features_extractor)
                    next_q_values = th.cat(self.critic_target.get_q_values(fixed_w_critic * next_features_c, next_actions), dim=1)
                elif self.state_selection_pattern == "E2E" or self.state_selection_pattern == "E2E_AC":
                    next_features_c = self.critic_target.extract_features(replay_data.next_observations,
                                                                          self.critic_target.features_extractor)
                    next_weights_c = self.policy.get_expanded_gamma(self.policy.StateSelectionMoudleCritic)
                    next_s_prime_critic = next_weights_c * next_features_c
                    # 直接调用 get_q_values 避开二次提取
                    next_q_values = th.cat(self.critic_target.get_q_values(next_s_prime_critic, next_actions), dim=1)
                else:
                    next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)

                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            # ==========================================
            # B. 更新 Critic & Critic 的 DAFS 模块
            # ==========================================
            self.critic.optimizer.zero_grad()
            s_prime_critic = None

            if self.state_selection_pattern in ["DAFS", "DAFS_AC"]:
                current_q_values, _, group_weights_critic, s_prime_critic = self.policy.critic_with_state_selection(
                    replay_data.observations, replay_data.actions
                )
                group_weights_critic_history.append(group_weights_critic.mean(dim=0).detach().cpu().numpy())
            elif self.state_selection_pattern in ["E2E", "E2E_AC"]:
                current_q_values, _, group_weights_critic, s_prime_critic = self.policy.critic_with_state_selection(
                    replay_data.observations, replay_data.actions
                )
                group_weights_critic_history.append(group_weights_critic.detach().cpu().numpy())
                "E2E当中的正则化损失"
                l1_2_loss = th.sum(group_weights_critic) - th.sum(group_weights_critic ** 2)
                l_m_loss = th.abs(self.state_selection_num - th.sum(group_weights_critic))
                reg_loss_critic = l1_2_loss + l_m_loss
            elif self.state_selection_pattern == "fixed_feature":
                features_c = self.critic.extract_features(replay_data.next_observations, self.critic.features_extractor)
                s_prime_fixed = fixed_w_critic * features_c
                current_q_values = self.critic.get_q_values(s_prime_fixed, replay_data.actions)
                s_prime_critic_detached = s_prime_fixed
            else:
                current_q_values = self.critic(replay_data.observations, replay_data.actions)

            critic_loss = sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            if self.state_selection_pattern in ["E2E","E2E_AC"]:
                total_critic_loss = (1-alpha) * critic_loss +  alpha * reg_loss_critic
            else:
                total_critic_loss = critic_loss
            total_critic_loss.backward()
            if self.state_selection_pattern in ["E2E","E2E_AC"]:
                with th.no_grad():
                    # 乘以 sign 函数锁定更新方向，权重一旦归零则难以反弹
                    self.policy.StateSelectionMoudleCritic.grad.mul_(
                        th.sign(self.policy.StateSelectionMoudleCritic + 1e-6))
            self.critic.optimizer.step()
            if self.state_selection_pattern in ["E2E","E2E_AC"]:
                with th.no_grad():
                    self.policy.StateSelectionMoudleCritic.clamp_(0, 1)
            critic_losses.append(critic_loss.item())

            # ==========================================
            # C. 更新 Actor & Actor 的 DAFS 模块 (延迟更新)
            # ==========================================
            if self._n_updates % self.policy_delay == 0:
                self.actor.optimizer.zero_grad()

                # 1. Actor 生成新动作 (DAFS_AC 使用带有梯度的 Actor 滤镜)
                if self.state_selection_pattern == "DAFS_AC":
                    features_a = self.actor.extract_features(replay_data.observations, self.actor.features_extractor)
                    weights_a, group_weights_actor = self.policy.StateSelectionMoudleActor(features_a)
                    s_prime_actor = weights_a * features_a
                    actions_pi = self.actor(replay_data.observations, features=s_prime_actor)
                    group_weights_actor_history.append(group_weights_actor.mean(dim=0).detach().cpu().numpy())
                elif self.state_selection_pattern == "E2E_AC":
                    features_a = self.actor.extract_features(replay_data.observations, self.actor.features_extractor)
                    group_weights_actor = self.policy.StateSelectionMoudleActor
                    weights_a = self.policy.get_expanded_gamma(group_weights_actor)
                    s_prime_actor = weights_a * features_a
                    actions_pi = self.actor(replay_data.observations, features=s_prime_actor)
                    group_weights_actor_history.append(group_weights_actor.detach().cpu().numpy())
                    # 【新增】：计算 Actor E2E 的正则化损失
                    l1_2_loss_actor = th.sum(group_weights_actor) - th.sum(group_weights_actor ** 2)
                    l_m_loss_actor = th.abs(self.state_selection_num - th.sum(group_weights_actor))
                    reg_loss_actor = l1_2_loss_actor + l_m_loss_actor
                elif self.state_selection_pattern == "fixed_feature":
                    features_a = self.actor.extract_features(replay_data.observations, self.actor.features_extractor)
                    actions_pi = self.actor(replay_data.observations, features=features_a)
                else:
                    actions_pi = self.actor(replay_data.observations)

                # 2. Critic 对 Actor 打分 (严格隔离梯度！)
                if s_prime_critic is not None:
                    s_prime_critic_detached = s_prime_critic.detach()
                    # 【修复点 2】：同样使用 .get_q_values 来跳过特征提取阶段
                    q1_pi = self.critic.get_q_values(s_prime_critic_detached, actions_pi)[0]
                else:
                    q1_pi = self.critic.q1_forward(replay_data.observations, actions_pi)

                # 3. TD3 的 Actor 损失是最大化 Q 值，即最小化 -Q
                actor_loss = -q1_pi.mean()
                if self.state_selection_pattern == "E2E_AC":
                    # 将原始 loss 与正则化 loss 按 alpha 进行混合
                    total_actor_loss = (1 - alpha) * actor_loss + alpha * reg_loss_actor
                else:
                    total_actor_loss = actor_loss
                actor_losses.append(actor_loss.item())
                total_actor_loss.backward()
                if self.state_selection_pattern == "E2E_AC":
                    with th.no_grad():
                        # 确保有梯度产生后再进行 mul_ 操作
                        if self.policy.StateSelectionMoudleActor.grad is not None:
                            self.policy.StateSelectionMoudleActor.grad.mul_(
                                th.sign(self.policy.StateSelectionMoudleActor + 1e-6)
                            )
                self.actor.optimizer.step()
                # 【新增】：E2E_AC 专属的权重截断，保证特征权重始终在 [0, 1] 范围内
                if self.state_selection_pattern == "E2E_AC":
                    with th.no_grad():
                        self.policy.StateSelectionMoudleActor.clamp_(0, 1)
                actor_losses.append(actor_loss.item())
                # Target 网络同步更新
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)
                polyak_update(self.critic_batch_norm_stats, self.critic_batch_norm_stats_target, 1.0)
                polyak_update(self.actor_batch_norm_stats, self.actor_batch_norm_stats_target, 1.0)

        # ====== CSV 记录部分 ======
        weight_critic_path = os.path.join(self.save_path, "critic.csv")
        if len(group_weights_critic_history) > 0:
            mean_weights_c = np.mean(group_weights_critic_history, axis=0)
            file_exists = os.path.exists(weight_critic_path)
            with open(weight_critic_path, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not file_exists:
                    header = list(self.seg_state_dict.keys()) if self.seg_state_dict else [f"group_{i}" for i in
                                                                                           range(len(mean_weights_c))]
                    writer.writerow(header)
                writer.writerow(mean_weights_c.tolist())

        weight_actor_path = os.path.join(self.save_path, "actor.csv")
        if len(group_weights_actor_history) > 0:
            mean_weights_a = np.mean(group_weights_actor_history, axis=0)
            file_exists = os.path.exists(weight_actor_path)
            with open(weight_actor_path, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not file_exists:
                    header = list(self.seg_state_dict.keys()) if self.seg_state_dict else [f"group_{i}" for i in
                                                                                           range(len(mean_weights_a))]
                    writer.writerow(header)
                writer.writerow(mean_weights_a.tolist())

        # 日志输出
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        if len(actor_losses) > 0:
            self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))

    def learn(
        self: SelfTD3,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 4,
        tb_log_name: str = "TD3",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
        save_path: str = None,
    ) -> SelfTD3:
        self.save_path = save_path
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ["actor", "critic", "actor_target", "critic_target"]  # noqa: RUF005

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer"]
        return state_dicts, []
