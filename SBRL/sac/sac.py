import os.path
from traceback import print_tb
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type, TypeVar, Union
import csv
import numpy as np
import torch as th
from gymnasium import spaces
from torch.nn import functional as F

from SBRL.common.buffer import ReplayBuffer
from SBRL.common.off_policy_algorithm import OffPolicyAlgorithm
from SBRL.common.policies import BasePolicy,ContinuousCritic
from SBRL.sac.policies import Actor,CnnPolicy,MlpPolicy,MultiInputPolicy,SACPolicy
from stable_baselines3.common.noise import ActionNoise
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import get_parameters_by_name, polyak_update


SelfSAC = TypeVar("SelfSAC", bound="SAC")

# 算法整体流程:
# 1、初始化A,Q,Target_Q,回放池D以及目标熵H(-dim(A))
# 2、慢启动:在初始的几个learning_statrs的时候不会发生梯度更新
# 3、采样:利用当前的A与环境交互采样得到(s,a,r,s’,done)存入D当中
# 4、网络更新
# (1)熵系数阿尔法的损失函数L(α) = -(1/|B|)sum(log(α)(logA(a|s)+H))
# (2)C的更新
# y=r+γ(1-done)(V(s))
# V(s`)=min(TargetQ1(s',a'),TargetQ2(s',a'))-αlog(A(a'|s'))
# LQ=(1/|B|)sum(0.5*MSE(Q1(s,a)-y)+0.5*MSE(Q2(s,a)-y))
# (3)A的更新
# L(A)=(1/|B|)sum(αlog(A(a|s))-min(Q1,Q2))
# (4)没经过一定的步数,软更新target网络
class SAC(OffPolicyAlgorithm):
    policy_aliases: ClassVar[Dict[str, Type[BasePolicy]]] = {
        "MlpPolicy": MlpPolicy,
        "CnnPolicy": CnnPolicy,
        "MultiInputPolicy": MultiInputPolicy,
    }
    policy: SACPolicy
    actor: Actor
    critic: ContinuousCritic
    critic_target: ContinuousCritic
    def __init__(
        self,
        policy: Union[str, Type[SACPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 3e-4,
        buffer_size: int = 1_000_000,  # 1e6
        learning_starts: int = 100,#开始学习的步数
        batch_size: int = 256,
        tau: float = 0.005, #软更新系数
        gamma: float = 0.99,
        train_freq: Union[int, Tuple[int, str]] = 1,#多久训练一次
        gradient_steps: int = 1,#每次更新次数
        action_noise: Optional[ActionNoise] = None,
        replay_buffer_class: Optional[Type[ReplayBuffer]] = None,
        replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
        optimize_memory_usage: bool = False,
        ent_coef: Union[str, float] = "auto",
        target_update_interval: int = 1,#目标网络更新周期
        target_entropy: Union[str, float] = "auto",
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        use_sde_at_warmup: bool = False,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        seg_state_dict: Dict[str, int] = None,
        state_selection_pattern:str=None,
        feature_weights_actor: List[float]=None,
        feature_weights_critic: List[float]=None,
        state_selection_num:int=None,
    ):
        if policy_kwargs is not None:
            policy_kwargs.update({
                "seg_state_dict": seg_state_dict,
                "state_selection_pattern": state_selection_pattern
            })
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
            action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            use_sde_at_warmup=use_sde_at_warmup,
            optimize_memory_usage=optimize_memory_usage,
            supported_action_spaces=(spaces.Box,),
            support_multi_env=True,
            seg_state_dict=seg_state_dict,
            state_selection_pattern=state_selection_pattern,
            feature_weights_actor=feature_weights_actor,
            feature_weights_critic=feature_weights_critic,
            state_selection_num=state_selection_num,
        )
        self.target_entropy = target_entropy
        self.log_ent_coef = None
        self.ent_coef = ent_coef
        self.target_update_interval = target_update_interval
        self.ent_coef_optimizer: Optional[th.optim.Adam] = None
        if _init_setup_model:
            self._setup_model()
        self.seg_state_dict = seg_state_dict
        self.state_selection_pattern = state_selection_pattern
        self.state_selection_num = state_selection_num


    def _setup_model(self) -> None:
        super()._setup_model()
        self.actor = self.policy.actor
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target
        # print(self.actor.__class__)
        # print(self.critic.__class__)
        # print(self.critic_target.__class__)
        # assert  False
        '获取critic网络和Target_critic网络参数的均值和方差，方便后续拷贝网络的更新'
        self.batch_norm_stats = get_parameters_by_name(self.critic, ["running_"])
        self.batch_norm_stats_target = get_parameters_by_name(self.critic_target, ["running_"])
        'target_H=dim(A)'
        if self.target_entropy == "auto":
            self.target_entropy = float(-np.prod(self.env.action_space.shape).astype(np.float32))  # type: ignore
        else:
            self.target_entropy = float(self.target_entropy)

        if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
            init_value = 1.0
            if "_" in self.ent_coef:
                init_value = float(self.ent_coef.split("_")[1])
                assert init_value > 0.0, "The initial value of ent_coef must be greater than 0"
            self.log_ent_coef = th.log(th.ones(1, device=self.device) * init_value).requires_grad_(True)
            self.ent_coef_optimizer = th.optim.Adam([self.log_ent_coef], lr=self.lr_schedule(1))
        else:
            self.ent_coef_tensor = th.tensor(float(self.ent_coef), device=self.device)

    def train(self, gradient_steps: int, batch_size: int) -> None:
        group_weights_critic_history = []
        group_weights_actor_history = []
        self.policy.set_training_mode(True)

        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []
        fixed_w_actor = None
        fixed_w_critic = None
        if self.state_selection_pattern == "fixed_feature":
            # 将传入的 List[float] 广播为全量特征维度向量
            if self.policy.feature_weights_actor is not None:
                w_a = th.tensor(self.policy.feature_weights_actor, device=self.device)
                fixed_w_actor = th.cat(
                    [w_a[i].repeat(dim) for i, (name, dim) in enumerate(self.seg_state_dict.items())]).view(1, -1)

            if self.policy.feature_weights_critic is not None:
                w_c = th.tensor(self.policy.feature_weights_critic, device=self.device)
                fixed_w_critic = th.cat(
                    [w_c[i].repeat(dim) for i, (name, dim) in enumerate(self.seg_state_dict.items())]).view(1, -1)

            # 计算 alpha：从 warmup 开始线性增长到 0.99 [cite: 139, 142]
        alpha = 0.0
        if self.state_selection_pattern == "E2E":
            T_total = 100000  # 对应论文中的 T
            warmup = self.learning_starts
            alpha = min(0.99, max(0.0, (self._n_updates - warmup) / T_total))
        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            if self.use_sde:
                self.actor.reset_noise()

            # ==========================================
            # A. 熵系数更新 (Actor 在【真实世界】)
            # ==========================================
            # Actor 使用最原始的 observations 探索
            if self.state_selection_pattern == "DAFS_AC":
                features_a = self.actor.extract_features(replay_data.observations,self.actor.features_extractor)
                weights_a, _ = self.policy.StateSelectionMoudleActor(features_a)
                s_prime_actor = weights_a * features_a
                actions_pi_raw, log_prob_raw = self.actor.action_log_prob(replay_data.observations,features=s_prime_actor)
            elif self.state_selection_pattern == "E2E_AC":
                features_a = self.actor.extract_features(replay_data.observations,self.actor.features_extractor)
                weights_a = self.policy.get_expanded_gamma(self.policy.StateSelectionMoudleActor)
                s_prime_actor = weights_a * features_a
                actions_pi_raw, log_prob_raw = self.actor.action_log_prob(replay_data.observations,features=s_prime_actor)
            elif self.state_selection_pattern == "fixed_feature":
                features_a = self.actor.extract_features(replay_data.observations,self.actor.features_extractor)
                s_prime_actor = fixed_w_actor * features_a
                actions_pi_raw, log_prob_raw = self.actor.action_log_prob(replay_data.observations,
                                                                          features=s_prime_actor)
            else:
                actions_pi_raw, log_prob_raw = self.actor.action_log_prob(replay_data.observations)
            log_prob_raw = log_prob_raw.reshape(-1, 1)

            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob_raw + self.target_entropy).detach()).mean()
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            # ==========================================
            # B. 计算 Target Q 值 (Critic 在【虚拟世界】)
            # ==========================================
            with th.no_grad():
                # 1. Actor 根据原始下一状态 (真实世界) 决定下一动作
                if self.state_selection_pattern=="DAFS_AC":
                    next_features_a = self.actor.extract_features(replay_data.next_observations,self.actor.features_extractor)
                    next_weights_a, _ = self.policy.StateSelectionMoudleActor(next_features_a)
                    next_s_prime_actor = next_weights_a * next_features_a
                    next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations,
                                                                             features=next_s_prime_actor)
                elif self.state_selection_pattern == "E2E_AC":
                    next_features_a = self.actor.extract_features(replay_data.next_observations,self.actor.features_extractor)
                    next_weights_a = self.policy.get_expanded_gamma(self.policy.StateSelectionMoudleActor)
                    next_s_prime_actor = next_weights_a * next_features_a
                    next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations,
                                                                             features=next_s_prime_actor)
                elif self.state_selection_pattern == "fixed_feature":
                    next_features_a = self.actor.extract_features(replay_data.next_observations,
                                                                  self.actor.features_extractor)
                    next_s_prime_actor = fixed_w_actor * next_features_a
                    next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations,
                                                                             features=next_s_prime_actor)
                else:
                    next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)

                # 2. Target Critic 必须在虚拟世界评估，因此也要经过 DAFS 筛选
                if self.state_selection_pattern in ["DAFS","DAFS_AC"]:
                    next_features_c = self.critic_target.extract_features(replay_data.next_observations,
                                                                          self.critic_target.features_extractor)
                    next_weights_c, _ = self.policy.StateSelectionMoudleCritic(next_features_c)
                    next_s_prime_critic = next_weights_c * next_features_c
                    # 直接调用 get_q_values 避开二次提取
                    next_q_values = th.cat(self.critic_target.get_q_values(next_s_prime_critic, next_actions), dim=1)
                elif self.state_selection_pattern in ["E2E","E2E_AC"]:
                    next_features_c = self.critic_target.extract_features(replay_data.next_observations,
                                                                          self.critic_target.features_extractor)
                    next_weights_c = self.policy.get_expanded_gamma(self.policy.StateSelectionMoudleCritic)
                    next_s_prime_critic = next_weights_c * next_features_c
                    # 直接调用 get_q_values 避开二次提取
                    next_q_values = th.cat(self.critic_target.get_q_values(next_s_prime_critic, next_actions), dim=1)
                elif self.state_selection_pattern == "fixed_feature":
                    next_features_c = self.critic_target.extract_features(replay_data.next_observations,
                                                                          self.critic_target.features_extractor)
                    next_s_prime_critic = fixed_w_critic * next_features_c
                    next_q_values = th.cat(self.critic_target.get_q_values(next_s_prime_critic, next_actions), dim=1)
                else:
                    next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)

                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * (
                            next_q_values - ent_coef * next_log_prob.reshape(-1, 1))

            # ==========================================
            # C. 更新 Critic & DAFS (Critic 在【虚拟世界】)
            # ==========================================
            self.critic.optimizer.zero_grad()
            s_prime = None

            if self.state_selection_pattern in ["DAFS", "DAFS_AC"]:
                # 调用我们在 policy 中修改好的函数，直接获取 s_prime
                current_q_values, _, group_weights_critic, s_prime = self.policy.critic_with_state_selection(
                    replay_data.observations, replay_data.actions
                )
                group_weights_critic_history.append(group_weights_critic.mean(dim=0).detach().cpu().numpy())
            if self.state_selection_pattern in ["E2E", "E2E_AC"]:
                current_q_values, _, group_weights_critic, s_prime = self.policy.critic_with_state_selection(
                    replay_data.observations, replay_data.actions
                )
                group_weights_critic_history.append(group_weights_critic.detach().cpu().numpy())
                "E2E当中的正则化损失"
                l1_2_loss = th.sum(group_weights_critic) - th.sum(group_weights_critic ** 2)
                l_m_loss = th.abs(self.state_selection_num - th.sum(group_weights_critic))
                reg_loss_critic = l1_2_loss + l_m_loss
            elif self.state_selection_pattern == "fixed_feature":
                features_c = self.critic.extract_features(replay_data.observations, self.critic.features_extractor)
                s_prime_critic = fixed_w_critic * features_c
                current_q_values = self.critic.get_q_values(s_prime_critic, replay_data.actions)
                s_prime_detached = s_prime_critic  # 静态权重不需要 detach，但为了逻辑统一可以保留
            else:
                current_q_values = self.critic(replay_data.observations, replay_data.actions)

            # Critic Loss 反向传播会同时更新 Critic 网络 和 DAFS 网络
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            if self.state_selection_pattern in ["E2E", "E2E_AC"]:
                # 简单直接的 Loss 加权融合
                total_critic_loss = (1 - alpha) * critic_loss + alpha * reg_loss_critic
            else:
                total_critic_loss = critic_loss
            total_critic_loss.backward()
            if self.state_selection_pattern in ["E2E", "E2E_AC"]:
                with th.no_grad():
                    # 乘以 sign 函数锁定更新方向，权重一旦归零则难以反弹
                    self.policy.StateSelectionMoudleCritic.grad.mul_(
                        th.sign(self.policy.StateSelectionMoudleCritic + 1e-6))
            self.critic.optimizer.step()
            if self.state_selection_pattern in ["E2E", "E2E_AC"]:
                with th.no_grad():
                    self.policy.StateSelectionMoudleCritic.clamp_(0, 1)
            critic_losses.append(critic_loss.item())

            # ==========================================
            # D. 更新 Actor (连接两个世界，梯度截断)
            # ==========================================
            self.actor.optimizer.zero_grad()

            # 1. Actor 在【真实世界】重新采样动作（不带入特征，就是纯粹的SAC）
            if self.state_selection_pattern == "DAFS_AC":
                features_a = self.actor.extract_features(replay_data.observations, self.actor.features_extractor)
                weights_a, group_weights_actor = self.policy.StateSelectionMoudleActor(features_a)
                s_prime_actor = weights_a * features_a
                actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations, features=s_prime_actor)
                group_weights_actor_history.append(group_weights_actor.mean(dim=0).detach().cpu().numpy())
            elif self.state_selection_pattern == "E2E_AC":
                features_a = self.actor.extract_features(replay_data.observations, self.actor.features_extractor)
                group_weights_actor = self.policy.StateSelectionMoudleActor
                weights_a = self.policy.get_expanded_gamma(group_weights_actor)
                s_prime_actor = weights_a * features_a
                actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations, features=s_prime_actor)
                group_weights_actor_history.append(group_weights_actor.detach().cpu().numpy())
                # 【新增】：计算 Actor E2E 的正则化损失
                l1_2_loss_actor = th.sum(group_weights_actor) - th.sum(group_weights_actor ** 2)
                l_m_loss_actor = th.abs(self.state_selection_num - th.sum(group_weights_actor))
                reg_loss_actor = l1_2_loss_actor + l_m_loss_actor
            elif self.state_selection_pattern == "fixed_feature":
                features_a = self.actor.extract_features(replay_data.observations, self.actor.features_extractor)
                s_prime_actor = fixed_w_actor * features_a
                actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations, features=s_prime_actor)
            else:
                actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)

            # 2. Critic 在【虚拟世界】评价 Actor 的动作
            if s_prime is not None:
                # 核心：使用 detach 切断 Actor 传向 DAFS 的梯度
                s_prime_detached = s_prime.detach()
                # 强迫 Critic 看虚拟状态来打分
                q_values_pi = th.cat(self.critic.get_q_values(s_prime_detached, actions_pi), dim=1)
            else:
                q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)

            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)

            # 3. 原始的 Actor Loss 公式
            actor_loss = (ent_coef.detach() * log_prob.reshape(-1, 1) - min_qf_pi).mean()
            if self.state_selection_pattern == "E2E_AC":
                # 将原始 loss 与正则化 loss 按 alpha 进行混合
                total_actor_loss = (1 - alpha) * actor_loss + alpha * reg_loss_actor
            else:
                total_actor_loss = actor_loss
            # 由于 s_prime 被 detach，梯度只会流向 Actor（以及 E2E_AC 模式下的 Actor特征选择模块）
                # 【新增】：E2E_AC 专属的梯度符号锁定机制，防止权重归零后反弹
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
            # ==========================================
            # E. 软更新 Target 网络
            # ==========================================
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        # ====== CSV 权重保存逻辑 (保持不变) ======
        weight_critic_path = os.path.join(self.save_path, "critic.csv")
        if len(group_weights_critic_history) > 0:
            mean_weights = np.mean(group_weights_critic_history, axis=0)
            file_exists = os.path.exists(weight_critic_path)
            with open(weight_critic_path, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not file_exists:
                    header = list(self.seg_state_dict.keys()) if self.seg_state_dict else [f"group_{i}" for i in
                                                                                           range(len(mean_weights))]
                    writer.writerow(header)
                writer.writerow(mean_weights.tolist())

        weight_actor_path = os.path.join(self.save_path, "actor.csv")
        if len(group_weights_actor_history) > 0:
            mean_weights = np.mean(group_weights_actor_history, axis=0)
            file_exists = os.path.exists(weight_actor_path)
            with open(weight_actor_path, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not file_exists:
                    header = list(self.seg_state_dict.keys()) if self.seg_state_dict else [f"group_{i}" for i in
                                                                                           range(len(mean_weights))]
                    writer.writerow(header)
                writer.writerow(mean_weights.tolist())

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))


    def learn(
        self: SelfSAC,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 4,
        tb_log_name: str = "SAC",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
        save_path: str = None,
    ) -> SelfSAC:
        self.save_path=save_path
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ["actor", "critic", "critic_target"]  # noqa: RUF005

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer"]
        if self.ent_coef_optimizer is not None:
            saved_pytorch_variables = ["log_ent_coef"]
            state_dicts.append("ent_coef_optimizer")
        else:
            saved_pytorch_variables = ["ent_coef_tensor"]
        return state_dicts, saved_pytorch_variables