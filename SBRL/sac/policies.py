from typing import Any, Dict, List, Optional, Tuple, Type, Union, final

import numpy as np
import torch as th
from gymnasium import spaces
from pyexpat import features

from tensorflow.python.framework.test_ops import sleep_identity_op
from torch import nn

from SBRL.common.AttentionNet import DAFS_AttentionEvaluationModule
from SBRL.common.policies import BasePolicy,ContinuousCritic
from SBRL.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    FlattenExtractor,
    NatureCNN,
    create_mlp,
    get_actor_critic_arch
)

from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution, StateDependentNoiseDistribution
LOG_STD_MAX = 2
LOG_STD_MIN = -20

class Actor(BasePolicy):
    action_space:spaces.Box
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        net_arch: List[int],
        features_extractor: nn.Module,
        features_dim: int,
        activation_fn: Type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        full_std: bool = True,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        normalize_images: bool = True,
    ):
        super().__init__(
            observation_space,
            action_space,
            features_extractor=features_extractor,
            normalize_images=normalize_images,
            squash_output=True,
        )

        self.use_sde = use_sde
        self.sde_features_extractor = None
        self.net_arch = net_arch
        self.features_dim = features_dim
        self.activation_fn = activation_fn
        self.log_std_init = log_std_init
        self.use_expln = use_expln
        self.full_std = full_std
        self.clip_mean = clip_mean
        action_dim = get_action_dim(self.action_space)
        '创建MLP并保存最后一层'
        latent_pi_net = create_mlp(features_dim, -1, net_arch, activation_fn)
        self.latent_pi = nn.Sequential(*latent_pi_net)
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else features_dim

        "输出每个动作的mu和std"
        if self.use_sde:
            self.action_dist = StateDependentNoiseDistribution(
                action_dim, full_std=full_std, use_expln=use_expln, learn_features=True, squash_output=True
            )
            self.mu, self.log_std = self.action_dist.proba_distribution_net(
                latent_dim=last_layer_dim, latent_sde_dim=last_layer_dim, log_std_init=log_std_init
            )
            # Avoid numerical issues by limiting the mean of the Gaussian
            # to be in [-clip_mean, clip_mean]
            if clip_mean > 0.0:
                self.mu = nn.Sequential(self.mu, nn.Hardtanh(min_val=-clip_mean, max_val=clip_mean))
        else:
            self.action_dist = SquashedDiagGaussianDistribution(action_dim)  # type: ignore[assignment]
            self.mu = nn.Linear(last_layer_dim, action_dim)
            self.log_std = nn.Linear(last_layer_dim, action_dim)  # type: ignore[assignment]

    '获取需要保存的模型参数'
    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data=super()._get_constructor_parameters()

        data.update(
            dict(
                net_arch=self.net_arch,
                features_dim=self.features_dim,
                activation_fn=self.activation_fn,
                use_sde=self.use_sde,
                log_std_init=self.log_std_init,
                full_std=self.full_std,
                use_expln=self.use_expln,
                features_extractor=self.features_extractor,
                clip_mean=self.clip_mean,
            )
        )
        return data

    '获取标准差,仅仅在启动gSDE时候有效，让噪声依赖于状态，使得探索更加平滑连贯'
    def get_std(self) -> th.Tensor:
        msg = "get_std() is only available when using gSDE"
        # 强制检查：必须是 gSDE 对应的分布类型 StateDependentNoiseDistribution
        assert isinstance(self.action_dist, StateDependentNoiseDistribution), msg
        return self.action_dist.get_std(self.log_std)

    '为gSDE的探索矩阵重置新的权重参数'
    def reset_noise(self, batch_size: int = 1) -> None:
        msg = "reset_noise() is only available when using gSDE"
        # 强制检查：确保启用了 gSDE
        assert isinstance(self.action_dist, StateDependentNoiseDistribution), msg
        self.action_dist.sample_weights(self.log_std,batch_size=batch_size)

    "根据S给出动作的均值和方差"
    def get_action_dist_params(self, obs: th.Tensor,features:th.Tensor = None) -> Tuple[th.Tensor, th.Tensor, Dict[str, th.Tensor]]:
        if features is None:
            features = self.extract_features(obs, self.features_extractor)
        latent_pi = self.latent_pi(features)
        mean_actions = self.mu(latent_pi)
        'A:采用gSDE探索'
        if self.use_sde:
            'gSDE模式下，log_std是一个可独立训练的参数，需要将latent_pi传输出去以便gSDE的计算'
            return mean_actions,self.log_std,dict(latent_sde=latent_pi)
        'B:普通的SAC的做法'
        log_std = self.log_std(latent_pi)
        log_std = th.clamp(log_std,LOG_STD_MIN,LOG_STD_MAX)
        return mean_actions,log_std,{}

    "根据obs给出action，这里的deterministic决定了动作是否为确定的"
    def forward(self, obs: th.Tensor, deterministic: bool = False,features: th.Tensor = None) -> th.Tensor:
        mean_actions, log_std, kwargs = self.get_action_dist_params(obs,features)
        return self.action_dist.actions_from_params(mean_actions, log_std, deterministic=deterministic, **kwargs)

    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        return self(observation, deterministic)
    '训练时候的计算loss的方法'
    def action_log_prob(self, obs: th.Tensor,features: th.Tensor = None) -> Tuple[th.Tensor, th.Tensor]:
        mean_actions, log_std, kwargs = self.get_action_dist_params(obs,features=features)
        # print(mean_actions,log_std)
        # assert False
        # return action and associated log prob
        return self.action_dist.log_prob_from_params(mean_actions, log_std, **kwargs)

class SACPolicy(BasePolicy):
    actor:Actor
    critic:ContinuousCritic
    critic_target:ContinuousCritic
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = False,
        seg_state_dict: Dict[str, int] = None,
        state_selection_pattern: str = None,
        feature_weights_actor: List[float] = None,
        feature_weights_critic: List[float] = None,
        state_selection_num: int = None,
    ):
        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            squash_output=True,
            normalize_images=normalize_images,
        )

        if net_arch is None:
            net_arch=[256,256]
        self.feature_weights_actor = feature_weights_actor
        self.feature_weights_critic = feature_weights_critic
        actor_arch,critic_arch=get_actor_critic_arch(net_arch)
        self.seg_state_dict = seg_state_dict
        self.state_selection_pattern = state_selection_pattern
        self.state_selection_num = state_selection_num
        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.net_args = {
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "net_arch": actor_arch,
            "activation_fn": self.activation_fn,
            "normalize_images": normalize_images,
        }
        self.actor_kwargs = self.net_args.copy()

        sde_kwargs = {
            "use_sde": use_sde,
            "log_std_init": log_std_init,
            "use_expln": use_expln,
            "clip_mean": clip_mean,
        }
        self.actor_kwargs.update(sde_kwargs)
        self.critic_kwargs = self.net_args.copy()
        self.critic_kwargs.update(
            {
                "n_critics": n_critics,
                "net_arch": critic_arch,
                "share_features_extractor": share_features_extractor,
            }
        )
        print("SACPolicy初始化成功")
        self.share_features_extractor = share_features_extractor
        if self.state_selection_pattern == "DAFS":
            self.StateSelectionMoudleCritic = DAFS_AttentionEvaluationModule(seg_state_dict)
        elif self.state_selection_pattern == "DAFS_AC":
            self.StateSelectionMoudleCritic = DAFS_AttentionEvaluationModule(seg_state_dict)
            self.StateSelectionMoudleActor = DAFS_AttentionEvaluationModule(seg_state_dict)
        elif self.state_selection_pattern == "E2E" or self.state_selection_pattern == "E2E_AC":
            num_groups = len(self.seg_state_dict)
            self.StateSelectionMoudleActor = nn.Parameter(th.ones(num_groups))
            self.StateSelectionMoudleCritic = nn.Parameter(th.ones(num_groups))
        self._build(lr_schedule)
        print("SACPolicy 初始化成功，优化器绑定完毕。")

    def get_expanded_gamma(self, gamma_group):
        expanded_weights = []
        # 按照 seg_state_dict 的定义顺序扩展
        for i, (name, dim) in enumerate(self.seg_state_dict.items()):
            expanded_weights.append(gamma_group[i].repeat(dim))
        return th.cat(expanded_weights).view(1, -1)  # 形状为 [1, Total_Features]

    '根据学习率设置critic网络、target_crtic网络和actor网络'
    def _build(self, lr_schedule: Schedule) -> None:
        # ==========================================
        # 1. 构建 Actor 及其优化器
        # ==========================================
        self.actor = self.make_actor()
        actor_parameters = list(self.actor.parameters())

        # 检查是否需要将 DAFS 模块参数加入 Actor 优化器
        if hasattr(self, "StateSelectionMoudleActor"):
            if self.state_selection_pattern == "E2E" or self.state_selection_pattern == "E2E_AC":
                # 如果是 Parameter 对象，直接放入列表
                actor_parameters += [self.StateSelectionMoudleActor]
                print(">>> E2E Actor 参数已加入 Actor 优化器")
            else:
                # 如果是神经网络模块，使用 .parameters()
                actor_parameters += list(self.StateSelectionMoudleActor.parameters())
                print(">>> DAFS Actor 模块已加入 Actor 优化器")

        # 【修复点】：这里必须传入 actor_parameters，而不是 self.actor.parameters()
        self.actor.optimizer = self.optimizer_class(
            actor_parameters,
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

        # ==========================================
        # 2. 构建 Critic 及其优化器
        # ==========================================
        if self.share_features_extractor:
            self.critic = self.make_critic(features_extractor=self.actor.features_extractor)
            # 避免共享的 features_extractor 在 Critic 端重复更新
            critic_parameters = [param for name, param in self.critic.named_parameters() if
                                 "features_extractor" not in name]
        else:
            self.critic = self.make_critic(features_extractor=None)
            critic_parameters = list(self.critic.parameters())

        # 检查是否需要将 DAFS 模块参数加入 Critic 优化器
        if hasattr(self, "StateSelectionMoudleCritic"):
            if self.state_selection_pattern == "E2E" or self.state_selection_pattern == "E2E_AC":
                critic_parameters += [self.StateSelectionMoudleCritic]
                print(">>> E2E Critic 参数已加入 Critic 优化器")
            else:
                critic_parameters += list(self.StateSelectionMoudleCritic.parameters())
                print(">>> DAFS Critic 模块已加入 Critic 优化器")

        self.critic.optimizer = self.optimizer_class(
            critic_parameters,
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

        # ==========================================
        # 3. 构建 Target Critic
        # ==========================================
        self.critic_target = self.make_critic(features_extractor=None)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.set_training_mode(False)


    '获取构造参数'
    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            dict(
                net_arch=self.net_arch,
                activation_fn=self.net_args["activation_fn"],
                use_sde=self.actor_kwargs["use_sde"],
                log_std_init=self.actor_kwargs["log_std_init"],
                use_expln=self.actor_kwargs["use_expln"],
                clip_mean=self.actor_kwargs["clip_mean"],
                n_critics=self.critic_kwargs["n_critics"],
                lr_schedule=self._dummy_schedule,  # dummy lr schedule, not needed for loading policy alone
                optimizer_class=self.optimizer_class,
                optimizer_kwargs=self.optimizer_kwargs,
                features_extractor_class=self.features_extractor_class,
                features_extractor_kwargs=self.features_extractor_kwargs,
            )
        )
        return data

    def reset_noise(self,batch_size:int = 1):
        self.actor.reset_noise(batch_size=batch_size)

    def make_actor(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> Actor:
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return Actor(**actor_kwargs).to(self.device)

    def make_critic(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> ContinuousCritic:
        critic_kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return ContinuousCritic(**critic_kwargs).to(self.device)

    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        if self.state_selection_pattern == "DAFS_AC":
            features = self.actor.extract_features(observation,self.actor.features_extractor)
            with th.no_grad():
                weights_a, _ = self.StateSelectionMoudleActor(features)
                s_prime_actor = weights_a * features
            return self.actor(observation,deterministic=deterministic,features=s_prime_actor)
        elif self.state_selection_pattern == "E2E_AC":
            features = self.actor.extract_features(observation, self.actor.features_extractor)
            with th.no_grad():
                weights_a = self.get_expanded_gamma(self.StateSelectionMoudleActor)
                s_prime_actor = weights_a * features
            return self.actor(observation, deterministic=deterministic, features=s_prime_actor)
        elif self.state_selection_pattern == "fixed_feature":
            # 静态权重模式：使用预定义的 feature_weights_actor
            if self.feature_weights_actor is not None:
                features = self.actor.extract_features(observation, self.actor.features_extractor)
                # 将 List 转换为 Tensor 并移动到对应设备
                w_list = th.tensor(self.feature_weights_actor, device=self.device, dtype=th.float32)
                # 构造全量特征权重向量（处理广播：1个权重对应多个维度）
                expanded_weights = []
                # 按照 seg_state_dict 的顺序（字典序）遍历
                for i, (name, dim) in enumerate(self.seg_state_dict.items()):
                    # 将该特征的权重重复 dim 次
                    expanded_weights.append(w_list[i].repeat(dim))
                # 拼接成与 features 维度一致的向量 [Batch, Features_Dim]
                final_w = th.cat(expanded_weights).view(1, -1)
                features = final_w * features
                return self.actor(observation,deterministic=deterministic,features=features)
        else:
            return self.actor(observation,deterministic)
    '设置训练模式'
    def set_training_mode(self, mode: bool) -> None:
        self.actor.set_training_mode(mode)
        self.critic.set_training_mode(mode)
        self.training = mode

    def get_observation_feature(self,observation: th.Tensor):
        return self.critic.get_observation_feature(observation)

    def critic_with_state_selection(self, observation: th.Tensor, actions: th.Tensor) -> Tuple[
        Tuple[th.Tensor, ...], th.Tensor, th.Tensor, th.Tensor]:
        # 1. 获取原始特征
        features = self.get_observation_feature(observation)
        # 2. 通过注意力模块计算权重
        if self.state_selection_pattern == "E2E" or self.state_selection_pattern == "E2E_AC":
            group_weights_critic = self.StateSelectionMoudleCritic
            final_feature_weights_critic = self.get_expanded_gamma(group_weights_critic)
        else:
            final_feature_weights_critic, group_weights_critic = self.StateSelectionMoudleCritic(features)
        # 3. 得到“虚拟世界”状态 s_prime
        s_prime = final_feature_weights_critic * features
        # 4. Critic 在虚拟世界中评估动作
        q_values = self.critic.get_q_values(s_prime, actions)
        # 返回 Q值、扩展后的权重、组权重、以及 虚拟状态s_prime
        return q_values, final_feature_weights_critic, group_weights_critic, s_prime


MlpPolicy = SACPolicy

class CnnPolicy(SACPolicy):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        features_extractor_class: Type[BaseFeaturesExtractor] = NatureCNN,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = False,
        seg_state_dict: Dict[str, int] = None,
        state_selection_pattern: str = None
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            use_sde,
            log_std_init,
            use_expln,
            clip_mean,
            features_extractor_class,
            features_extractor_kwargs,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            n_critics,
            share_features_extractor,
        )

class MultiInputPolicy(SACPolicy):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        features_extractor_class: Type[BaseFeaturesExtractor] = CombinedExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = False,
        seg_state_dict: Dict[str, int] = None,
        state_selection_pattern: str = None,
        feature_weights_actor: List[float] = None,
        feature_weights_critic: List[float] = None,
        state_selection_num: int = None
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            use_sde,
            log_std_init,
            use_expln,
            clip_mean,
            features_extractor_class,
            features_extractor_kwargs,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            n_critics,
            share_features_extractor,
            seg_state_dict,
            state_selection_pattern,
            feature_weights_actor,
            feature_weights_critic,
            state_selection_num,
        )