from typing import Any, Dict, List, Optional, Type, Union, Tuple

import torch as th
from gymnasium import spaces
from torch import nn

from SBRL.common.AttentionNet import DAFS_AttentionEvaluationModule
from SBRL.common.policies import BasePolicy,ContinuousCritic
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.type_aliases import Schedule
from SBRL.common.torch_layers import (
    BaseFeaturesExtractor,
    FlattenExtractor,
    create_mlp,
    NatureCNN,
    get_actor_critic_arch,
    CombinedExtractor,
)



class Actor(BasePolicy):
    def __init__(
            self,
            observation_space: spaces.Space,
            action_space: spaces.Box,
            net_arch: List[int],
            features_extractor: nn.Module,
            features_dim: int,
            activation_fn: Type[nn.Module] = nn.ReLU,
            normalize_images: bool = True,
    ):
        super().__init__(
            observation_space,
            activation_fn,
            features_extractor=features_extractor,
            normalize_images=normalize_images,
            squash_output=True,
        )

        self.net_arch = net_arch
        self.features_dim = features_dim
        self.activation_fn = activation_fn

        action_dim=get_action_dim(action_space)
        actor_net = create_mlp(features_dim,action_dim,net_arch,activation_fn,squash_output=True)
        self.mu = nn.Sequential(*actor_net)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()

        data.update(
            dict(
                net_arch=self.net_arch,
                features_dim=self.features_dim,
                activation_fn=self.activation_fn,
                features_extractor=self.features_extractor,
            )
        )
        return data

    def forward(self, obs: th.Tensor, features: Optional[th.Tensor] = None) -> th.Tensor:
        if features is None:
            features = self.extract_features(obs, self.features_extractor)
        return self.mu(features)

    def _predict(self, observation: th.Tensor, deterministic: bool = False,
                 features: Optional[th.Tensor] = None) -> th.Tensor:
        # TD3 默认是确定性策略，deterministic 参数在预测时不影响行为
        return self.forward(observation, features=features)


class TD3Policy(BasePolicy):
    actor:Actor
    actor_target:Actor
    critic:ContinuousCritic
    critic_target:ContinuousCritic
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        lr_schedule:Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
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
            if features_extractor_class == NatureCNN:
                net_arch = [256, 256]
            else:
                net_arch = [400, 300]
        self.seg_state_dict = seg_state_dict
        self.state_selection_pattern = state_selection_pattern
        self.state_selection_num = state_selection_num
        # print(self.state_selection_num)
        # assert False
        actor_arch, critic_arch = get_actor_critic_arch(net_arch)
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
        self.critic_kwargs = self.net_args.copy()
        self.critic_kwargs.update(
            {
                "n_critics": n_critics,
                "net_arch": critic_arch,
                "share_features_extractor": share_features_extractor,
            }
        )
        if self.state_selection_pattern == "DAFS":
            self.StateSelectionMoudleCritic = DAFS_AttentionEvaluationModule(seg_state_dict)
        elif self.state_selection_pattern == "DAFS_AC":
            self.StateSelectionMoudleCritic = DAFS_AttentionEvaluationModule(seg_state_dict)
            self.StateSelectionMoudleActor = DAFS_AttentionEvaluationModule(seg_state_dict)
        elif self.state_selection_pattern == "E2E" or self.state_selection_pattern == "E2E_AC":
            num_groups = len(self.seg_state_dict)
            self.StateSelectionMoudleActor = nn.Parameter(th.ones(num_groups))
            self.StateSelectionMoudleCritic = nn.Parameter(th.ones(num_groups))
            # print(self.StateSelectionMoudleActor)
            # print(self.StateSelectionMoudleCritic)
        self.feature_weights_actor = feature_weights_actor
        self.feature_weights_critic = feature_weights_critic
        # 预计算固定权重 Tensor (用于 fixed_feature 模式)

        self._setup_fixed_weights()

        self.share_features_extractor = share_features_extractor

        self._build(lr_schedule)

    def get_expanded_gamma(self, gamma_group):
        expanded_weights = []
        # 按照 seg_state_dict 的定义顺序扩展
        for i, (name, dim) in enumerate(self.seg_state_dict.items()):
            expanded_weights.append(gamma_group[i].repeat(dim))
        return th.cat(expanded_weights).view(1, -1)  # 形状为 [1, Total_Features]

    def _setup_fixed_weights(self) -> None:
        """将 List 形式的权重根据维度信息扩展为全量特征向量"""
        if self.feature_weights_actor is not None:
            w_a = th.tensor(self.feature_weights_actor, dtype=th.float32)
            expanded_a = []
            for i, (name, dim) in enumerate(self.seg_state_dict.items()):
                expanded_a.append(w_a[i].repeat(dim))
            # 注册为 buffer，自动处理设备(GPU/CPU)转换且不计入梯度更新
            self.register_buffer("actor_fixed_weights", th.cat(expanded_a).view(1, -1))

        if self.feature_weights_critic is not None:
            w_c = th.tensor(self.feature_weights_critic, dtype=th.float32)
            expanded_c = []
            for i, (name, dim) in enumerate(self.seg_state_dict.items()):
                expanded_c.append(w_c[i].repeat(dim))
            self.register_buffer("critic_fixed_weights", th.cat(expanded_c).view(1, -1))


    #构建AC网络+优化器
    def _build(self, lr_schedule: Schedule) -> None:
        self.actor = self.make_actor(features_extractor=None)
        self.actor_target = self.make_actor(features_extractor=None)
        self.actor_target.load_state_dict(self.actor.state_dict())
        '设置动作网络和目标动作网络'

        actor_parameters = list(self.actor.parameters())
        if hasattr(self, "StateSelectionMoudleActor"):
            if hasattr(self, "StateSelectionMoudleActor"):
                if self.state_selection_pattern == "E2E" or self.state_selection_pattern == "E2E_AC":
                    # 如果是 Parameter 对象，直接放入列表
                    actor_parameters += [self.StateSelectionMoudleActor]
                    print(">>> E2E Actor 参数已加入 Actor 优化器")
                else:
                    # 如果是神经网络模块，使用 .parameters()
                    actor_parameters += list(self.StateSelectionMoudleActor.parameters())
                    print(">>> DAFS Actor 模块已加入 Actor 优化器")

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
            self.critic_target = self.make_critic(features_extractor=self.actor_target.features_extractor)
            critic_parameters = [param for name, param in self.critic.named_parameters() if
                                 "features_extractor" not in name]
        else:
            self.critic = self.make_critic(features_extractor=None)
            self.critic_target = self.make_critic(features_extractor=None)
            critic_parameters = list(self.critic.parameters())

        if hasattr(self, "StateSelectionMoudleCritic"):
            if self.state_selection_pattern == "E2E" or self.state_selection_pattern == "E2E_AC":
                critic_parameters += [self.StateSelectionMoudleCritic]
                print(">>> E2E Critic 参数已加入 Critic 优化器")
            else:
                critic_parameters += list(self.StateSelectionMoudleCritic.parameters())
                print(">>> DAFS Critic 模块已加入 Critic 优化器")

        self.critic_target.load_state_dict(self.critic.state_dict())

        self.critic.optimizer = self.optimizer_class(
            critic_parameters,
            lr=lr_schedule(1),  # type: ignore[call-arg]
            **self.optimizer_kwargs,
        )

        self.actor_target.set_training_mode(False)
        self.critic_target.set_training_mode(False)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()

        data.update(
            dict(
                net_arch=self.net_arch,
                activation_fn=self.net_args["activation_fn"],
                n_critics=self.critic_kwargs["n_critics"],
                lr_schedule=self._dummy_schedule,  # dummy lr schedule, not needed for loading policy alone
                optimizer_class=self.optimizer_class,
                optimizer_kwargs=self.optimizer_kwargs,
                features_extractor_class=self.features_extractor_class,
                features_extractor_kwargs=self.features_extractor_kwargs,
                share_features_extractor=self.share_features_extractor,
            )
        )
        return data

    def make_actor(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> Actor:
        actor_kwargs = self._update_features_extractor(self.actor_kwargs,features_extractor)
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
            return self.actor(observation, features=s_prime_actor)
        else:
            return self.actor(observation)

    def forward(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        return self._predict(observation, deterministic=deterministic)

    def set_training_mode(self, mode: bool) -> None:
        self.actor.set_training_mode(mode)
        self.critic.set_training_mode(mode)
        self.training = mode

    def get_observation_feature(self, observation: th.Tensor):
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

MlpPolicy = TD3Policy

class CnnPolicy(TD3Policy):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        features_extractor_class: Type[BaseFeaturesExtractor] = NatureCNN,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = False,
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            features_extractor_class,
            features_extractor_kwargs,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            n_critics,
            share_features_extractor,
        )

class MultiInputPolicy(TD3Policy):
    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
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
        state_selection_num: int = None,
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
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

