import collections
import copy
import warnings
from abc import ABC, abstractmethod
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar, Union, overload

import numpy as np
import torch as th
from gymnasium import spaces
from torch import nn
from SBRL.common.AttentionNet import *

from SBRL.common.torch_layers import (
    FlattenExtractor,
    BaseFeaturesExtractor,
    NatureCNN,
    CombinedExtractor,
    MlpExtractor,
    create_mlp,
    MADA_MlpExtractor
)

from stable_baselines3.common.preprocessing import get_action_dim, is_image_space, maybe_transpose, preprocess_obs
from stable_baselines3.common.distributions import (
    BernoulliDistribution,
    CategoricalDistribution,
    DiagGaussianDistribution,
    Distribution,
    MultiCategoricalDistribution,
    StateDependentNoiseDistribution,
    make_proba_distribution,
)
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.utils import get_device, is_vectorized_observation, obs_as_tensor

class BaseModel(nn.Module):
    optimizer: th.optim.Optimizer

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor, #特征提取器的class
        features_extractor_kwargs: Optional[Dict[str, Any]] = None, #特征提取器的参数
        features_extractor: Optional[BaseFeaturesExtractor] = None, #具体的特征提取器
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        '参数初始化'
        if optimizer_kwargs is None:
            optimizer_kwargs = {}

        if features_extractor_kwargs is None:
            features_extractor_kwargs = {}

        self.observation_space = observation_space
        self.action_space = action_space
        self.features_extractor = features_extractor
        self.normalize_images = normalize_images

        self.optimizer_class = optimizer_class
        self.optimizer_kwargs = optimizer_kwargs

        #特征提取器的种类
        self.features_extractor_class = features_extractor_class
        self.features_extractor_kwargs = features_extractor_kwargs
        '防止使用CNN的时候没有标准化图像数据导致训练崩溃'
        if normalize_images is False and issubclass(features_extractor_class, (NatureCNN, CombinedExtractor)):
            self.features_extractor_kwargs.update(dict(normalized_image=True))

    '返回策略所采用的设备,CUDA or CPU'
    @property
    def device(self) -> th.device:
        return get_device('auto')

    '建立特征提取器，obs和feature_dim'
    def make_features_extractor(self) -> BaseFeaturesExtractor:
        return self.features_extractor_class(self.observation_space, **self.features_extractor_kwargs)
    '提取特征'
    def extract_features(self, obs: th.Tensor, features_extractor: BaseFeaturesExtractor) -> th.Tensor:
        preprocessed_obs = preprocess_obs(obs, self.observation_space, normalize_images=self.normalize_images)
        return features_extractor(preprocessed_obs)

    '设置当前模式为train模式或者eval模式'
    def set_training_mode(self, mode: bool) -> None:
        self.train(mode)

    '将observation转化为tensor，输入到运算设备当中，同时返回一个bool值表明这是批数据还是一条数据'
    def obs_to_tensor(self, observation: Union[np.ndarray, Dict[str, np.ndarray]]) -> Tuple[th.Tensor, bool]:
        vectorized_env = False
        if isinstance(observation, dict):
            observation = copy.deepcopy(observation)
            for key, obs in observation.items():
                obs_space = self.observation_space.spaces[key]
                if is_image_space(obs_space):
                    obs_ = maybe_transpose(obs, obs_space)
                else:
                    obs_ = np.array(obs)
                vectorized_env = vectorized_env or is_vectorized_observation(obs_, obs_space)
                # Add batch dimension if needed
                observation[key] = obs_.reshape((-1, *self.observation_space[key].shape))

        elif is_image_space(self.observation_space):
            observation = maybe_transpose(observation, self.observation_space)

        else:
            observation = np.array(observation)

        if not isinstance(observation, dict):
            vectorized_env = is_vectorized_observation(observation, self.observation_space)
            observation = observation.reshape((-1, *self.observation_space.shape))

        observation = obs_as_tensor(observation, self.device)
        return observation, vectorized_env

    '获取需要保存的构造参数'
    def _get_constructor_parameters(self) -> Dict[str, Any]:
        return dict(
            observation_space=self.observation_space,
            action_space=self.action_space,
            normalize_images=self.normalize_images,
        )
    '更新特征提取器的参数'
    def _update_features_extractor(
        self,
        net_kwargs: Dict[str, Any],
        features_extractor: Optional[BaseFeaturesExtractor] = None,
    ) -> Dict[str, Any]:
        net_kwargs = net_kwargs.copy()
        if features_extractor is None:
            features_extractor = self.make_features_extractor()
        net_kwargs.update(dict(features_extractor=features_extractor, features_dim=features_extractor.features_dim))
        return net_kwargs

class BasePolicy(BaseModel, ABC):
    features_extractor: BaseFeaturesExtractor

    def __init__(self, *args, squash_output: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._squash_output = squash_output

    '获取squash_output'
    @property
    def squash_output(self) -> bool:
        return self._squash_output

    '参数正交初始化'
    @staticmethod
    def init_weights(module: nn.Module, gain: float = 1) -> None:
        "假设权重矩阵W的特征值为a"
        "若a的值>1或者<1,如果经过无数次的迭代，那么数值会趋于无穷大或者0"
        "所以设置W为正交矩阵，使得比在传播的时候不会发生数值爆炸问题"
        #参数正交初始化
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            '此外，由于激活函数的存在，需要利用gain来抵消激活函数的影响，其中relu的gain为根号2，tanh为5/3'
            nn.init.orthogonal_(module.weight, gain=gain)
            if module.bias is not None:
                module.bias.data.fill_(0.0)
    '将动作值从上下限规范到(-1,1)'
    def scale_action(self, action: np.ndarray) -> np.ndarray:
        '将动作值从上下限压缩到(-1，1)'
        low, high = self.action_space.low, self.action_space.high
        return 2.0 * ((action - low) / (high - low)) - 1.0
    '还原动作值'
    def unscale_action(self, scaled_action: np.ndarray) -> np.ndarray:
        low, high = self.action_space.low, self.action_space.high
        return low + (0.5 * (scaled_action + 1.0) * (high - low))

    '根据给定的obs获取动作，deterministic用于决定动作的值是不是确定的'
    @abstractmethod
    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        """
        Get the action according to the policy for a given observation.

        By default provides a dummy implementation -- not all BasePolicy classes
        implement this, e.g. if they are a Critic in an Actor-Critic method.

        :param observation:
        :param deterministic: Whether to use stochastic or deterministic actions
        :return: Taken action according to the policy
        """

    def predict(
        self,
        observation: Union[np.ndarray, Dict[str, np.ndarray]],
        state: Optional[Tuple[np.ndarray, ...]] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        '切换到评估模式'
        self.set_training_mode(False)
        '数据整形'
        observation, vectorized_env = self.obs_to_tensor(observation)
        with th.no_grad():
            '调用内部的_predict获取对应的action_tensor'
            if isinstance(observation, dict):
                # 遍历字典中的每一个键值对
                for key in observation:
                    # 如果这个 Tensor 是 Double (float64)，就转成 Float (float32)
                    if observation[key].dtype == th.double:
                        observation[key] = observation[key].float()
            elif isinstance(observation, th.Tensor):
                # 如果碰巧不是字典而是单个 Tensor，也处理一下
                if observation.dtype == th.double:
                    observation = observation.float()
            actions = self._predict(observation, deterministic=deterministic)
        '数据从gpu传回cpu并转变为numpy'
        actions = actions.cpu().numpy().reshape((-1, *self.action_space.shape))

        if isinstance(self.action_space, spaces.Box):
            if self.squash_output:
                '数据如果经过tanh函数到(-1,1)，则还原为原始的动作值'
                actions = self.unscale_action(actions)
            else:
                '否则对动作进行clip防止动作越界'
                actions = np.clip(actions, self.action_space.low, self.action_space.high)
        '维度还原，如果，只传入了一个动作，那么对应的动作值也应该只有一个'
        if not vectorized_env:
            actions = actions.squeeze(axis=0)

        return actions, state


class ActorCriticPolicy(BasePolicy):
    def __init__(
        self,
        observation_space: spaces.Space,#状态空间
        action_space: spaces.Space,#动作空间
        lr_schedule: Schedule,#学习率函数
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,#网络结构
        activation_fn: Type[nn.Module] = nn.Tanh,#激活函数
        ortho_init: bool = True,#是否采样正交初始化
        use_sde: bool = False,#是否采样sde
        log_std_init: float = 0.0,#初始探索噪声的标准差
        full_std: bool = True,#SDE专用参数
        use_expln: bool = False,#是否采用explan来代替exp使得训练更加稳定
        squash_output: bool = False,#是否采用tanh函数将action值强压到(-1,1)之间
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,#特征提取器。默认是直接展品
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,#特征提取器参数
        share_features_extractor: bool = True,#是否共享参数层
        normalize_images: bool = True,#图像有没有标准化
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,#优化器种类
        optimizer_kwargs: Optional[Dict[str, Any]] = None,#优化器参数
        seg_state_dict: Dict[str, int] = None,
        state_selection_pattern:str = None
    ):
        '设置优化器为Adam优化器，并设置初始的eps'
        if optimizer_kwargs is None:
            optimizer_kwargs = {}
            if optimizer_class == th.optim.Adam:
                optimizer_kwargs["eps"] = 1e-5
        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            squash_output=squash_output,
            normalize_images=normalize_images,
        )

        if isinstance(net_arch, list) and len(net_arch) > 0 and isinstance(net_arch[0], dict):
            warnings.warn(
                (
                    "As shared layers in the mlp_extractor are removed since SB3 v1.8.0, "
                    "you should now pass directly a dictionary and not a list "
                    "(net_arch=dict(pi=..., vf=...) instead of net_arch=[dict(pi=..., vf=...)])"
                ),
            )
            net_arch = net_arch[0]
        '如果net_arch参数为None，则自行添加参数'
        if net_arch is None:
            '这俩爹CNN采用的DQN当中的CNN'
            if features_extractor_class == NatureCNN:
                net_arch = []
            else:
                net_arch = dict(pi=[64, 64], vf=[64, 64])
        self.state_selection_pattern=state_selection_pattern
        self.seg_state_dict=seg_state_dict
        '这里的ae-moudle指的是Critic的状态选择模块'
        if state_selection_pattern == "DAFS":
            self.ae_moudle = DAFS_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
        elif state_selection_pattern == "DAFS_AC":
            self.ae_moudle = DAFS_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
            self.ae_moudle_Actor = DAFS_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
        elif state_selection_pattern == "SAN_local":
            self.san_moudle = SAN_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
        elif state_selection_pattern == "SAN_global":
            self.san_moudle = SAN_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
        elif state_selection_pattern == "DAFS_AC_full_state":
            self.ae_moudle_Actor = DAFS_full_state_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
            self.ae_moudle = DAFS_full_state_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
        elif state_selection_pattern == "MADA":
            self.ae_moudle = DAFS_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
            self.num_actions = self.action_space.shape[0]
            self.ae_moudle_Actor = nn.ModuleList([
                DAFS_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
                for _ in range(self.num_actions)
            ])
        elif state_selection_pattern == "MADAA":
            self.ae_moudle = DAFS_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
            self.num_actions = self.action_space.shape[0]
            self.ae_moudle_Actor = nn.ModuleList([
                DAFS_full_state_AttentionEvaluationModule(seg_state_dict=self.seg_state_dict).to(self.device)
                for _ in range(self.num_actions)
            ])


        'AC的网络结构、激活函数以及是否采用正交初始化'
        self.net_arch = net_arch
        self.activation_fn = activation_fn
        self.ortho_init = ortho_init

        'AC的obs是否采用相同的特征提取器，建立特征提取器，获取特征的维度'
        self.share_features_extractor = share_features_extractor
        self.features_extractor = self.make_features_extractor()
        self.features_dim = self.features_extractor.features_dim

        if self.share_features_extractor:
            self.pi_features_extractor = self.features_extractor
            self.vf_features_extractor = self.features_extractor
        else:
            self.pi_features_extractor = self.features_extractor
            self.vf_features_extractor = self.make_features_extractor()

        self.log_std_init = log_std_init
        dist_kwargs = None
        if use_sde:
            dist_kwargs = {
                "full_std": full_std,
                "squash_output": squash_output,
                "use_expln": use_expln,
                "learn_features": False,
            }

        self.use_sde = use_sde
        self.dist_kwargs = dist_kwargs
        '建立动作分布'
        self.action_dist = make_proba_distribution(action_space, use_sde=use_sde, dist_kwargs=dist_kwargs)
        self._build(lr_schedule)

    '建立MLP特征提取器，主要用于网络训练,建立AC网络'
    def _build_mlp_extractor(self) -> None:
        if self.state_selection_pattern == "MADA" or self.state_selection_pattern == "MADAA":
            self.mlp_extractor = MADA_MlpExtractor(
                self.features_dim,
                net_arch=self.net_arch,
                activation_fn=self.activation_fn,
                device=self.device,
                num_actions=self.action_space.shape[0],
            )
        else:
            self.mlp_extractor = MlpExtractor(
                self.features_dim,
                net_arch=self.net_arch,
                activation_fn=self.activation_fn,
                device=self.device,
            )


    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        latent_dim_pi = self.mlp_extractor.latent_dim_pi

        '构建AC网络的输出'
        'Actor网络输出一个概率分布，Critic网络则输出对应的值'
        if self.state_selection_pattern == "MADA" or self.state_selection_pattern == "MADAA":
            self.action_nets = nn.ModuleList([
                nn.Linear(self.mlp_extractor.latent_dim_pi, 1)
                for _ in range(self.num_actions)
            ]).to(self.device)
            self.log_std = nn.Parameter(th.ones(self.num_actions) * self.log_std_init, requires_grad=True)
            '占位防止报错'
            self.action_net = self.action_nets[0]
        else:
            if isinstance(self.action_dist, DiagGaussianDistribution):
                self.action_net, self.log_std = self.action_dist.proba_distribution_net(
                    latent_dim=latent_dim_pi, log_std_init=self.log_std_init
                )
            elif isinstance(self.action_dist, StateDependentNoiseDistribution):
                self.action_net, self.log_std = self.action_dist.proba_distribution_net(
                    latent_dim=latent_dim_pi, latent_sde_dim=latent_dim_pi, log_std_init=self.log_std_init
                )
            elif isinstance(self.action_dist, (CategoricalDistribution, MultiCategoricalDistribution, BernoulliDistribution)):
                self.action_net = self.action_dist.proba_distribution_net(latent_dim=latent_dim_pi)
            else:
                raise NotImplementedError(f"Unsupported distribution '{self.action_dist}'.")

        "Critic网络"
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)

        '规定了每个网络的特征提取的概念gain，用于正交化'
        if self.ortho_init:
            module_gains = {
                self.features_extractor: np.sqrt(2),
                self.mlp_extractor: np.sqrt(2),
                self.action_net: 0.01,
                self.value_net: 1,
            }
            if not self.share_features_extractor:
                del module_gains[self.features_extractor]
                module_gains[self.pi_features_extractor] = np.sqrt(2)
                module_gains[self.vf_features_extractor] = np.sqrt(2)

            for module, gain in module_gains.items():
                module.apply(partial(self.init_weights, gain=gain))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    "得到obs的输入AC网络的，a,V(st)以及loga"
    def forward(self, obs: th.Tensor, deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        # print(obs)
        features = self.features_extractor(obs)
        # print(features)
        # print(self.features_extractor.features_dim)
        # print(self.share_features_extractor)
        if self.share_features_extractor:
            latent_pi,latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)

        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob

    "将D_AFS模块加入导状态选择当中"
    def forward_D_AFS(self, obs: th.Tensor, deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        features = self.features_extractor(obs)
        feature_weights_critic,group_weights_critic= self.ae_moudle(features)
        # print(feature_weights)
        # print(group_weights)
        virtual_features = features * feature_weights_critic
        if self.share_features_extractor:
            latent_pi = self.mlp_extractor.forward_actor(features)
            latent_vf = self.mlp_extractor.forward_critic(virtual_features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            vf_weights,group_weights = self.ae_moudle(vf_features)
            virtual_vf_features = vf_features * vf_weights
            latent_vf = self.mlp_extractor.forward_critic(virtual_vf_features)

        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))

        return actions, values, log_prob

    def forward_D_AFS_AC(self, obs: th.Tensor, deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        features = self.features_extractor(obs)
        if self.share_features_extractor:
            feature_weights_critic, group_weights_critic = self.ae_moudle(features)
            feature_weights_actor, group_weights_actor = self.ae_moudle_Actor(features)
            virtual_features_critic = features * feature_weights_critic
            virtual_features_actor = features * feature_weights_actor
            latent_pi = self.mlp_extractor.forward_actor(virtual_features_actor)
            latent_vf = self.mlp_extractor.forward_critic(virtual_features_critic)
        else:
            pi_features, vf_features = features
            feature_weights_critic, group_weights_critic = self.ae_moudle(pi_features)
            feature_weights_actor, group_weights_actor = self.ae_moudle_Actor(vf_features)
            virtual_features_critic = pi_features * feature_weights_critic
            virtual_features_actor = vf_features * feature_weights_actor
            latent_pi = self.mlp_extractor.forward_actor(virtual_features_actor)
            latent_vf = self.mlp_extractor.forward_critic(virtual_features_critic)

        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))

        return actions, values, log_prob

    def forward_SAN_local(self, obs: th.Tensor, deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        features = self.features_extractor(obs)
        local_group_weights,global_group_weights,final_local_weights,final_global_weights=self.san_moudle(features)
        # print(feature_weights)
        # print(group_weights)
        virtual_features = features * final_local_weights
        if self.share_features_extractor:
            latent_pi = self.mlp_extractor.forward_actor(features)
            latent_vf = self.mlp_extractor.forward_critic(virtual_features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            vf_weights,group_weights = self.ae_moudle(vf_features)
            virtual_vf_features = vf_features * vf_weights
            latent_vf = self.mlp_extractor.forward_critic(virtual_vf_features)

        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))

        return actions, values, log_prob

    def forward_SAN_global(self, obs: th.Tensor, deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        features = self.features_extractor(obs)
        local_group_weights,global_group_weights,final_local_weights,final_global_weights=self.san_moudle(features)
        # print(feature_weights)
        # print(group_weights)
        virtual_features = features * final_global_weights
        if self.share_features_extractor:
            latent_pi = self.mlp_extractor.forward_actor(features)
            latent_vf = self.mlp_extractor.forward_critic(virtual_features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            vf_weights,group_weights = self.ae_moudle(vf_features)
            virtual_vf_features = vf_features * vf_weights
            latent_vf = self.mlp_extractor.forward_critic(virtual_vf_features)

        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))

        return actions, values, log_prob

    def forward_MADA(self, obs: th.Tensor, deterministic: bool = False) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        features = self.features_extractor(obs)
        feature_weights_critic, group_weights_critic = self.ae_moudle(features)
        feature_weights_actor = []
        group_weights_actor = []
        for selector in self.ae_moudle_Actor:
            f_w, g_w = selector(features)
            feature_weights_actor.append(f_w)
            group_weights_actor.append(g_w)
        virtual_features_critic = features * feature_weights_critic
        virtual_features_actor = []
        for f_w in feature_weights_actor:
            virtual_features_actor.append(f_w * features)
        latent_vf = self.mlp_extractor.forward_critic(virtual_features_critic)
        values = self.value_net(latent_vf)
        latent_pi = []
        for i, virtual_feature in enumerate(virtual_features_actor):
            # 调用新类中的 forward_actor_i，根据索引 i 使用对应的 MLP 提取器
            # i=0 对应 Steer 的网络，i=1 对应 Throttle 的网络
            latent = self.mlp_extractor.forward_actor_i(virtual_feature, i)
            latent_pi.append(latent)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob

    "将obs输入AC网络提取特征"
    def extract_features(self, obs: th.Tensor) -> Union[th.Tensor, Tuple[th.Tensor, th.Tensor]]:
        if self.share_features_extractor:
            return super().extract_features(obs, self.features_extractor)
        else:
            pi_features = super().extract_features(obs, self.pi_features_extractor)
            vf_features = super().extract_features(obs, self.vf_features_extractor)
            return pi_features, vf_features

    '获取动作的概率分布'
    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> Distribution:
        'action_net输出每个动作的mean用于后续建立概率'
        if isinstance(latent_pi,list):
            mean_actions = th.cat([self.action_nets[i](lp) for i, lp in enumerate(latent_pi)], dim=1)
        else:
            mean_actions = self.action_net(latent_pi)
        if isinstance(self.action_dist, DiagGaussianDistribution):
            return self.action_dist.proba_distribution(mean_actions, self.log_std)
        elif isinstance(self.action_dist, CategoricalDistribution):
            # Here mean_actions are the logits before the softmax
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, MultiCategoricalDistribution):
            # Here mean_actions are the flattened logits
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, BernoulliDistribution):
            # Here mean_actions are the logits (before rounding to get the binary actions)
            return self.action_dist.proba_distribution(action_logits=mean_actions)
        elif isinstance(self.action_dist, StateDependentNoiseDistribution):
            return self.action_dist.proba_distribution(mean_actions, self.log_std, latent_pi)
        else:
            raise ValueError("Invalid action distribution")

    "通过obs获取动作的概率分布"
    def get_distribution(self, obs: th.Tensor) -> Distribution:
        features = self.features_extractor(obs)
        if self.state_selection_pattern=="DAFS" or self.state_selection_pattern=="SAN_local" or self.state_selection_pattern=="SAN_global":
            latent_pi = self.mlp_extractor.forward_actor(features)
        elif self.state_selection_pattern == "DAFS_AC" or self.state_selection_pattern=="DAFS_AC_full_state":
            feature_weights_actor, group_weights_actor = self.ae_moudle_Actor(features)
            virtual_features_actor = features * feature_weights_actor
            latent_pi = self.mlp_extractor.forward_actor(virtual_features_actor)
        elif self.state_selection_pattern == "MADA" or self.state_selection_pattern=="MADAA":
            feature_weights_actor = []
            for selector in self.ae_moudle_Actor:
                f_w, g_w = selector(features)
                feature_weights_actor.append(f_w)
            virtual_features_actor = []
            for f_w in feature_weights_actor:
                virtual_features_actor.append(f_w * features)
            latent_pi = []
            for i, virtual_feature in enumerate(virtual_features_actor):
                latent = self.mlp_extractor.forward_actor_i(virtual_feature, i)
                latent_pi.append(latent)
        else:
            latent_pi = self.mlp_extractor.forward_actor(features)
        return self._get_action_dist_from_latent(latent_pi)
    "通过obs预测V(s)"
    def predict_values(self, obs: th.Tensor) -> th.Tensor:
        features = super().extract_features(obs,self.vf_features_extractor)
        '如果启动权重预测模块,则在predict的时候加上权重'
        if self.state_selection_pattern=="DAFS" or self.state_selection_pattern=="DAFS_AC" or self.state_selection_pattern=="DAFS_AC_full_state" or self.state_selection_pattern=="MADAA" or self.state_selection_pattern=="MADA":
            feature_weights,group_weights= self.ae_moudle(features)
            virtual_features = features * feature_weights
            latent_vf = self.mlp_extractor.forward_critic(virtual_features)
        elif self.state_selection_pattern=="SAN_local":
            local_group_weights, global_group_weights, final_local_weights, final_global_weights=self.san_moudle(features)
            virtual_features = features * final_local_weights
            latent_vf = self.mlp_extractor.forward_critic(virtual_features)
        elif self.state_selection_pattern=="SAN_global":
            local_group_weights, global_group_weights, final_local_weights, final_global_weights=self.san_moudle(features)
            virtual_features = features * final_global_weights
            latent_vf = self.mlp_extractor.forward_critic(virtual_features)
        else:
            latent_vf = self.mlp_extractor.forward_critic(features)
        return self.value_net(latent_vf)

    "给定一组obs和action,输出C网路的action的打分，在当前策略下的对数概率、当前策略分布的熵"
    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor) -> Tuple[th.Tensor, th.Tensor, Optional[th.Tensor]]:
        features = self.extract_features(obs)
        if self.state_selection_pattern=="DAFS":
            group_weights_actor=None
            feature_weights,group_weights_critic= self.ae_moudle(features)
            virtual_features = features * feature_weights
            if self.share_features_extractor:
                # Actor: 使用原始特征 (Real World)
                latent_pi = self.mlp_extractor.forward_actor(features)
                # Critic: 使用虚拟特征 (Virtual World)
                latent_vf = self.mlp_extractor.forward_critic(virtual_features)
            else:
                # 处理不共享特征处理器的情况
                pi_features, vf_features = features
                latent_pi = self.mlp_extractor.forward_actor(pi_features)
                # 对 Critic 特征应用 D-AFS
                vf_weights,group_weights= self.ae_module(vf_features)
                virtual_vf_features = vf_features * vf_weights
                latent_vf = self.mlp_extractor.forward_critic(virtual_vf_features)
        elif self.state_selection_pattern=="DAFS_AC" or self.state_selection_pattern=="DAFS_AC_full_state":
            if self.share_features_extractor:
                feature_weights_critic, group_weights_critic = self.ae_moudle(features)
                feature_weights_actor, group_weights_actor = self.ae_moudle_Actor(features)
                virtual_features_critic = features * feature_weights_critic
                virtual_features_actor = features * feature_weights_actor
                latent_pi = self.mlp_extractor.forward_actor(virtual_features_actor)
                latent_vf = self.mlp_extractor.forward_critic(virtual_features_critic)
            else:
                pi_features, vf_features = features
                feature_weights_critic, group_weights_critic = self.ae_moudle(pi_features)
                feature_weights_actor, group_weights_actor = self.ae_moudle_Actor(vf_features)
                virtual_features_critic = pi_features * feature_weights_critic
                virtual_features_actor = vf_features * feature_weights_actor
                latent_pi = self.mlp_extractor.forward_actor(virtual_features_actor)
                latent_vf = self.mlp_extractor.forward_critic(virtual_features_critic)
        elif self.state_selection_pattern=="SAN_local":
            group_weights_actor=None
            group_weights_critic, _, feature_weights,_ = self.san_moudle(features)
            virtual_features = features * feature_weights
            if self.share_features_extractor:
                latent_pi = self.mlp_extractor.forward_actor(features)
                latent_vf = self.mlp_extractor.forward_critic(virtual_features)
            else:
                pi_features, vf_features = features
                latent_pi = self.mlp_extractor.forward_actor(pi_features)
                vf_weights, group_weights = self.ae_moudle(vf_features)
                virtual_vf_features = vf_features * vf_weights
                latent_vf = self.mlp_extractor.forward_critic(virtual_vf_features)
        elif self.state_selection_pattern=="SAN_global":
            group_weights_actor=None
            _, group_weights_critic, _,feature_weights = self.san_moudle(features)
            virtual_features = features * feature_weights
            if self.share_features_extractor:
                latent_pi = self.mlp_extractor.forward_actor(features)
                latent_vf = self.mlp_extractor.forward_critic(virtual_features)
            else:
                pi_features, vf_features = features
                latent_pi = self.mlp_extractor.forward_actor(pi_features)
                vf_weights, group_weights = self.ae_moudle(vf_features)
                virtual_vf_features = vf_features * vf_weights
                latent_vf = self.mlp_extractor.forward_critic(virtual_vf_features)
        elif self.state_selection_pattern == "MADA" or self.state_selection_pattern == "MADAA":
            features = self.features_extractor(obs)
            feature_weights_critic, group_weights_critic = self.ae_moudle(features)
            feature_weights_actor = []
            group_weights_actor = []
            for selector in self.ae_moudle_Actor:
                f_w, g_w = selector(features)
                feature_weights_actor.append(f_w)
                group_weights_actor.append(g_w)
            virtual_features_critic = features * feature_weights_critic
            virtual_features_actor = []
            for f_w in feature_weights_actor:
                virtual_features_actor.append(f_w * features)
            latent_vf = self.mlp_extractor.forward_critic(virtual_features_critic)
            values = self.value_net(latent_vf)
            latent_pi = []
            for i, virtual_feature in enumerate(virtual_features_actor):
                # 调用新类中的 forward_actor_i，根据索引 i 使用对应的 MLP 提取器
                # i=0 对应 Steer 的网络，i=1 对应 Throttle 的网络
                latent = self.mlp_extractor.forward_actor_i(virtual_feature, i)
                latent_pi.append(latent)
        else:
            group_weights_critic=None
            group_weights_actor=None
            if self.share_features_extractor:
                latent_pi, latent_vf = self.mlp_extractor(features)
            else:
                pi_features, vf_features = features
                latent_pi = self.mlp_extractor.forward_actor(pi_features)
                latent_vf = self.mlp_extractor.forward_critic(vf_features)

        distribution = self._get_action_dist_from_latent(latent_pi)
        '这里和forward的区别在于动作需不需要采样'
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        entropy = distribution.entropy()
        return values, log_prob, entropy, group_weights_critic,group_weights_actor

    def reset_noise(self, n_envs: int = 1) -> None:
        assert isinstance(self.action_dist, StateDependentNoiseDistribution), "reset_noise() is only available when using gSDE"
        self.action_dist.sample_weights(self.log_std, batch_size=n_envs)

    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        return self.get_distribution(observation).get_actions(deterministic=deterministic)


class ActorCriticCnnPolicy(ActorCriticPolicy):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: Type[BaseFeaturesExtractor] = NatureCNN,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        seg_state_dict: Dict[str, int] = None,
        state_selection_pattern:str = None
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            ortho_init,
            use_sde,
            log_std_init,
            full_std,
            use_expln,
            squash_output,
            features_extractor_class,
            features_extractor_kwargs,
            share_features_extractor,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            seg_state_dict,
            state_selection_pattern
        )


class MultiInputActorCriticPolicy(ActorCriticPolicy):
    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: Type[BaseFeaturesExtractor] = CombinedExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        seg_state_dict: Dict[str, int] = None,
        state_selection_pattern:str = None
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            ortho_init,
            use_sde,
            log_std_init,
            full_std,
            use_expln,
            squash_output,
            features_extractor_class,
            features_extractor_kwargs,
            share_features_extractor,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            seg_state_dict,
            state_selection_pattern
        )

'用于DDPG/SAC/TD3的Critic，这里的Critic代表是Q(s,a)'
class ContinuousCritic(BaseModel):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        net_arch: List[int],
        features_extractor: BaseFeaturesExtractor,
        features_dim: int,
        activation_fn: Type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
        n_critics: int = 2,#通常是两个Q值取小
        share_features_extractor: bool = True,
    ):
        super().__init__(
            observation_space,
            action_space,
            features_extractor = features_extractor,
            normalize_images = normalize_images,
        )
        print("初始化了ContinousCritic作为Critic")
        "获取action_dim"
        action_dim = get_action_dim(self.action_space)
        self.share_features_extractor = share_features_extractor
        self.n_critics = n_critics
        self.q_networks = []
        for idx in range(n_critics):
            "Q(s,a)"
            q_net = create_mlp(features_dim + action_dim,1,net_arch,activation_fn)
            q_net = nn.Sequential(*q_net)
            self.add_module(f"qf{idx}",q_net)
            self.q_networks.append(q_net)
        self.last_weights=None

    '返回全部的Q值'
    def forward(self, obs: th.Tensor, actions: th.Tensor) -> Tuple[th.Tensor, ...]:
        with th.set_grad_enabled(not self.share_features_extractor):
            features = self.extract_features(obs, self.features_extractor)
        qvalue_input = th.cat([features, actions], dim=1)
        return tuple(q_net(qvalue_input) for q_net in self.q_networks)
    '只返回第一个的Q值'
    def q1_forward(self, obs: th.Tensor, actions: th.Tensor) -> th.Tensor:
        with th.no_grad():
            features = self.extract_features(obs, self.features_extractor)
        return self.q_networks[0](th.cat([features, actions], dim=1))

    def get_observation_feature(self, obs: th.Tensor) -> Tuple[th.Tensor, ...]:
        with th.set_grad_enabled(not self.share_features_extractor):
            features = self.extract_features(obs, self.features_extractor)
        return features

    def get_q_values(self,features: th.Tensor,actions: th.Tensor) -> Tuple[th.Tensor, ...]:
        qvalue_input = th.cat([features, actions], dim=1)
        return tuple(q_net(qvalue_input) for q_net in self.q_networks)
