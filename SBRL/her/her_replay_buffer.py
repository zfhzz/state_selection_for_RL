import copy
import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch as th
from gymnasium import spaces

from SBRL.common.buffer import DictReplayBuffer
from SBRL.her.goal_selecton_strategy import KEY_TO_GOAL_STRATEGY,GoalSelectionStrategy
from stable_baselines3.common.type_aliases import DictReplayBufferSamples, TensorDict
from stable_baselines3.common.vec_env import VecEnv, VecNormalize


'事后经验回放，HER运行智能体从失败的尝试当学习，通过将未达成的目标替换为实际达成的状态作为虚拟目标'
class HerReplayBuffer(DictReplayBuffer):
    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        env: VecEnv,
        device: Union[th.device, str] = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        n_sampled_goal: int = 4,
        goal_selection_strategy: Union[GoalSelectionStrategy, str] = "future",
        copy_info_dict: bool = False,
    ):
        super().__init__(
            buffer_size,
            observation_space,
            action_space,
            device=device,
            n_envs=n_envs,
            optimize_memory_usage=optimize_memory_usage,
            handle_timeout_termination=handle_timeout_termination,
        )

        self.env=env
        '是否采用深拷贝'
        self.copy_info_dict = copy_info_dict

        if isinstance(goal_selection_strategy,str):
            self.goal_selection_strategy = KEY_TO_GOAL_STRATEGY[goal_selection_strategy.lower()]
        else:
            self.goal_selection_strategy = goal_selection_strategy
        '确保策略是支持三种之一，future、final、episode'
        assert isinstance(
            self.goal_selection_strategy, GoalSelectionStrategy
        ), f"Invalid goal selection strategy, please use one of {list(GoalSelectionStrategy)}"
        '对于每一个真实的transition，需要生成多少个虚拟的样本'
        self.n_sampled_goal = n_sampled_goal
        '采用的时候有多少数据是虚拟的'
        self.her_ratio = 1 - (1.0/(self.n_sampled_goal+1))

        self.infos = np.array([[{} for _ in range(self.n_envs)] for _ in range(self.buffer_size)])
        '记录每条数据所属的Episode索引'
        self.ep_start = np.zeros((self.buffer_size, self.n_envs), dtype=np.int64)
        '记录每条Eposide数据所属的Eposide的总长度'
        self.ep_length = np.zeros((self.buffer_size, self.n_envs), dtype=np.int64)
        '记录当前正在采集的 Episode 的起始位置'
        self._current_ep_start = np.zeros(self.n_envs, dtype=np.int64)

    "获取除了self.env外的所有属性"
    def __getstate__(self) -> Dict[str,Any]:
        state = self.__dict__.copy()
        del state['env']
        return state

    def __setstate__(self, state:[str,Any])->None:
        self.__dict__.update(state)
        assert  'env' not in state
        self.env = None

    def set_env(self, env: VecEnv) -> None:
        if self.env is not None:
            raise ValueError("Trying to set env of already initialized environment.")
        self.env = env

    def add(
        self,
        obs: TensorDict,
        next_obs: TensorDict,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: List[Dict[str, Any]],
    ) -> None:
        for env_idx in range(self.n_envs):
            episode_start = self.ep_start[self.pos, env_idx]
            episode_length = self.ep_length[self.pos, env_idx]
            '如果写入的位置存在原来的episode信息，则将原来的episode信息清0'
            if episode_length > 0:
                episode_end = episode_start + episode_length
                episode_indices = np.arange(self.pos, episode_end) % self.buffer_size
                self.ep_length[episode_indices, env_idx] = 0
        
        self.ep_start[self.pos] = self._current_ep_start.copy()
        
        if self.copy_info_dict:
            self.infos[self.pos] = infos

        for env_idx in range(self.n_envs):
            '如果当前环境的env已经完成了一个和episode'
            if done[env_idx]:
                self._compute_episode_length(env_idx)
        super().add(obs,next_obs,action,reward,done,infos)

    '计算每个样本的长度'
    def _compute_episode_length(self, env_idx: int) -> None:
        episode_start = self._current_ep_start[env_idx]
        episode_end = self.pos

        if episode_end < episode_start:
            episode_end += self.buffer_size
        episode_indices = np.arange(episode_start, episode_end) % self.buffer_size
        self.ep_length[episode_indices, env_idx] = episode_end - episode_start
        self._current_ep_start[env_idx] = self.pos

    '采样'
    def sample(self, batch_size: int, env: Optional[VecNormalize] = None) -> DictReplayBufferSamples:
        '回合的长度大于0'
        is_valid = self.ep_length > 0
        if not np.any(is_valid):
            raise RuntimeError(
                "Unable to sample before the end of the first episode. We recommend choosing a value "
                "for learning_starts that is greater than the maximum number of timesteps in the environment."
            )
        "获取有效的索引"
        valid_indices = np.flatnonzero(is_valid)
        "从这些有效的索引当中随机抽取batch_size个"
        sampled_indices = np.random.choice(valid_indices, size=batch_size, replace=True)
        "将扁平的索引还原为二维 batch索引+环境索引"
        batch_indices, env_indices = np.unravel_index(sampled_indices, is_valid.shape)
        "计算有多少样本需要变为虚拟样本"
        nb_virtual = int(self.her_ratio * batch_size)
        '划分真实样本和虚拟样本的索引'
        virtual_batch_indices, real_batch_indices = np.split(batch_indices, [nb_virtual])
        virtual_env_indices, real_env_indices = np.split(env_indices, [nb_virtual])
        '获取真实数据和虚拟数据并进行拼接'
        real_data = self._get_real_samples(real_batch_indices, real_env_indices, env)
        virtual_data = self._get_virtual_samples(virtual_batch_indices, virtual_env_indices, env)
        observations = {
            key: th.cat((real_data.observations[key], virtual_data.observations[key]))
            for key in virtual_data.observations.keys()
        }
        actions = th.cat((real_data.actions, virtual_data.actions))
        next_observations = {
            key: th.cat((real_data.next_observations[key], virtual_data.next_observations[key]))
            for key in virtual_data.next_observations.keys()
        }
        dones = th.cat((real_data.dones, virtual_data.dones))
        rewards = th.cat((real_data.rewards, virtual_data.rewards))

        return DictReplayBufferSamples(
            observations=observations,
            actions=actions,
            next_observations=next_observations,
            dones=dones,
            rewards=rewards,
        )

    '根据batch索引和环境索引获取原始的真实数据'
    def _get_real_samples(
        self,
        batch_indices: np.ndarray,
        env_indices: np.ndarray,
        env: Optional[VecNormalize] = None,
    ) -> DictReplayBufferSamples:
        '取出obs和next_obs的原始数据并将其归一化'
        obs_ = self._normalize_obs({key: obs[batch_indices, env_indices, :] for key, obs in self.observations.items()}, env)
        next_obs_ = self._normalize_obs(
            {key: obs[batch_indices, env_indices, :] for key, obs in self.next_observations.items()}, env
        )
        '将其从numpy数组转化为tensor方便后续运算'
        observations = {key: self.to_torch(obs) for key, obs in obs_.items()}
        next_observations = {key: self.to_torch(obs) for key, obs in next_obs_.items()}
        return DictReplayBufferSamples(
            observations=observations,
            actions=self.to_torch(self.actions[batch_indices, env_indices]),
            next_observations=next_observations,
            dones=self.to_torch(
                self.dones[batch_indices, env_indices] * (1 - self.timeouts[batch_indices, env_indices])
            ).reshape(-1, 1),
            rewards=self.to_torch(self._normalize_reward(self.rewards[batch_indices, env_indices].reshape(-1, 1), env)),
        )

    '根据self.goal_stragety得到虚拟样本'
    def _get_virtual_samples(
        self,
        batch_indices: np.ndarray,
        env_indices: np.ndarray,
        env: Optional[VecNormalize] = None,
    ) -> DictReplayBufferSamples:
        # Get infos and obs
        obs = {key: obs[batch_indices, env_indices, :] for key, obs in self.observations.items()}
        next_obs = {key: obs[batch_indices, env_indices, :] for key, obs in self.next_observations.items()}
        if self.copy_info_dict:
            # The copy may cause a slow down
            infos = copy.deepcopy(self.infos[batch_indices, env_indices])
        else:
            infos = [{} for _ in range(len(batch_indices))]
        '更具策略获取虚拟目标'
        new_goals = self._sample_goals(batch_indices, env_indices)
        '将字典里的desired_goal强行替换为new_goal'
        obs["desired_goal"] = new_goals
        next_obs["desired_goal"] = new_goals
        '调用环境当中的compute_reward方法来计算reward'
        rewards = self.env.env_method(
            "compute_reward",
            next_obs["achieved_goal"],
            obs["desired_goal"],
            infos,
            indices=[0],
        )
        rewards = rewards[0].astype(np.float32)  # env_method returns a list containing one element
        "将obs归一化并转化为tensor"
        obs = self._normalize_obs(obs, env)
        next_obs = self._normalize_obs(next_obs, env)
        observations = {key: self.to_torch(obs) for key, obs in obs.items()}
        next_observations = {key: self.to_torch(obs) for key, obs in next_obs.items()}

        return DictReplayBufferSamples(
            observations=observations,
            actions=self.to_torch(self.actions[batch_indices, env_indices]),
            next_observations=next_observations,
            # Only use dones that are not due to timeouts
            # deactivated by default (timeouts is initialized as an array of False)
            dones=self.to_torch(
                self.dones[batch_indices, env_indices] * (1 - self.timeouts[batch_indices, env_indices])
            ).reshape(-1, 1),
            rewards=self.to_torch(self._normalize_reward(rewards.reshape(-1, 1), env)),
        )

    def _sample_goals(self, batch_indices: np.ndarray, env_indices: np.ndarray) -> np.ndarray:
        '取出每条数据对应的episode编号以及该episode的长度'
        batch_ep_start = self.ep_start[batch_indices, env_indices]
        batch_ep_length = self.ep_length[batch_indices, env_indices]

        '将最终停下来的state当作一开始需要达到的目标'
        if self.goal_selection_strategy == GoalSelectionStrategy.FINAL:
            transition_indices_in_episode = batch_ep_length - 1
        elif self.goal_selection_strategy == GoalSelectionStrategy.FUTURE:
            '计算当前步数在当前游戏里的是第几个step'
            '假设当前局是从100开始，抽到的是105，那么相对位置是5，长度是200，我们就从5，200之间随机生成一个随机步'
            current_indices_in_episode = (batch_indices - batch_ep_start) % self.buffer_size
            '在当前步和最后一步之间随机选择一个索引'
            transition_indices_in_episode = np.random.randint(current_indices_in_episode, batch_ep_length)
        elif self.goal_selection_strategy == GoalSelectionStrategy.EPISODE:
            '全局随机'
            transition_indices_in_episode = np.random.randint(0, batch_ep_length)
        else:
            raise ValueError(f"Strategy {self.goal_selection_strategy} for sampling goals not supported!")
        '还原位绝对坐标+添加next_observation'
        transition_indices = (transition_indices_in_episode + batch_ep_start) % self.buffer_size
        return self.next_observations["achieved_goal"][transition_indices, env_indices]

    '强制将那些没有结束的环境结束'
    def truncate_last_trajectory(self) -> None:
        '检查当前有任何一个环境的"当前回合起点不等于当前的写入位置"'
        if (self._current_ep_start != self.pos).any():
            warnings.warn(
                "The last trajectory in the replay buffer will be truncated.\n"
                "If you are in the same episode as when the replay buffer was saved,\n"
                "you should use `truncate_last_trajectory=False` to avoid that issue."
            )
            '找出所有不满足条件的回合起点'
            for env_idx in np.where(self._current_ep_start != self.pos)[0]:
                "强行结束该环境对应的前一个回合"
                self.dones[self.pos - 1, env_idx] = True
                self._compute_episode_length(env_idx)
                '如果开启了超时处理，则将当前环境标记位超时'
                if self.handle_timeout_termination:
                    self.timeouts[self.pos - 1, env_idx] = True  # not an actual timeout, but it allows bootstrapping