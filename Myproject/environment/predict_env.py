import gym
import torch
from gymnasium import Env, spaces
import numpy as np
import random
import time
from typing import Any, List, Tuple
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from environment.predictor import DLinear

# 自定义电力市场环境
class PElectricityMarketEnv(Env):
    """
    日前市场环境：代理一次性提交第二天的24个功率申报。
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self,df1,df2,df3,df4):
        super(PElectricityMarketEnv, self).__init__()

        # 边界条件：最大申报功率
        self.Pmax = 100  # 最大申报功率，单位：MW

        # 需要做数据预处理，保证数据长度一样
        self.price_data = df1['system_energy_price_da'] # 电价数据
        self.price_data=self.price_data[:3625]
        self.demand_data = df2['prelim_load_avg_hourly']  # 市场需求数据
        self.demand_data=self.demand_data[:3625]
        self.generation_data = df3['1'] + df4['1'] # 发电厂历史功率数据
        self.generation_data = self.generation_data[:3625]
        self.model=DLinear()
        self.model = self.model.to(torch.float32)
        self.model.load_state_dict(torch.load('E:\github\Myproject\environment\DLinear_da.pth'))

        assert len(self.price_data) == len(self.demand_data) == len(self.generation_data), "数据长度不一致！"


        # 观察空间：包括7天的电价数据、市场需求数据、发电功率数据
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(24 * 3,), dtype=np.float64)

        # 动作空间：日前市场为24小时的申报功率
        self.action_space = spaces.Box(low=0, high=self.Pmax, shape=(24,), dtype=np.float64)

        # 初始化时间和步骤
        self.current_step = 0
        self.lenth=len(self.price_data) #数据总长度
        if self.lenth % 24 !=0:
            print('lenth wrong!')

        #初始化总奖励
        self.total_reward=0


    def seed(self, seed: Any = None) -> None:
        """设置随机种子"""
        if seed is None:
            seed = int(round(time.time() * 1000))
        random.seed(seed)

    def step(self, action):
        info={}
        self.current_step+=24
        if self.current_step >= self.lenth-1:
            done=True
            reward=self.calculate_day_ahead_reward(action)
            self.total_reward+=reward
            print('total reward:',self.total_reward)
            observation=self.get_observation(self.current_step)
            return observation,reward,done,False,info
        else:
            done=False
            reward=self.calculate_day_ahead_reward(action)
            self.total_reward+=reward
            observation=self.get_observation(self.current_step)


        return observation, reward, done, False, info

    def calculate_day_ahead_reward(self, action):
        """
        计算日前市场的奖励
        奖励可以基于申报功率和市场需求的匹配情况来计算
        """
        reward = 0.0
        for i in range(24):
            if action[i]<=self.generation_data[i+self.current_step-24]:
                reward += action[i] * self.price_data[i+self.current_step-24] * 1 # 根据当日市场电价计算
            else:
                reward-=(action[i]-self.generation_data[i+self.current_step-24])* self.price_data[i+self.current_step-24] * 10 # 超过发电功率有10倍惩罚
        return reward

    def get_observation(self, t):
        """
        获取当前时刻的观察数据：7天的电价、市场需求、发电功率
        """
        numbers = np.concatenate(
            [self.price_data[t - 168:t].to_numpy().reshape(-1, 1),
             self.demand_data[t - 168:t].to_numpy().reshape(-1, 1),
             self.generation_data[t - 168:t].to_numpy().reshape(-1, 1)], axis=1
        )

        numbers = torch.tensor(numbers, dtype=torch.float32)

        self.model.eval()
        out = self.model(numbers.unsqueeze(0)).squeeze(0).detach().numpy()

        # **检查是否存在 NaN 或 Inf**
        if np.isnan(out).any() or np.isinf(out).any():
            print("WARNING: NaN or Inf detected in model output, replacing with 0.")
            out = np.nan_to_num(out, nan=0.0, posinf=1e3, neginf=0)

        observation = out.flatten(order='F')

        # **确保 observation 没有负值**
        observation = np.maximum(observation, 0)

        # **检查 observation 是否仍然包含 NaN**
        if np.isnan(observation).any():
            print("WARNING: NaN detected in final observation, replacing with 0.")
            observation = np.nan_to_num(observation, nan=0.0)

        return observation

    def reset(self,seed=0):
        """
        重置环境状态
        """
        self.total_reward=0
        self.seed()
        self.current_step = random.choice(range(7,int(self.lenth /24 * 0.5)))*24 #随机从24的倍数开始
        return self.get_observation(self.current_step),{}

    def render(self, mode="human", close=False):
        """
        渲染环境（可选实现）
        """
        pass

    def close(self):
        """
        清理资源
        """
        pass


    # 自定义实时市场环境
class RealTimeElectricityMarketEnv(Env):
    """
    实时市场环境：代理每小时一次性提交下一小时的功率申报。
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, df1, df2, df3, df4):
        super(RealTimeElectricityMarketEnv, self).__init__()

        # 边界条件：最大申报功率
        self.Pmax = 100  # 最大申报功率，单位：MW

        # 需要做数据预处理，保证数据长度一样
        self.price_data = df1['system_energy_price_rt']  # 电价数据
        self.price_data = self.price_data[:3625]
        self.demand_data = df2['prelim_load_avg_hourly']  # 市场需求数据
        self.demand_data = self.demand_data[:3625]
        self.generation_data = df3['1'] + df4['1']  # 发电厂历史功率数据
        self.generation_data=self.generation_data[:3625]
        assert len(self.price_data) == len(self.demand_data) == len(self.generation_data), "数据长度不一致！"

        # 观察空间：包括24小时的电价数据、市场需求数据、发电功率数据
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(168 * 3,), dtype=np.float64)

        # 动作空间：实时市场为1小时的申报功率
        self.action_space = spaces.Box(low=0, high=self.Pmax, shape=(1,), dtype=np.float64)

        # 初始化时间和步骤
        self.current_step = 0
        self.lenth = len(self.price_data)  # 数据总长度
        # 初始化总奖励
        self.total_reward = 0

    def seed(self, seed: Any = None) -> None:
        """设置随机种子"""
        if seed is None:
            seed = int(round(time.time() * 1000))
        random.seed(seed)

    def step(self, action):
        """
        执行一步操作，代理每小时报出下一个小时的功率申报
        """
        info = {}
        self.current_step += 1
        if self.current_step >= self.lenth - 1:
            done = True
            reward = self.calculate_real_time_reward(action)
            self.total_reward += reward
            print('total reward:', self.total_reward)
            observation = self.get_observation(self.current_step)
            return observation, reward, done, False, info
        else:
            done = False
            reward = self.calculate_real_time_reward(action)
            self.total_reward += reward
            observation = self.get_observation(self.current_step)

        return observation, reward, done, False, info

    def calculate_real_time_reward(self, action):
        """
        计算实时市场的奖励
        奖励可以基于申报功率和市场需求的匹配情况来计算
        """
        reward = 0.0
        # 由于是实时市场，每次申报的功率是下一小时的功率
        i = self.current_step  # 当前时刻对应的是下一小时
        if action[0] <= self.generation_data[i]:
            reward += action[0] * self.price_data[i] * 1  # 根据当日市场电价计算
        else:
            reward -= (action[0] - self.generation_data[i]) * self.price_data[i] * 10  # 超过发电功率有惩罚
        return reward

    def get_observation(self, t):
        """
        获取当前时刻的观察数据：过去24小时的电价、市场需求、发电功率
        """
        observation = np.concatenate(
            [self.price_data[t - 168:t], self.demand_data[t - 168:t], self.generation_data[t - 168:t]], axis=0
        )
        return observation

    def reset(self, seed=0):
        """
        重置环境状态
        """
        self.total_reward = 0
        self.seed()
        self.current_step = random.choice(range(7, int(self.lenth / 24 * 0.5))) * 24  # 随机从24的倍数开始
        return self.get_observation(self.current_step), {}

    def render(self, mode="human", close=False):
        """
        渲染环境（可选实现）
        """
        pass

    def close(self):
        """
        清理资源
        """
        pass