import gym
import torch
from gymnasium import Env, spaces
import numpy as np
import random
import time
from typing import Any, List, Tuple
from stable_baselines3 import DDPG,SAC,PPO,TD3
import math
import os
import sys
from torch.nn.utils import weight_norm
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch.nn as nn
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from environment.ESS import ESS

# 自定义电力市场环境
class ElectricityMarketEnv(Env):
    """
    日前市场环境：代理一次性提交第二天的24个功率申报。
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, df1, df2, df3, df4):
        super(ElectricityMarketEnv, self).__init__()

        # 边界条件：最大申报功率
        self.Pmaxda = 260  # 最大日前申报功率，单位：MW
        self.Pmaxrt = 260  # 最大实时申报功率

        # 需要做数据预处理，保证数据长度一样
        self.price_data = df1['total_lmp_da']  # 电价数据

        self.rtprice_data = df1['total_lmp_rt']

        self.demand_data = df2['prelim_load_avg_hourly']  # 市场需求数据

        self.generation_data = df3['1'] + df4['1']  # 发电厂历史功率数据



        assert len(self.price_data) == len(self.demand_data) == len(self.generation_data), "数据长度不一致！"

        # 观察空间：包括7天的电价数据、市场需求数据、发电功率数据
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(24 * 3,), dtype=np.float64)
        # self.observation_space = spaces.Box(low=0, high=np.inf, shape=(24 * 2,), dtype=np.float64)

        # 动作空间：日前市场为24小时的申报功率
        self.action_space = spaces.Box(low=0, high=1.0, shape=(24,), dtype=np.float64)

        # 初始化时间和步骤
        self.current_step = 0
        self.lenth = len(self.price_data)
        self.total_lenth = len(self.price_data)  # 数据总长度
        if self.total_lenth % 24 != 0:
            print('lenth wrong!')

        # 初始化总奖励
        self.total_reward = 0

    def seed(self, seed: Any = None) -> None:
        """设置随机种子"""
        if seed is None:
            seed = int(round(time.time() * 1000))
        random.seed(seed)

    def true_action(self, act):
        for i in range(24):
            act[i] = act[i] * self.Pmaxda
        return act

    def step(self, action):

        info = {}
        action = self.true_action(action)
        self.current_step += 24
        if self.current_step >= self.lenth:
            done = True
            reward = self.calculate_day_ahead_reward(action)
            self.total_reward += reward
            print('total reward:', self.total_reward)
            observation = self.get_observation(self.current_step)
            return observation, reward, done, False, info
        else:
            done = False
            reward = self.calculate_day_ahead_reward(action)
            self.total_reward += reward
            observation = self.get_observation(self.current_step)

        return observation, reward, done, False, info

    def predict_step(self, action):
        info = {}
        action = self.true_action(action)

        self.current_step += 24

        done = False
        reward = 0.0
        for i in range(24):
            if action[i] <= self.generation_data[i + self.current_step - 24]:
                reward += action[i] * self.price_data[i + self.current_step - 24] * 1  # 根据当日市场电价计算

            else:
                reward += action[i] * self.price_data[i + self.current_step - 24] * 1  # 根据当日市场电价计算
                reward -= (action[i] - self.generation_data[i + self.current_step - 24]) * self.rtprice_data[
                    i + self.current_step - 24] * 1.5  # 超过发电功率相当于在实时市场买电在日前卖+损耗
        observation = self.get_observation(self.current_step)
        print('profit: ', reward)
        print('----------------------------------------\n')
        print('da_price: ', self.price_data[self.current_step:self.current_step + 24].values)
        print('rt_price: ', self.rtprice_data[self.current_step:self.current_step + 24].values)
        print('generation: ', self.generation_data[self.current_step:self.current_step + 24].values)

        return observation, reward, done, False, info


    def calculate_day_ahead_reward(self, action):
        total_reward = 0.0
        c = 5000
        for i in range(24):
            reward = 0.0

            if action[i] <= self.generation_data[i + self.current_step - 24]:
                reward += action[i] * self.price_data[i + self.current_step - 24] * 1  # 根据当日市场电价计算
                reward += min(self.Pmaxrt, self.generation_data[i + self.current_step - 24] - action[i]) * \
                          self.rtprice_data[i + self.current_step - 24]
                reward -= max(self.generation_data[i + self.current_step - 24] - self.Pmaxrt - action[i], 0) * \
                          self.price_data[i + self.current_step - 24] * 6
            else:

                reward -= (action[i] - self.generation_data[i + self.current_step - 24]) * self.price_data[
                    i + self.current_step - 24] * 8  # 超过发电功率有5倍惩罚

            total_reward += reward / c



        return total_reward

    def calculate_day_ahead(self, action):
        total_reward = 0.0
        c = 5000
        for i in range(24):
            reward = 0.0

            if action[i] <= self.generation_data[i + self.current_step - 24]:
                reward += action[i] * self.price_data[i + self.current_step - 24] * 1  # 根据当日市场电价计算
                reward += min(self.Pmaxrt, self.generation_data[i + self.current_step - 24] - action[i]) * \
                          self.rtprice_data[i + self.current_step - 24]
                reward -= max(self.generation_data[i + self.current_step - 24] - self.Pmaxrt - action[i], 0) * \
                          self.price_data[i + self.current_step - 24] * 6
            else:

                reward -= (action[i] - self.generation_data[i + self.current_step - 24]) * self.price_data[
                    i + self.current_step - 24] * 4 # 超过发电功率有5倍惩罚

            total_reward += reward / c

        return total_reward

    def get_observation(self, t):

        price = self.price_data[t - 24:t].to_numpy() / np.max(self.price_data)
        rtprice = self.rtprice_data[t - 24:t].to_numpy() / np.max(self.rtprice_data)
        generation = self.generation_data[t - 24:t].to_numpy() / self.Pmaxda
        observation = np.concatenate([price, rtprice, generation])

        return observation



    def reset(self, seed=0):
        """
        重置环境状态
        """
        self.total_reward = 0
        self.seed()
        self.current_step = random.choice(range(7, int(self.total_lenth / 24 - 60))) * 24  # 随机从24的倍数开始
        self.lenth = self.current_step + 60 * 24
        return self.get_observation(self.current_step), {}

    def predict_reset(self, current, seed=0):  # 测试时current应传入168
        """
        重置环境状态
        """
        self.total_reward = 0
        self.seed()
        self.current_step = current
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

class RealTimeElectricityMarketEnv_new(Env):
    """
    实时市场环境：代理每小时一次性提交下一小时的功率申报。
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, df1, df2, df3, df4):
        super(RealTimeElectricityMarketEnv_new, self).__init__()

        # 边界条件：最大申报功率
        self.Pmax = 260  # 最大申报功率，单位：MW

        # 需要做数据预处理，保证数据长度一样
        self.price_data = df1['total_lmp_rt']  # 电价数据

        self.daprice_data = df1['total_lmp_da']

        self.demand_data = df2['prelim_load_avg_hourly']  # 市场需求数据

        self.generation_data = df3['1'] + df4['1']  # 发电厂历史功率数据

        assert len(self.price_data) == len(self.demand_data) == len(self.generation_data), "数据长度不一致！"

        # 观察空间：包括24小时的电价数据、市场需求数据、发电功率数据
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(6,),
                                            dtype=np.float64)  # 状态为下一时刻电价，下一时刻剩余产量，bess状态，bess额定功率

        # 动作空间：实时市场为1小时的申报功率
        self.action_space = spaces.Box(low=0, high=1, shape=(1,), dtype=np.float64)

        # 初始化时间和步骤
        self.current_step = 0
        self.lenth = len(self.price_data)
        self.total_lenth = len(self.price_data)  # 数据总长度
        # 初始化总奖励
        self.total_reward = 0
        self.env = ElectricityMarketEnv(df1, df2, df3, df4)
        self.da_model = TD3.load("sac_DA_market3_TD3", env=self.env, device="cuda")
        self.bess = ESS()
        self.da_record = []
        self.rt_24price = []
        self.average_rtprice = 0
        self.waste_generation=0
        self.penalty_bid=0
        self.day = 0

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
        action = self.true_action(action)
        self.current_step += 1
        if self.current_step % 24 == 0:
            self.da_action()
            self.day = self.current_step

        if self.current_step >= self.lenth:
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

    def true_action(self, action):
        return action * self.Pmax

    def predict_step(self, action):
        """
        执行一步操作，代理每小时报出下一个小时的功率申报
        """
        action = self.true_action(action)
        info = {}
        ac = action + self.da_record[self.current_step - self.day]
        self.current_step += 1
        if self.current_step % 24 == 0:
            self.da_action()
            print('DA_action:', self.da_record)
            self.day = self.current_step
            da_profit = self.da_reward()
            print('da_profit: ', da_profit)
            self.total_reward += da_profit

        done = False
        reward = self.true_reward(action)
        print('rt_profit: ', reward)
        print('waste_generation: ', self.waste_generation)
        print('penalty_bid: ', self.penalty_bid)
        self.total_reward += reward
        observation = self.get_observation(self.current_step)
        print('total_profit: ', self.total_reward)
        print('----------------------------------------\n')
        print('obs: ', observation)
        print('da_price: ', self.daprice_data[self.current_step])
        print('rt_price: ', self.price_data[self.current_step])
        print('generation: ', self.generation_data[self.current_step])
        print('da_action: ', self.da_record[self.current_step - self.day])

        return observation, reward, done, False, info,ac

    def predict_s(self, action):
        """
        执行一步操作，代理每小时报出下一个小时的功率申报
        """
        action = self.true_action(action)
        info = {}
        self.current_step += 1
        reward = self.true_reward(action)
        self.day_profit += reward
        dp = self.day_profit
        if self.current_step % 24 == 0:
            self.day_profit = 0
            self.waste_generation = 0
            self.penalty_bid = 0
            self.da_action()
            print('DA_action:', self.da_record)
            self.day = self.current_step
            self.day_profit = self.da_reward()
            print('da_profit: ', self.day_profit)
            self.total_reward += self.day_profit

        done = False

        print('rt_profit: ', reward)
        print('waste_generation: ', self.waste_generation)
        print('penalty_bid: ', self.penalty_bid)
        self.total_reward += reward
        observation = self.get_observation(self.current_step)
        print('total_profit: ', self.total_reward)
        print('----------------------------------------\n')
        print('obs: ', observation)
        print('da_price: ', self.daprice_data[self.current_step])
        print('rt_price: ', self.price_data[self.current_step])
        print('generation: ', self.generation_data[self.current_step])
        print('da_action: ', self.da_record[self.current_step - self.day])

        return observation, reward, done, False, info, dp

    def da_reward(self):
        reward = 0.0
        for i in range(24):
            if self.da_record[i] <= self.generation_data[self.current_step + i]:
                reward += self.da_record[i] * self.daprice_data[self.current_step + i]
            else:
                reward += self.generation_data[self.current_step + i] * self.daprice_data[self.current_step + i]
                # reward-=(self.da_record[i]-self.generation_data[self.current_step+i])*self.price_data[self.current_step+i]*1.5-(self.da_record[i]-self.generation_data[self.current_step+i])*self.daprice_data[self.current_step+i]
        reward = float(reward)
        return reward

    def true_reward(self, action):
        reward = 0.0
        i = self.current_step  # 当前时刻对应的是下一小时
        if action <= self.generation_data[i - 1] - self.da_record[i - 1 - self.day]:
            reward += action * self.price_data[i - 1] * 1  # 根据当日市场电价计算
            need_charge = self.generation_data[i - 1] - self.da_record[i - 1 - self.day] - action
            if need_charge <= self.bess.can_charge():
                reward -= need_charge * (1 - math.exp(-need_charge / self.bess.max_charge_power))  # BESS退化成本
                self.bess.charge(need_charge, self.price_data[i - 1])
            else:
                self.waste_generation += need_charge - self.bess.can_charge()
                reward -= self.bess.can_charge() * (
                        1 - math.exp(-self.bess.can_charge() / self.bess.max_charge_power))  # BESS退化成本
                self.bess.charge(self.bess.can_charge(), self.price_data[i - 1])
        else:
            if self.da_record[i - 1 - self.day] < self.generation_data[i - 1]:
                reward += (self.generation_data[i - 1] - self.da_record[i - 1 - self.day]) * self.price_data[
                    i - 1] * 1  # 根据当日市场电价计算
            need_discharge = action - (self.generation_data[i - 1] - self.da_record[i - 1 - self.day])
            if need_discharge <= self.bess.can_discharge():
                reward += need_discharge * self.price_data[i - 1] * 1
                reward -= need_discharge * (1 - math.exp(-need_discharge / self.bess.max_charge_power))  # BESS退化成本
                self.bess.discharge(need_discharge, self.price_data[i - 1])
            else:
                self.penalty_bid += need_discharge - self.bess.can_discharge()
                reward += self.bess.can_discharge() * self.price_data[i - 1] * 1
                reward -= self.bess.can_discharge() * (
                        1 - math.exp(-self.bess.can_discharge() / self.bess.max_charge_power))  # BESS退化成本
                self.bess.discharge(self.bess.can_discharge(), self.price_data[i - 1])
                reward -= (need_discharge - self.bess.can_discharge()) * self.price_data[i - 1] * 0.5
        reward = float(reward)
        return reward

    def da_action(self):
        self.da_record = []
        self.rt_24price = []
        obs, _ = self.env.predict_reset(current=self.current_step)
        self.rt_24price = obs[24:48].tolist()
        action, _states = self.da_model.predict(obs, deterministic=True)

        for i in range(24):
            action[i] = action[i] * self.Pmax

        self.da_record = action.tolist()

    def calculate_real_time_reward(self, action):
        reward = 0.0
        c=2000

        i = self.current_step  # 当前时刻对应的是下一小时
        if action <= self.generation_data[i - 1] - self.da_record[i - 1 - self.day]:
            need_charge = self.generation_data[i - 1] - self.da_record[i - 1 - self.day] - action
            if need_charge > self.bess.can_charge():
                reward -= (need_charge-self.bess.can_charge())*self.price_data[i - 1]*1.5
            self.bess.charge(need_charge, self.price_data[i - 1])
            reward -= min(need_charge, self.bess.can_charge()) * (1 - math.exp(
                    -min(need_charge, self.bess.can_charge()) / self.bess.max_charge_power))  # BESS退化成本
            reward += action * self.price_data[i - 1] - (self.average_rtprice-self.price_data[i - 1])*action - (self.price_data[i - 1]-self.bess.average_price())*min(need_charge, self.bess.can_charge())
        else:
            need_discharge = action - (self.generation_data[i - 1] - self.da_record[i - 1 - self.day])
            if need_discharge > self.bess.can_discharge():
                reward -= (need_discharge-self.bess.can_discharge())*self.price_data[i - 1]
            reward -= min(need_discharge, self.bess.can_discharge()) * (1 - math.exp(
                -min(need_discharge, self.bess.can_discharge()) / self.bess.max_discharge_power))  # BESS退化成本
            self.bess.discharge(need_discharge, self.price_data[i - 1])
            reward += (self.generation_data[i - 1] - self.da_record[i - 1 - self.day]) * self.price_data[i - 1] - (self.generation_data[i - 1] - self.da_record[i - 1 - self.day])*(
                    self.average_rtprice-self.price_data[i - 1]) + self.price_data[i - 1]*min(need_discharge, self.bess.can_discharge())


        reward = float(reward)
        reward = reward/c
        return reward


    def get_observation(self, t):
        """
        获取当前时刻的观察数据：过去24小时的电价、市场需求、发电功率
        """
        outo = []

        outo.append((self.generation_data[t - 1]- self.da_record[t - 1 - self.day])/np.max(self.generation_data))
        outo.append(self.price_data[t - 1]/np.max(self.price_data))
        out = np.array(outo)
        h = t - self.day
        if h == 23:
            self.average_rtprice = sum(self.rt_24price) / 24
        else:
            self.average_rtprice = sum(self.rt_24price[h + 1:24]) / (23 - h)
        out = np.append(out, self.average_rtprice/np.max(self.price_data))
        out = np.append(out, self.bess.average_price()/np.max(self.price_data))
        out = np.append(out, (self.bess.current_energy - self.bess.min_energy)/90)
        observation = np.append(out, (self.bess.max_energy - self.bess.current_energy)/90)

        observation = np.maximum(observation, 0)
        return observation

    def reset(self, seed=0):
        """
        重置环境状态
        """
        self.total_reward = 0
        self.seed()
        self.current_step = random.choice(range(7, int(self.total_lenth / 24 - 30))) * 24  # 随机从24的倍数开始
        self.da_action()
        self.day = self.current_step
        self.lenth = self.current_step + 30 * 24
        return self.get_observation(self.current_step), {}

    def predict_reset(self, seed=0):
        """
        重置环境状态
        """
        self.waste_generation = 0
        self.penalty_bid = 0
        self.total_reward = 0
        self.seed()
        self.current_step = 168
        self.da_action()
        print('DA_action:', self.da_record)
        self.day = self.current_step
        self.day_profit = self.da_reward()
        print('da_profit: ', self.day_profit)
        self.total_reward += self.day_profit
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