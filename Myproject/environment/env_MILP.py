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
from environment.predictor import DLinear,ResidualDLinear,LSTM,IndependentLSTM
from environment.ESS import ESS
import pulp
import numpy as np


def optimize_da_with_rt_sell(price_da: np.ndarray,
                             price_rt: np.ndarray,
                             generation: np.ndarray,
                             Pmax_da: float = 260,
                             Pmax_rt: float = 260,
                             penalty: float = 6,
                             solver: pulp.LpSolver = None):
    """
    日前报量 + 富余电量在 RT 市场卖出（缺口按日前电价 × penalty 惩罚）

    参数
    ----
    price_da   : np.ndarray(24,)   24h 日前电价
    price_rt   : np.ndarray(24,)   24h 实时电价
    generation : np.ndarray(24,)   24h 可用发电功率预测
    Pmax_da    : float             日前单时段最大报量
    Pmax_rt    : float             RT 单时段最大卖电量
    penalty    : float             缺口惩罚系数 (≥0)
    solver     : pulp.LpSolver     求解器，默认 CBC

    返回
    ----
    bids   : np.ndarray(24,)       最优日提前报量
    detail : dict                  surplus / deficit / rt_sell / objective
    """
    assert len(price_da) == len(price_rt) == len(generation) == 24, "必须 24 个时段"
    if solver is None:
        solver = pulp.PULP_CBC_CMD(msg=False)

    # ---------- 创建模型 ----------
    model = pulp.LpProblem('DA_Bid_with_RT_Sell', pulp.LpMaximize)

    # ---------- 变量 ----------
    b = pulp.LpVariable.dicts('bid',     range(24), 0, Pmax_da)   # 日前报量
    s = pulp.LpVariable.dicts('surplus', range(24), lowBound=0)   # 盈余
    d = pulp.LpVariable.dicts('deficit', range(24), lowBound=0)   # 缺口
    r = pulp.LpVariable.dicts('rtSell',  range(24), 0, Pmax_rt)   # RT 卖电

    # ---------- 约束 ----------
    for i in range(24):
        model += generation[i] - b[i] == s[i] - d[i]   # 盈余/缺口平衡
        model += r[i] <= s[i]                         # 卖电 ≤ 盈余

    # ---------- 目标函数 ----------
    model += pulp.lpSum(
        price_da[i] * b[i]               # 日前收入
      + price_rt[i] * r[i]               # RT 卖电收入
      - penalty   * price_rt[i] * d[i]   # 缺口罚金
      for i in range(24)
    )

    # ---------- 求解 ----------
    model.solve(solver)

    bids = np.array([b[i].varValue for i in range(24)])
    detail = {
        'surplus'  : np.array([s[i].varValue for i in range(24)]),
        'deficit'  : np.array([d[i].varValue for i in range(24)]),
        'rt_sell'  : np.array([r[i].varValue for i in range(24)]),
        'objective': pulp.value(model.objective)
    }
    return bids, detail

'''
# ===== 简单测试 =====
if __name__ == "__main__":
    np.random.seed(0)
    price_da   = np.random.uniform(20, 80, 24)       # 假设的日前电价
    price_rt   = np.random.uniform(15, 90, 24)       # 假设的实时电价
    generation = np.random.uniform(100, 260, 24)     # 假设的功率预测
    print(price_da)
    print('price_rt',price_rt)
    print('generation',generation)
    bids, info = optimize_da_with_rt_sell(price_da, price_rt, generation)
    print("Optimal bids (MW):", np.round(bids, 2))
'''

class MILPRTMarket(Env):
    """
    实时市场环境：代理每小时一次性提交下一小时的功率申报。
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, df1, df2, df3, df4):
        super(MILPRTMarket, self).__init__()

        # 边界条件：最大申报功率
        self.Pmax = 260  # 最大申报功率，单位：MW

        # 需要做数据预处理，保证数据长度一样
        self.price_data = df1['total_lmp_rt']  # 电价数据

        self.daprice_data = df1['total_lmp_da']

        self.demand_data = df2['prelim_load_avg_hourly']  # 市场需求数据

        self.generation_data = df3['1'] + df4['1']  # 发电厂历史功率数据

        assert len(self.price_data) == len(self.demand_data) == len(self.generation_data), "数据长度不一致！"

        # 观察空间：包括24小时的电价数据、市场需求数据、发电功率数据
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(6,), dtype=np.float64) # 状态为下一时刻电价，下一时刻剩余产量，bess状态，bess额定功率

        # 动作空间：实时市场为1小时的申报功率
        self.action_space = spaces.Box(low=0, high=1, shape=(1,), dtype=np.float64)

        # 初始化时间和步骤
        self.current_step = 0
        self.lenth = len(self.price_data)
        self.total_lenth = len(self.price_data)  # 数据总长度
        # 初始化总奖励
        self.total_reward = 0
        self.da_pred = ResidualDLinear()
        self.da_pred = self.da_pred.to(torch.float32)
        self.da_pred.load_state_dict(torch.load('E:/github/Myproject/environment/best_dlinear4.pth'))
        self.bess=ESS()
        self.model=IndependentLSTM()
        self.model = self.model.to(torch.float32)
        self.model.load_state_dict(torch.load('E:/github/Myproject/environment/best_lstm4.pth'))
        self.da_record=[]
        self.rt_24price=[]
        self.waste_generation=0
        self.penalty_bid=0
        self.average_rtprice=0
        self.day_profit=0
        self.day=0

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
        action=self.true_action(action)
        self.current_step += 1
        if self.current_step % 24==0:
            self.da_action()
            self.day=self.current_step

        if self.current_step >= self.lenth :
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

    def true_action(self,action):
        return action*self.Pmax

    def predict_step(self, action):
        """
        执行一步操作，代理每小时报出下一个小时的功率申报
        """
        action=self.true_action(action)
        info = {}
        ac=action + self.da_record[self.current_step-self.day]
        self.current_step += 1
        if self.current_step % 24==0:
            self.da_action()
            print('DA_action:',self.da_record)
            self.day=self.current_step
            da_profit=self.da_reward()
            print('da_profit: ',da_profit)
            self.total_reward+=da_profit


        done = False
        reward = self.true_reward(action)
        print('rt_profit: ',reward)
        print('waste_generation: ',self.waste_generation)
        print('penalty_bid: ',self.penalty_bid)
        self.total_reward += reward
        observation = self.get_observation(self.current_step)
        print('total_profit: ',self.total_reward)
        print('----------------------------------------\n')
        print('obs: ',observation)
        print('da_price: ',self.daprice_data[self.current_step])
        print('rt_price: ',self.price_data[self.current_step])
        print('generation: ',self.generation_data[self.current_step])
        print('da_action: ',self.da_record[self.current_step-self.day])

        return observation, reward, done, False, info,ac

    def predict_s(self, action):
        """
        执行一步操作，代理每小时报出下一个小时的功率申报
        """
        action=self.true_action(action)
        info = {}
        self.current_step += 1
        reward = self.true_reward(action)
        self.day_profit += reward
        dp=self.day_profit
        wg=self.waste_generation
        pd=self.penalty_bid
        if self.current_step % 24==0:
            self.day_profit=0
            self.waste_generation=0
            self.penalty_bid=0
            self.da_action()
            print('DA_action:',self.da_record)
            self.day=self.current_step
            self.day_profit=self.da_reward()
            print('da_profit: ',self.day_profit)
            self.total_reward+=self.day_profit


        done = False

        print('rt_profit: ',reward)
        print('waste_generation: ',self.waste_generation)
        print('penalty_bid: ',self.penalty_bid)
        self.total_reward += reward
        observation = self.get_observation(self.current_step)
        print('total_profit: ',self.total_reward)
        print('----------------------------------------\n')
        print('obs: ',observation)
        print('da_price: ',self.daprice_data[self.current_step])
        print('rt_price: ',self.price_data[self.current_step])
        print('generation: ',self.generation_data[self.current_step])
        print('da_action: ',self.da_record[self.current_step-self.day])

        return observation, reward, done, False, info,wg,pd

    def da_reward(self):
        reward=0.0
        for i in range(24):
            if self.da_record[i] <= self.generation_data[self.current_step+i]:
                reward+=self.da_record[i]*self.daprice_data[self.current_step+i]
            else:
                reward+=self.generation_data[self.current_step+i]*self.daprice_data[self.current_step+i]
                #reward-=(self.da_record[i]-self.generation_data[self.current_step+i])*self.price_data[self.current_step+i]*1.5-(self.da_record[i]-self.generation_data[self.current_step+i])*self.daprice_data[self.current_step+i]
        reward = float(reward)
        return reward

    def true_reward(self,action):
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
                reward -= self.bess.can_charge() * (1 - math.exp(-self.bess.can_charge() / self.bess.max_charge_power))  # BESS退化成本
                self.bess.charge(self.bess.can_charge(), self.price_data[i - 1])
        else:
            if self.da_record[i - 1 - self.day] < self.generation_data[i - 1]:
                reward += (self.generation_data[i - 1] - self.da_record[i - 1 - self.day]) * self.price_data[i - 1] * 1  # 根据当日市场电价计算
            need_discharge=action-(self.generation_data[i - 1] - self.da_record[i - 1 - self.day])
            if need_discharge <= self.bess.can_discharge():
                reward += need_discharge*self.price_data[i - 1] * 1
                reward -= need_discharge * (1 - math.exp(-need_discharge / self.bess.max_charge_power))  # BESS退化成本
                self.bess.discharge(need_discharge, self.price_data[i - 1])
            else:
                self.penalty_bid += need_discharge - self.bess.can_discharge()
                reward += self.bess.can_discharge() * self.price_data[i - 1] * 1
                reward -= self.bess.can_discharge() * (1 - math.exp(-self.bess.can_discharge() / self.bess.max_charge_power))  # BESS退化成本
                self.bess.discharge(self.bess.can_discharge(), self.price_data[i - 1])
                reward -= (need_discharge - self.bess.can_discharge()) * self.price_data[i - 1] * 0.5
        reward=float(reward)
        return reward

    def pred(self,t):
        numbers = np.concatenate(
            [self.daprice_data[t - 168:t].to_numpy().reshape(-1, 1),
             self.price_data[t - 168:t].to_numpy().reshape(-1, 1),
             self.generation_data[t - 168:t].to_numpy().reshape(-1, 1)], axis=1
        )
        numbers = torch.tensor(numbers, dtype=torch.float32)

        self.da_pred.eval()
        out = self.da_pred(numbers.unsqueeze(0)).squeeze(0).detach().numpy()
        if np.isnan(out).any() or np.isinf(out).any():
            print("WARNING: NaN or Inf detected in model output, replacing with 0.")
            out = np.nan_to_num(out, nan=0.0, posinf=1e3, neginf=0)



        # **确保 observation 没有负值**
        observation = np.maximum(out, 0)

        # **检查 observation 是否仍然包含 NaN**
        if np.isnan(observation).any():
            print("WARNING: NaN detected in final observation, replacing with 0.")
            observation = np.nan_to_num(observation, nan=0.0)

        return observation

    def da_action(self):
        self.da_record=[]
        self.rt_24price=[]
        obs=self.pred(self.current_step)
        obs=obs.flatten(order='F')
        self.rt_24price=obs[24:48].tolist()
        action,info=optimize_da_with_rt_sell(obs[:24], obs[24:48], obs[48:])
        self.da_record=action.tolist()

    def calculate_real_time_reward(self, action):
        """
        计算实时市场的奖励
        奖励可以基于申报功率和市场需求的匹配情况来计算
        """
        reward = 0.0
        c = 2000

        i = self.current_step  # 当前时刻对应的是下一小时
        if action <= self.generation_data[i-1]-self.da_record[i-1-self.day]:
            reward += action * self.price_data[i-1] * 1  # 根据当日市场电价计算

            need_charge = self.generation_data[i-1]-self.da_record[i-1-self.day] - action
            if self.generation_data[i-1] - self.da_record[i-1-self.day] >= self.Pmax:
                if need_charge >= self.bess.can_charge():
                    reward -= (self.Pmax-action)*self.price_data[i-1]*2  # 如果不能继续充电，优先把电投完，惩罚系数为2
                reward -= min(need_charge,self.bess.can_charge()) * (1 - math.exp(-min(need_charge,self.bess.can_charge()) / self.bess.max_charge_power))  # BESS退化成本
                self.bess.charge(need_charge,self.price_data[i-1])
            else:
                if need_charge <= self.bess.can_charge():
                    reward += need_charge*(self.average_rtprice-self.price_data[i-1])*1  # 对未来电价和现在电价的判断

                    if self.price_data[i-1] <= self.bess.average_price():
                        reward += need_charge*(self.bess.average_price()-self.price_data[i-1])*2  # 鼓励充电，鼓励系数为2
                    else:
                        reward -= need_charge * self.price_data[i - 1]  # 不鼓励充电
                    reward -= need_charge*(1-math.exp(-need_charge/self.bess.max_charge_power))  # BESS退化成本
                    self.bess.charge(need_charge,self.price_data[i-1])



                else:
                    reward -= (need_charge-self.bess.can_charge())*self.price_data[i-1]*2
                    reward += self.bess.can_charge() * (self.average_rtprice - self.price_data[i - 1]) * 1  # 对未来电价和现在电价的判断

                    if self.price_data[i-1] <= self.bess.average_price():
                        reward += self.bess.can_charge()*(self.bess.average_price()-self.price_data[i-1])*2  # 鼓励充电，鼓励系数为2
                    else:
                        reward -= self.bess.can_charge() * self.price_data[i - 1]  # 不鼓励充电
                    reward -= self.bess.can_charge()*(1-math.exp(-self.bess.can_charge()/self.bess.max_charge_power))  # BESS退化成本
                    self.bess.charge(self.bess.can_charge(),self.price_data[i-1])


        else:
            reward += (self.generation_data[i-1]-self.da_record[i-1-self.day])*self.price_data[i-1]

            need_discharge = action - (self.generation_data[i-1]-self.da_record[i-1-self.day])
            if need_discharge <= self.bess.can_discharge():
                if self.price_data[i-1] > self.average_rtprice:
                    reward += need_discharge * (self.price_data[i - 1] - self.average_rtprice) * 1  # 只鼓励不惩罚
                reward += need_discharge*(self.price_data[i-1]-self.bess.average_price())*2  # 如果此时电价大于平均电价，鼓励放电，小于不鼓励放电，鼓励系数为2
                reward -= need_discharge * (1 - math.exp(-need_discharge / self.bess.max_charge_power))  # BESS退化成本(要不要×电价）
                self.bess.discharge(need_discharge,self.price_data[i-1])

            else:
                if self.price_data[i-1] > self.average_rtprice:
                    reward += self.bess.can_discharge() * (self.price_data[i - 1] - self.average_rtprice) * 1  # 只鼓励不惩罚
                reward += self.bess.can_discharge() * (self.price_data[i - 1] - self.bess.average_price()) * 2  # 如果此时电价大于平均电价，鼓励放电，小于不鼓励放电，鼓励系数为2
                reward -= self.bess.can_discharge() * (1 - math.exp(-self.bess.can_discharge() / self.bess.max_charge_power))  # BESS退化成本
                self.bess.discharge(self.bess.can_discharge(), self.price_data[i - 1])
                reward -= (need_discharge-self.bess.can_discharge())*self.price_data[i-1]*2  # 若不够放电，需要在市场买电立刻卖出，损耗2倍

        reward = float(reward)
        reward = reward/c
        return reward

    def calculate_reward(self,action):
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
        numbers = np.concatenate(
            [
             self.generation_data[t - 168:t].to_numpy().reshape(-1,1),self.price_data[t - 168:t].to_numpy().reshape(-1,1)], axis=1
        )
        numbers = torch.tensor(numbers, dtype=torch.float32)

        self.model.eval()
        out = self.model(numbers.unsqueeze(0)).squeeze(0).detach().numpy()
        out[0]=out[0]-self.da_record[self.current_step-self.day]
        h = t - self.day
        if h == 23:
            self.average_rtprice = sum(self.rt_24price) / 24
        else:
            self.average_rtprice = sum(self.rt_24price[h + 1:24]) / (23 - h)

        out = np.append(out, self.average_rtprice / np.max(self.price_data))
        out = np.append(out, self.bess.average_price() / np.max(self.price_data))
        out = np.append(out, (self.bess.current_energy - self.bess.min_energy) / 90)
        observation = np.append(out, (self.bess.max_energy - self.bess.current_energy) / 90)

        observation = np.maximum(observation, 0)
        return observation

    def reset(self, seed=0):
        """
        重置环境状态
        """
        self.total_reward = 0
        self.seed()
        self.current_step = random.choice(range(7, int(self.total_lenth / 24 -30))) * 24  # 随机从24的倍数开始
        self.da_action()
        self.day = self.current_step
        self.lenth = self.current_step + 30 * 24
        return self.get_observation(self.current_step), {}

    def predict_reset(self,seed=0):
        """
        重置环境状态
        """
        self.total_reward=0
        self.waste_generation = 0
        self.penalty_bid = 0
        self.seed()
        self.current_step = 168
        self.da_action()
        print('DA_action:', self.da_record)
        self.day = self.current_step
        self.day_profit = self.da_reward()
        print('da_profit: ', self.day_profit)
        self.total_reward += self.day_profit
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

