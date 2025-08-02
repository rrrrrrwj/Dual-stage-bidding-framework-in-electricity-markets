import gym
import torch
from gymnasium import Env, spaces
import numpy as np
import random
import time
from typing import Any, List, Tuple
from stable_baselines3 import SAC
import math
import os
import sys
from torch.nn.utils import weight_norm
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch.nn as nn
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from environment.predictor import DLinear,ResidualDLinear,LSTM,IndependentLSTM
from environment.ESS import ESS

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs,
                 kernel_size, stride, dilation,
                 dropout=0.2):
        super().__init__()

        self.conv1 = weight_norm(
            nn.Conv1d(
                n_inputs, n_outputs, kernel_size,
                stride=stride, padding="same",   # ⇦ 对称 same-pad
                dilation=dilation
            )
        )
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(
            nn.Conv1d(
                n_outputs, n_outputs, kernel_size,
                stride=stride, padding="same",   # ⇦ 同上
                dilation=dilation
            )
        )
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # 把 Chomp1d 从顺序容器里移除
        self.net = nn.Sequential(
            self.conv1, self.relu1, self.dropout1,
            self.conv2, self.relu2, self.dropout2
        )

        self.downsample = (
            nn.Conv1d(n_inputs, n_outputs, 1)
            if n_inputs != n_outputs else None
        )
        self.final_relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.final_relu(out + res)


class TCN(nn.Module):
    def __init__(self, num_inputs, num_channels,
                 kernel_size=2, dropout=0.2):
        super().__init__()
        layers = []
        for i, out_channels in enumerate(num_channels):
            dilation = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            layers.append(
                TemporalBlock(
                    in_channels, out_channels,
                    kernel_size=kernel_size, stride=1,
                    dilation=dilation, dropout=dropout
                )
            )
        self.network = nn.Sequential(*layers)
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=24,
            nhead=4,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True  #  输入格式 [B, seq_len, d_model]
        )
        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=1)


    def forward(self, x):
        b = x.size(0)
        x = x.view(b, 4, 24)      # [B, 4, 24]
        out = self.encoder(x)
        x = self.network(out)       # [B, C_last=1, 24]
        #x = self.network(x)
        return x.view(b, -1)      # [B, 24]

# 自定义特征提取器封装 TransformerTimeSeriesPredictor
class MyTransformerExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, ):
        # observation_space.shape[0] 应该与您的观测数据维度一致
        # 假设您的环境输出 360 维向量，您需要将其 reshape 成 (batch, sequence_length, d_model)
        # 例如，如果 d_model=3，那么序列长度应为 360/3=120
        features_dim = 24  # 我们设定最终特征维度为 d_model
        super(MyTransformerExtractor, self).__init__(observation_space, features_dim)


        self.tcn = TCN(4,[12,24,1])


    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        features = self.tcn(observations)

        return features

policy_kwargs = {
    "features_extractor_class": MyTransformerExtractor,
}

# 自定义电力市场环境
class PElectricityMarketEnv(Env):
    """
    日前市场环境：代理一次性提交第二天的24个功率申报。
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self,df1,df2,df3,df4):
        super(PElectricityMarketEnv, self).__init__()

        # 边界条件：最大申报功率
        self.Pmaxda = 260  # 最大日前申报功率，单位：MW
        self.Pmaxrt = 260   # 最大实时申报功率

        # 需要做数据预处理，保证数据长度一样
        self.price_data = df1['total_lmp_da'] # 电价数据

        self.rtprice_data=df1['total_lmp_rt']

        self.demand_data = df2['prelim_load_avg_hourly']  # 市场需求数据

        self.generation_data = df3['1'] + df4['1'] # 发电厂历史功率数据

        self.model=ResidualDLinear()
        self.model = self.model.to(torch.float32)
        self.model.load_state_dict(torch.load('E:/github/Myproject/environment/best_dlinear3.pth'))

        assert len(self.price_data) == len(self.demand_data) == len(self.generation_data), "数据长度不一致！"


        # 观察空间：包括7天的电价数据、市场需求数据、发电功率数据
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(24 * 4,), dtype=np.float64)
        #self.observation_space = spaces.Box(low=0, high=np.inf, shape=(24 * 2,), dtype=np.float64)

        # 动作空间：日前市场为24小时的申报功率
        self.action_space = spaces.Box(low=0, high=1.0, shape=(24,), dtype=np.float64)

        # 初始化时间和步骤
        self.current_step = 0
        self.lenth=len(self.price_data)
        self.total_lenth=len(self.price_data) #数据总长度
        if self.total_lenth % 24 !=0:
            print('lenth wrong!')

        #初始化总奖励
        self.total_reward=0


    def seed(self, seed: Any = None) -> None:
        """设置随机种子"""
        if seed is None:
            seed = int(round(time.time() * 1000))
        random.seed(seed)

    def true_action(self,act):
        for i in range(24):
            act[i]= act[i]*self.Pmaxda
        return act

    def step(self, action):

        info={}
        action=self.true_action(action)

        self.current_step+=24
        if self.current_step >= self.lenth:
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

    def predict_step(self,action):
        info = {}
        action=self.true_action(action)

        self.current_step += 24

        done = False
        reward = 0.0
        for i in range(24):
            if action[i] <= self.generation_data[i+self.current_step-24]:
                reward += action[i] * self.price_data[i+self.current_step-24] * 1 # 根据当日市场电价计算

            else:
                reward += action[i] * self.price_data[i + self.current_step - 24] * 1  # 根据当日市场电价计算
                reward -= (action[i]-self.generation_data[i+self.current_step-24])* self.rtprice_data[i+self.current_step-24] * 1.5 # 超过发电功率相当于在实时市场买电在日前卖+损耗
        observation = self.get_observation(self.current_step)
        print('profit: ', reward)
        print('----------------------------------------\n')
        print('da_price: ',self.price_data[self.current_step:self.current_step+24].values)
        print('rt_price: ',self.rtprice_data[self.current_step:self.current_step+24].values)
        print('generation: ',self.generation_data[self.current_step:self.current_step+24].values)

        return observation, reward, done, False, info
    '''

    def calculate_day_ahead_reward1(self, action):
        reward = 0.0
        for i in range(24):
            if action[i] <= self.generation_data[i + self.current_step - 24]:
                reward += action[i] * self.price_data[i + self.current_step - 24] * 1  # 根据当日市场电价计算
                if self.generation_data[i + self.current_step - 24] > self.Pmaxda + self.Pmaxrt:
                    reward -= (self.Pmaxda - action[i]) * self.price_data[i + self.current_step - 24] * 4  # 如果产量过大应该报满
                else:
                    if self.generation_data[i + self.current_step - 24] - action[i] < self.Pmaxrt:
                        if self.price_data[i + self.current_step - 24] < self.rtprice_data[i + self.current_step - 24]:  # 如果实时电价比日前高，应该考虑放到实时卖

                            haha
                            reward -= (min(self.Pmaxrt,self.generation_data[i + self.current_step - 24]) - self.generation_data[i + self.current_step - 24] + action[i]) * (
                                    self.rtprice_data[i + self.current_step - 24]-self.price_data[i + self.current_step - 24])
                            
                            reward += (self.generation_data[i + self.current_step - 24] - action[i]) * (self.rtprice_data[i + self.current_step - 24]-self.price_data[i + self.current_step - 24])



                        else:
                            reward += action[i] * (self.price_data[i + self.current_step - 24] - self.rtprice_data[i + self.current_step - 24]) * 5
                    else:
                        reward -= (self.generation_data[i + self.current_step - 24] - self.Pmaxrt - action[i]) * self.price_data[i + self.current_step - 24]

            else:
                reward -= (action[i] - self.generation_data[i + self.current_step - 24]) * self.price_data[
                    i + self.current_step - 24] * 5  # 超过发电功率有10倍惩罚
        #reward += 10000

        return reward
    '''

    def calculate_day_ahead_reward(self, action):
        total_reward = 0.0
        c=5000
        for i in range(24):
            reward=0.0

            if action[i] <= self.generation_data[i + self.current_step - 24]:
                reward += action[i] * self.price_data[i + self.current_step - 24] * 1  # 根据当日市场电价计算
                reward += min(self.Pmaxrt,self.generation_data[i + self.current_step - 24] - action[i])*self.rtprice_data[i + self.current_step - 24]
                reward -= max(self.generation_data[i + self.current_step - 24] - self.Pmaxrt - action[i],0) * self.price_data[i + self.current_step - 24] * 6
            else:

                reward -= (action[i] - self.generation_data[i + self.current_step - 24]) * self.price_data[i + self.current_step - 24] * 8  # 超过发电功率有5倍惩罚

            total_reward += reward/5000

        return total_reward

    def get_observation(self, t):
        """
        获取当前时刻的观察数据：7天的电价、市场需求、发电功率
        """
        out=self.pred(t)
        out2=self.generation_data[t-24:t].to_numpy()

        '''
        numbers = np.concatenate(
            [self.price_data[t - 168:t].to_numpy().reshape(-1, 1),
             self.generation_data[t - 168:t].to_numpy().reshape(-1, 1)], axis=1
        )
        '''



        obs = out.flatten(order='F')
        observation = np.append(obs,out2)



        return observation

    def pred(self,t):
        numbers = np.concatenate(
            [self.price_data[t - 168:t].to_numpy().reshape(-1, 1),
             self.rtprice_data[t - 168:t].to_numpy().reshape(-1, 1),
             self.generation_data[t - 168:t].to_numpy().reshape(-1, 1)], axis=1
        )
        numbers = torch.tensor(numbers, dtype=torch.float32)

        self.model.eval()
        out = self.model(numbers.unsqueeze(0)).squeeze(0).detach().numpy()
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

    def reset(self,seed=0):
        """
        重置环境状态
        """
        self.total_reward=0
        self.seed()
        self.current_step = random.choice(range(7, int(self.total_lenth / 24 -60))) * 24  # 随机从24的倍数开始
        self.lenth = self.current_step + 60 * 24
        return self.get_observation(self.current_step),{}

    def predict_reset(self,current,seed=0):# 测试时current应传入168
        """
        重置环境状态
        """
        self.total_reward=0
        self.seed()
        self.current_step = current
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





class PRealTimeElectricityMarketEnv_new(Env):
    """
    实时市场环境：代理每小时一次性提交下一小时的功率申报。
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, df1, df2, df3, df4):
        super(PRealTimeElectricityMarketEnv_new, self).__init__()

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
        self.env= PElectricityMarketEnv(df1,df2,df3,df4)
        #self.da_model= SAC.load("sac_DA_market2", custom_objects={"policy_kwargs": policy_kwargs}, env=self.env, device="cuda")
        self.da_model = SAC.load("sac_DAnormal_market3")
        self.bess=ESS()
        self.model=IndependentLSTM()
        self.model = self.model.to(torch.float32)
        self.model.load_state_dict(torch.load('E:/github/Myproject/environment/best_lstm3.pth'))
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
    def da_action(self):
        self.da_record=[]
        self.rt_24price=[]
        obs,_=self.env.predict_reset(current=self.current_step)
        self.rt_24price=obs[24:48].tolist()
        action, _states = self.da_model.predict(obs, deterministic=True)

        for i in range(24):
            action[i]=action[i]*self.Pmax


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
        out = np.append(out, self.average_rtprice)
        out = np.append(out, self.bess.average_price())
        out = np.append(out, self.bess.current_energy - self.bess.min_energy)
        observation = np.append(out, self.bess.max_energy - self.bess.current_energy)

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

