import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from stable_baselines3 import SAC
from stable_baselines3 import PPO
from stable_baselines3 import DDPG
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_checker import check_env
import pandas as pd
import numpy as np
import gym
import sys
import torch
import torch.nn as nn
import math
from torch.nn.utils import weight_norm
import torch.nn.functional as F
from matplotlib import pyplot as plt
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# 获取 MyProject 目录的绝对路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
#from environment.env import PElectricityMarketEnv,PRealTimeElectricityMarketEnv,PRealTimeElectricityMarketEnv1,PRealTimeElectricityMarketEnv_new,PRealTimeElectricityMarketEnv1_new
#from environment.env_singlemarket import SingleDAEnv,SingleRTEnv
from environment.env_nopredictor import ElectricityMarketEnv,RealTimeElectricityMarketEnv_new
from environment.env_singleentity import PSingleEntityEnv,PRealTimeSingleEntityEnv_new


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
        x = x.view(b, 3, 24)      # [B, 4, 24]
        out = self.encoder(x)
        x = self.network(out)       # [B, C_last=1, 24]
        return x.view(b, -1)      # [B, 24]

# 自定义特征提取器封装 TransformerTimeSeriesPredictor
class MyTransformerExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, ):
        # observation_space.shape[0] 应该与您的观测数据维度一致
        # 假设您的环境输出 360 维向量，您需要将其 reshape 成 (batch, sequence_length, d_model)
        # 例如，如果 d_model=3，那么序列长度应为 360/3=120
        features_dim = 24  # 我们设定最终特征维度为 d_model
        super(MyTransformerExtractor, self).__init__(observation_space, features_dim)


        self.tcn = TCN(3,[12,24,1])


    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        features = self.tcn(observations)

        return features

policy_kwargs = {
    "features_extractor_class": MyTransformerExtractor,
}

class RewardCallback(BaseCallback):

    def __init__(self, verbose=0):
        super(RewardCallback, self).__init__(verbose)
        self.episode_rewards = []  # 用于记录每个 episode 的 total_reward
        self.current_episode_reward = 0.0  # 当前 episode 的累积奖励

    def _on_step(self) -> bool:
        # 获取当前 step 的 reward 和 done 信号
        reward = self.locals.get('rewards', None)
        done = self.locals.get('dones', None)

        # 如果 reward 存在，累加到当前 episode 的奖励中
        if reward is not None:
            self.current_episode_reward += reward[0]  # SAC 的 reward 是数组，取第一个元素

        # 如果 done 为 True，表示 episode 结束
        if done is not None and done[0]:  # SAC 的 done 也是数组，取第一个元素
            self.episode_rewards.append(self.current_episode_reward)
            self.current_episode_reward = 0.0  # 重置当前 episode 的奖励

        return True



def curriculum_train(d1,d2,d3,d4):



    reward_callback = RewardCallback(verbose=1)
    env2 = RealTimeElectricityMarketEnv_new(d1,d2,d3,d4)
    policy_kwargd = dict(
        net_arch=[256, 256, 256]
    )
    model = SAC("MlpPolicy", env2, verbose=1, device="cuda", policy_kwargs=policy_kwargd)

    model.learn(total_timesteps=80000,callback=reward_callback)
    plt.figure(figsize=(10, 6))
    plt.plot(reward_callback.episode_rewards)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Total Reward per Episode during Training')
    plt.grid(True)
    plt.savefig('E:/github/Myproject/all_figures/RT3SAC_reward.png')

    # 最后保存模型
    model.save("sac_RT_market3_SAC")





d3 = pd.read_csv("E:/desktop/1h_solar.csv", index_col=0)
d4=pd.read_csv("E:/desktop/1h_wind.csv", index_col=0)
d1= pd.read_csv('E:/desktop/rt_da_monthly_lmps4new.csv', index_col=0)
d2=pd.read_csv("E:\desktop\load_data.csv", index_col=0)
data1=d1.iloc[:6552]
data2=d2.iloc[:6552]
data3=d3.iloc[:6552]
data4=d4.iloc[:6552]


print(f"CUDA available: {torch.cuda.is_available()}")


# 开始训练，total_timesteps 可根据实际情况设置
#curriculum_train(data1,data2,data3,data4)


'''
reward_callback = RewardCallback(verbose=1)
env1 = ElectricityMarketEnv(data1,data2,data3,data4)
policy_kwargd = dict(
    net_arch=[256, 256, 256]
)
model = SAC("MlpPolicy", env1, verbose=1,device="cuda",policy_kwargs=policy_kwargd,learning_rate=1e-4)
#model = PPO("MlpPolicy", env1, verbose=1,device="cuda")


policy_kwargd = dict(
    net_arch=[256, 256, 256]
)

n_actions = env1.action_space.shape[-1]
action_noise = OrnsteinUhlenbeckActionNoise(mean=np.zeros(n_actions), sigma=0.3 * np.ones(n_actions))
model = TD3("MlpPolicy", env1, verbose=1,device="cuda",action_noise=action_noise,train_freq=(1, "step"),learning_starts=30000,gradient_steps=1,policy_kwargs=policy_kwargd,learning_rate=1e-4,batch_size=128,policy_delay=2)
model.replay_buffer.reset()

model.learn(total_timesteps=170000,callback=reward_callback)
model.save("sac_DA_market2_SAC")
plt.figure(figsize=(10, 6))
plt.plot(reward_callback.episode_rewards)
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('Total Reward per Episode during Training')
plt.grid(True)
plt.savefig('E:/github/Myproject/all_figures/DA2SAC_reward.png')
plt.close()
'''




#  测试阶段
dat1 = d1.iloc[7128:,:]
dat2 = d2.iloc[7128:,:]
dat3 = d3.iloc[7128:,:]
dat4 = d4.iloc[7128:,:]
#  剩余测试部分为7296-8759，共1464步

env = RealTimeElectricityMarketEnv_new(dat1,dat2,dat3,dat4)
obs, _ = env.predict_reset(168)
print('obs: ',obs)



model = TD3.load("sac_RT_market3_TD3", env=env, device="cuda")
reward_avg=[]
daywg_list=[]
daypd_list=[]
dayprofit_list=[]
ac_list=[]
total_action=0.0
for i in range(1463):
    action, _states = model.predict(obs, deterministic=True)
    print(f"Step {i + 1}: Action: {action*260}")  # 考虑是否要×Pmax
    obs, reward, done,truncated, info,ac = env.predict_step(action)
    reward_avg.append(reward)
    ac_list.append(ac.item())

    '''
    if (i+1)%24==0:
        dayprofit_list.append(float(pro))
    '''


    total_action += action*260

    if done:
        print('done')
        obs = env.reset()
print('rt_average: ',sum(reward_avg)/len(reward_avg))
print('rt_total_profit: ',sum(reward_avg))
print('total_action: ',total_action)
print(ac_list)




'''
env = ElectricityMarketEnv(dat1,dat2,dat3,dat4)
obs, _ = env.predict_reset(168)


print('obs_daprice: ',obs[:24])
print('obs_rtprice: ',obs[24:48])
print('obs_generation: ',obs[48:72])

model = SAC.load("sac_DA_market2_SAC", env=env, device="cuda")

reward_avg=[]
total_action=0.0
for i in range(61):
    action, _states = model.predict(obs, deterministic=True)
    print(f"Step {i + 1}: Action: {action*260}")  # 考虑是否要×Pmax
    obs, reward, done,truncated, info = env.predict_step(action)
    reward_avg.append(reward)


    total_action += sum(action)

    print('obs_daprice: ',obs[:24])
    print('obs_rtprice: ',obs[24:48])
    print('obs_generation: ',obs[48:72])


    if done:
        print('done')
        obs = env.reset()
print('da_average: ',sum(reward_avg)/len(reward_avg))
print('da_total_profit: ',sum(reward_avg))
print('total_action: ',total_action)
'''