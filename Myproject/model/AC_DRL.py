import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
import pandas as pd
import gym
import sys
import torch
import torch.nn as nn
import torch.nn.functional as FF
from torch.nn.utils.weight_norm import weight_norm
import numpy as np
import math
from torch.nn.utils import weight_norm
import torch.nn.functional as F
from matplotlib import pyplot as plt
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv

# 获取 MyProject 目录的绝对路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from environment.env import PElectricityMarketEnv, PRealTimeElectricityMarketEnv_new
from environment.env_MILP import MILPRTMarket
from environment.env_singlemarket import SingleDAEnv, SingleRTEnv, SeparateRTEnv

from environment.env_nopredictor import ElectricityMarketEnv,RealTimeElectricityMarketEnv_new
# from environment.env_singleentity import PSingleEntityEnv,PRealTimeSingleEntityEnv_new


# ---------- 1. Multi-Head Convolutional Attention ---------- #
class TokenMHCA(nn.Module):
    """
    输入:  (B, 6)             ← 6 维实时状态
    输出:  (B, 6, E)          ← token attention + 残差 LN
    """
    def __init__(self, token_dim=6, embed_dim=32, n_head=4, dropout=0.1):
        super().__init__()
        self.proj   = nn.Linear(1, embed_dim)    # 每个 token 标量 → 嵌入 E
        self.mha    = nn.MultiheadAttention(embed_dim, n_head,
                                            dropout, batch_first=True)
        self.norm   = nn.LayerNorm(embed_dim)
        self.drop   = nn.Dropout(dropout)

    def forward(self, x):           # x: (B, 6)
        x = x.unsqueeze(-1)                          # (B, 6, 1)
        h = self.proj(x)                             # (B, 6, E)
        attn_out, _ = self.mha(h, h, h)              # token 维做 self-attn
        h = self.norm(h + self.drop(attn_out))       # 残差
        return h                                     # (B, 6, E)

# ────────────────────────────────────────────── #
# 2.  Token-wise Multi-Scale 1-D Convolution     #
# ────────────────────────────────────────────── #
class TokenMultiScaleConv(nn.Module):
    """
    输入 : (B, 6, E)    (token 维 = 6)
    输出 : (B, C_out * K)
    """
    def __init__(self, embed_dim=32, out_ch=16, kernel_sizes=(1, 3, 5)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(embed_dim, out_ch, ks, padding=(ks-1)//2),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(1)      # token 维做 GMaxPool
            ) for ks in kernel_sizes
        ])
        self.out_dim = out_ch * len(kernel_sizes)

    def forward(self, h):          # h: (B, 6, E)
        h = h.transpose(1, 2)      # → (B, E, 6)  供 Conv1d
        feats = [br(h).squeeze(-1) for br in self.branches]  # 每分支 (B,out)
        return torch.cat(feats, dim=-1)          # (B, out_dim)

# ────────────────────────────────────────────── #
# 3.  整体特征提取器 (实时阶段专用)              #
# ────────────────────────────────────────────── #
class RT_DualPbidExtractor(BaseFeaturesExtractor):
    """
    输入  : (B, 6)
    输出维: 16 * len(kernel_sizes)  (默认 48)
    """
    def __init__(self, observation_space, embed_dim=32):
        super().__init__(observation_space, features_dim=1)
        self.mhca = TokenMHCA(token_dim=6, embed_dim=embed_dim, n_head=4)
        self.msc  = TokenMultiScaleConv(embed_dim=embed_dim,
                                        out_ch=16,
                                        kernel_sizes=(1, 3, 5))
        self._features_dim = self.msc.out_dim    # 例: 48

    def forward(self, obs):        # obs: (B, 6)
        h    = self.mhca(obs)      # (B, 6, E)
        feat = self.msc(h)         # (B, out_dim)
        return feat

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


def curriculum_train(d1, d2, d3, d4):
    reward_callback = RewardCallback(verbose=1)
    env2 =SingleRTEnv(d1, d2, d3, d4)
    n_actions = env2.action_space.shape[-1]
    action_noise = OrnsteinUhlenbeckActionNoise(mean=np.zeros(n_actions), sigma=0.2 * np.ones(n_actions))
    model = SAC("MlpPolicy", env2, verbose=1, device="cuda",
                policy_kwargs=policy_kwargd)
    model.learn(total_timesteps=60000, callback=reward_callback)
    plt.figure(figsize=(10, 6))
    plt.plot(reward_callback.episode_rewards)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Total Reward per Episode during Training')
    plt.grid(True)
    plt.savefig('E:/github/Myproject/all_figures//RT2_ACDRL.png')

    # 最后保存模型
    model.save("sac_RT_market2_ACDRL")


d3 = pd.read_csv("E:/desktop/1h_solar.csv", index_col=0)
d4 = pd.read_csv("E:/desktop/1h_wind.csv", index_col=0)
d1 = pd.read_csv("E:/desktop/rt_da_monthly_lmps2new.csv", index_col=0)
d2 = pd.read_csv("E:\desktop\load_data.csv", index_col=0)
data1 = d1.iloc[:6552]
data2 = d2.iloc[:6552]
data3 = d3.iloc[:6552]
data4 = d4.iloc[:6552]
policy_kwargd = {
    "features_extractor_class": RT_DualPbidExtractor,
}
print(f"CUDA available: {torch.cuda.is_available()}")



# 开始训练，total_timesteps 可根据实际情况设置
curriculum_train(data1, data2, data3, data4)
'''
replay_kwargs = dict(  # 这里写 PER 的超参数
    alpha=0.6,         # 0.0→普通 uniform，1.0→完全按 TD-error
    beta0=0.4,         # 初始重要性采样系数
    beta_growth=1e-4   # 每采样一步 β 的增量
)
reward_callback = RewardCallback(verbose=1)
env1 = ElectricityMarketEnv(data1,data2,data3,data4)

n_actions = env1.action_space.shape[-1]
action_noise = OrnsteinUhlenbeckActionNoise(mean=np.zeros(n_actions), sigma=0.2 * np.ones(n_actions))
model = TD3("MlpPolicy", env1, verbose=1,device="cuda",action_noise=action_noise,learning_starts=30000,policy_kwargs=policy_kwargd)
model.learn(total_timesteps=100000,callback=reward_callback)
model.save("sac_DA_market5_ACDRL")
plt.figure(figsize=(10, 6))
plt.plot(reward_callback.episode_rewards)
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('Total Reward per Episode during Training')
plt.grid(True)
plt.savefig('E:/github/Myproject/all_figures/DA5_ACDRL.png')
plt.close()
'''

'''
reward_callback = RewardCallback(verbose=1)
env1 = SingleDAEnv(data1,data2,data3,data4)
policy_kward = dict(
        net_arch=[256, 256, 256]
    )
model = SAC("MlpPolicy", env1, verbose=1,device="cuda",policy_kwargs=policy_kward)
model.learn(total_timesteps=80000,callback=reward_callback)
model.save("sac_SingleDA_market5")
plt.figure(figsize=(10, 6))
plt.plot(reward_callback.episode_rewards)
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('Total Reward per Episode during Training')
plt.grid(True)
plt.savefig('E:/github/Myproject/all_figures/PDA_Single5.png')
plt.close()
'''

#  测试阶段
dat1 = d1.iloc[7128:, :]
dat2 = d2.iloc[7128:, :]
dat3 = d3.iloc[7128:, :]
dat4 = d4.iloc[7128:, :]
#  剩余测试部分为7296-8759，共1464步

env = SingleRTEnv(dat1, dat2, dat3, dat4)
obs, _ = env.predict_reset(168)
# print('obs: ',obs)

'''
print('obs_daprice: ',obs[:24])
print('obs_rtprice: ',obs[24:48])
print('obs_generation: ',obs[48:72])
'''

model = SAC.load("sac_RT_market2_ACDRL", env=env, device="cuda")
reward_avg = []
daywg_list = []
daypd_list = []
ac_list = []  # action list
total_action = 0.0
for i in range(1463):
    action, _states = model.predict(obs, deterministic=True)
    print(f"Step {i + 1}: Action: {action * 260}")  # 考虑是否要×Pmax
    obs, reward, done, truncated, info,ac = env.predict_step(action)
    reward_avg.append(reward)
    ac_list.append(ac.item())

    #total_action += sum(action)
    total_action += action * 260
    '''


    print('obs_daprice: ',obs[:24])
    print('obs_rtprice: ',obs[24:48])
    print('obs_generation: ',obs[48:72])
    '''

    if done:
        print('done')
        obs = env.reset()
print('rt_average: ', sum(reward_avg) / len(reward_avg))
print('rt_total_profit: ', sum(reward_avg))
print('total_action: ', total_action)
print(ac_list)



