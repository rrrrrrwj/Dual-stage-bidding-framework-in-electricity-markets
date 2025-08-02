import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from matplotlib import pyplot as plt


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on both ends of the time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)  # 在前后填充
        x = self.avg(x.permute(0, 2, 1))  # 变换维度后进行池化
        x = x.permute(0, 2, 1)  # 变回原始维度
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class DLinear(nn.Module):
    """
    Decomposition-Linear Model with per-channel processing
    """

    def __init__(self):
        super(DLinear, self).__init__()
        self.seq_len = 168  # 固定输入长度
        self.pred_len = 24  # 固定输出长度
        self.channels = 3  # 固定通道数

        # 时间序列分解
        kernel_size = 25
        self.decomposition = series_decomp(kernel_size)

        # 每个通道独立的 Linear 层
        self.Linear_Seasonal = nn.ModuleList([nn.Linear(self.seq_len, self.pred_len) for _ in range(self.channels)])
        self.Linear_Trend = nn.ModuleList([nn.Linear(self.seq_len, self.pred_len) for _ in range(self.channels)])

    def forward(self, x):
        """
        x: [Batch, 168, 3]
        Output: [Batch, 24, 3]
        """
        # 分解成趋势和季节性部分
        seasonal_init, trend_init = self.decomposition(x)

        # 初始化输出张量
        output_seasonal = torch.zeros(x.size(0), self.pred_len, self.channels, dtype=x.dtype, device=x.device)
        output_trend = torch.zeros(x.size(0), self.pred_len, self.channels, dtype=x.dtype, device=x.device)

        # 遍历每个通道，分别计算
        for i in range(self.channels):
            output_seasonal[:, :, i] = self.Linear_Seasonal[i](seasonal_init[:, :, i])
            output_trend[:, :, i] = self.Linear_Trend[i](trend_init[:, :, i])

        # 组合趋势 + 季节性成分
        output = output_seasonal + output_trend

        return output  # 输出形状 [Batch, 24, 3]



class MovingAvg(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.pad = (k - 1) // 2
        self.avg = nn.AvgPool1d(k, stride=1, padding=0)

    def forward(self, x):                             # x:[B,T,C]
        # 两端复制填充，保持长度
        x_pad = torch.cat([x[:, :1, :].repeat(1, self.pad, 1),
                           x,
                           x[:, -1:, :].repeat(1, self.pad, 1)], dim=1)
        trend = self.avg(x_pad.permute(0, 2, 1)).permute(0, 2, 1)
        return trend                                   # [B,T,C]

class SeriesDecomp(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.mavg = MovingAvg(k)

    def forward(self, x):
        trend = self.mavg(x)
        seasonal = x - trend
        return seasonal, trend

# --------- ②  单 Block + FFN ----------
class DLinearBlock(nn.Module):
    """
    seq_len → pred_len 的非线性映射，季节 / 趋势分别处理
    """
    def __init__(self, seq_len=168, pred_len=24, channels=3,
                 hidden=128, k=25, p_drop=0.2):
        super().__init__()
        self.pred_len = pred_len
        self.channels = channels
        self.decomp   = SeriesDecomp(k)

        def _ffn():
            return nn.Sequential(
                nn.Linear(seq_len, hidden),
                nn.ReLU(),
                nn.Dropout(p_drop),
                nn.Linear(hidden, pred_len)
            )

        self.ffn_season = nn.ModuleList([_ffn() for _ in range(channels)])
        self.ffn_trend  = nn.ModuleList([_ffn() for _ in range(channels)])

    def forward(self, x):                              # x:[B,168,3]
        seasonal, trend = self.decomp(x)
        B, _, C = x.shape
        device   = x.device

        out_s = torch.zeros(B, self.pred_len, C, device=device)
        out_t = torch.zeros_like(out_s)

        for c in range(C):
            out_s[:, :, c] = self.ffn_season[c](seasonal[:, :, c])
            out_t[:, :, c] = self.ffn_trend[c](trend[:, :, c])

        return out_s + out_t                           # [B,24,C]

# --------- ③  顶层模型：单 Block + 最近 24 h 残差 ----------
class ResidualDLinear(nn.Module):
    def __init__(self,
                 seq_len=168, pred_len=24, channels=3,
                 hidden=128, k=25, p_drop=0.2):
        super().__init__()
        self.pred_len = pred_len
        self.block = DLinearBlock(seq_len, pred_len, channels,
                                  hidden, k, p_drop)

    def forward(self, x):                     # x:[B,168,3]
        device = next(self.parameters()).device
        x = x.to(device)

        last24 = x[:, -self.pred_len:, :]     # [B,24,3]
        y = self.block(x)                     # [B,24,3]

        # 仅对价格通道(0,1)做残差直连
        y[:, :, 0:2] = y[:, :, 0:2] + last24[:, :, 0:2]

        return y


class LSTM(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, num_layers=2, output_dim=2, dropout=0.2, bidirectional=True):
        super(LSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        # 双向 LSTM 层
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout, bidirectional=bidirectional)

        # 如果双向，fc层输入尺寸为 hidden_dim*2，否则为 hidden_dim
        fc_in_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(fc_in_dim, output_dim)

    def forward(self, x):
        batch_size = x.size(0)
        num_directions = 2 if self.bidirectional else 1

        # 初始化隐藏状态和细胞状态，注意双向时需要乘以2
        h0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_dim).to(x.device)

        # LSTM前向传播
        # out: [batch, seq_len, hidden_dim * num_directions]
        # hn: [num_layers * num_directions, batch, hidden_dim]
        out, (hn, cn) = self.lstm(x, (h0, c0))

        if self.bidirectional:
            # 将 hn 重塑为 (num_layers, num_directions, batch, hidden_dim)
            hn = hn.view(self.num_layers, num_directions, batch_size, self.hidden_dim)
            # 取最后一层的 forward 和 backward 状态，并拼接
            h_last = torch.cat((hn[-1, 0, :, :], hn[-1, 1, :, :]), dim=-1)  # [batch, hidden_dim*2]
        else:
            h_last = hn[-1, :, :]  # [batch, hidden_dim]

        # 全连接层映射到输出维度
        out = self.fc(h_last)  # [batch, output_dim]
        return out


class IndependentLSTM(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=2,
                 dropout=0.2, bidirectional=True):
        super().__init__()
        self.bidirectional = bidirectional
        d = 2 if bidirectional else 1
        fc_in = hidden_dim * d

        self.gen_lstm = nn.LSTM(1, hidden_dim, num_layers,
                                batch_first=True, dropout=dropout,
                                bidirectional=bidirectional)
        self.gen_fc  = nn.Linear(fc_in, 1)

        self.prc_lstm = nn.LSTM(1, hidden_dim, num_layers,
                                batch_first=True, dropout=dropout,
                                bidirectional=bidirectional)
        self.prc_fc  = nn.Linear(fc_in, 1)

    def _branch_last(self, x, lstm):
        B = x.size(0)
        d = 2 if self.bidirectional else 1
        num_layers = lstm.num_layers
        h0 = torch.zeros(num_layers*d, B, lstm.hidden_size, device=x.device)
        c0 = torch.zeros_like(h0)
        _, (hn, _) = lstm(x, (h0, c0))
        if self.bidirectional:
            hn = hn.view(num_layers, d, B, lstm.hidden_size)
            return torch.cat([hn[-1, 0], hn[-1, 1]], dim=-1)
        else:
            return hn[-1]

    def forward(self, x):                    # x:[B,168,2]
        g = x[..., 0:1]; p = x[..., 1:1+1]
        h_g = self._branch_last(g, self.gen_lstm)
        h_p = self._branch_last(p, self.prc_lstm)
        y_g = self.gen_fc(h_g)
        y_p = self.prc_fc(h_p)
        return torch.cat([y_g, y_p], dim=-1) # [B,2]



