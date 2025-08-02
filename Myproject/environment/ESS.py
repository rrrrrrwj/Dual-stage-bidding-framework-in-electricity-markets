import pandas as pd
import math

class ESS:
    """
    储能系统（ESS）模型：
      - capacity: 电池最大容量（MWh）
      - max_charge_power: 最大充电功率（MW）
      - max_discharge_power: 最大放电功率（MW）
      - charge_efficiency: 充电效率（例如 0.9）
      - discharge_efficiency: 放电效率（例如 0.9）
      - current_energy: 当前储存的电量（MWh）
      - total_cost: 储能中电量的累计成本（用于计算平均电价）
    """

    def __init__(self,
                 capacity: float = 100.0,  # 100 MWh
                 max_power: float = 50.0,  # 50 MW (充放电同等限值)


                 init_energy: float = 0.0):
        self.capacity = capacity
        self.max_charge_power = max_power
        self.max_discharge_power = max_power


        # 可用 SoC 范围：5% ~ 95%
        self.min_energy = 0.05 * capacity
        self.max_energy = 0.95 * capacity

        # 初始状态
        # 允许用户自定义初始能量 init_energy，但也需强制在 [min_energy, max_energy] 内
        self.current_energy = 5.0

        self.total_cost = 25.0  # 累计购电成本（用于计算平均买入电价）
        self.degradation_cost = 0.0  # 累计的退化费用

    def average_price(self) -> float:
        """
        返回当前储能的平均电价。如果储能为空，则返回无穷大（表示没有成本优势）。
        """
        if self.current_energy > 0:
            return self.total_cost / self.current_energy
        else:
            raise ValueError("当前储能为零，无法计算平均电价")

    def can_charge(self):
        return min(self.max_energy-self.current_energy,self.max_charge_power)

    def can_discharge(self):
        return min(self.current_energy-self.min_energy,self.max_discharge_power)


    def charge(self, need_charge: float, price: float) -> float:
        """
        充电操作：
          - available_power: 当前可用于充电的功率（MWh）
          - price: 当前市场电价
        逻辑：
          1. 限制充电量不能超过 max_charge_power 和剩余容量（capacity - current_energy）。
          2. 计算实际充电增加的能量（考虑充电效率）。
          3. 更新 current_energy 和 total_cost，新充入能量的成本为实际充电能量乘以当前电价。
        返回：实际充电功率（MWh，未考虑效率前的功率）。
        """
        charge_power = min(need_charge, self.max_charge_power, self.max_energy - self.current_energy)
        actual_energy = charge_power
        self.current_energy += actual_energy
        self.total_cost += actual_energy * price
        return charge_power

    def discharge(self, need_discharge: float, price: float) -> float:
        """
        放电操作：
          - required_power: 希望放出的功率（MWh）
          - price: 当前市场电价（参考用，不直接影响计算）
        逻辑：
          1. 计算考虑放电效率后，当前储能能支持的最大放电量。
          2. 限制放电量不超过 max_discharge_power 和当前可放能量。
          3. 计算实际耗用的储能（MWh），即放电功率除以放电效率。
          4. 按比例从 total_cost 中扣除相应成本，保证放电后剩余电量的平均电价保持不变。
          5. 更新 current_energy。
        返回：实际放电功率（MWh）。
        """
        # 当前可放电能量（考虑放电效率）
        max_possible_discharge = self.current_energy
        discharge_power = min(need_discharge, self.max_discharge_power, self.current_energy-self.min_energy)
        actual_energy = discharge_power
        # 按比例扣除成本：扣除的成本 = actual_energy * (当前平均电价)
        avg_price = self.average_price()
        self.current_energy -= actual_energy
        self.total_cost -= actual_energy * avg_price
        return discharge_power
