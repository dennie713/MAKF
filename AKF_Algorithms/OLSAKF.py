from BaseAKF import BaseAKF # 引入基礎類別
from sklearn.linear_model import LinearRegression
from other_methods import LAE
import numpy as np

class OLSAKF(BaseAKF):
    def estimate_kinematics(self, i, z):
        """使用 OLS 演算法來估測速度與加速度"""
        
        # 處理初始階段 (資料量不足時使用 LAE)
        if i < self.N1 + 2:
            LAE_pose, LAE_vele, LAE_acce = LAE.LAE_online(self.dt, z)
            vel_pred = LAE_vele
            acc_pred = LAE_acce
            return vel_pred, acc_pred
            
        # 資料量足夠，執行 OLS 迴歸
        m = i + 1
        X = np.hstack([np.ones((len(self.Pos_data), 1)), np.array(self.Pos_data).reshape(-1, 1)])
        Y_all = np.hstack([np.array(self.vele).reshape(-1, 1), np.array(self.acce).reshape(-1, 1)])
        
        X1 = X[m - self.N1 - 1:m - 1]
        Y_all1 = Y_all[m - self.N1 - 1:m - 1]
        lambda_reg = 1e-6
        
        # OLS 解速度
        beta_ols_vel = np.linalg.pinv(X1.T @ X1 + lambda_reg) @ X1.T @ Y_all1[:, 0]
        vel_pred_data = X[m-1:m] @ beta_ols_vel
        vel_pred = vel_pred_data[-1]

        # OLS 解加速度 (簡化示範，實際上可依 N2 切割)
        beta_ols_acc = np.linalg.pinv(X1.T @ X1 + lambda_reg) @ X1.T @ Y_all1[:, 1]
        acc_pred_data = X[m-1:m] @ beta_ols_acc
        acc_pred = acc_pred_data[-1]

        return vel_pred, acc_pred