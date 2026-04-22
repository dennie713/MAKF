from BaseAKF import BaseAKF # 引入基礎類別
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import Ridge
from other_methods import LAE
import numpy as np

class BSplineAKF(BaseAKF):
    def estimate_kinematics(self, i, z):
        """使用 B-Spline 演算法來估測速度與加速度"""
        
        # 處理初始階段 (資料量不足時使用 LAE)
        if i < self.N1 + 2:
            LAE_pose, LAE_vele, LAE_acce = LAE.LAE_online(self.dt, z)
            vel_pred = LAE_vele
            acc_pred = LAE_acce
            return vel_pred, acc_pred
            
        m = i + 1
        X = np.array(self.Pos_data).reshape(-1, 1)
        Y_all = np.hstack([np.array(self.vele).reshape(-1, 1), np.array(self.acce).reshape(-1, 1)])
        
        X1 = X[m - self.N1 - 1:m - 1]
        Y_all1 = Y_all[m - self.N1 - 1:m - 1]
        
        # =========================================================
        # 1: 檢查歷史資料是否已經被 NaN 污染
        if np.isnan(Y_all1).any() or np.isnan(X1).any():
            return 0.0, 0.0
            
        # 2: 檢查特徵變異數 (如果位置幾乎沒動，直接回傳 0)
        # 1e-6 是一個極小值，可以根據你的單位 (rad 或 m) 微調
        if np.max(X1) - np.min(X1) < 1e-6:
            return 0.0, 0.0
        # =========================================================

        # B-Spline 解速度
        vel_spline_model = make_pipeline(SplineTransformer(n_knots=self.N1, degree=3), Ridge(alpha=0.1))
        vel_spline_model.fit(X1, Y_all1[:, 0])
        vel_pred = vel_spline_model.predict(X[m-1:m])[-1]

        # B-Spline 解加速度
        acc_spline_model = make_pipeline(SplineTransformer(n_knots=self.N2, degree=3), Ridge(alpha=0.1))
        acc_spline_model.fit(X1, Y_all1[:, 1]) 
        acc_pred = acc_spline_model.predict(X[m-1:m])[-1]

        return vel_pred, acc_pred