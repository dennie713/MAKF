from BaseAKF import BaseAKF # 引入基礎類別
from scipy.linalg import block_diag
from other_methods import LAE
import numpy as np

class GLSAKF(BaseAKF):
    def estimate_kinematics(self, i, z):
        """使用 GLS (廣義最小平方法) 來估測速度與加速度"""
        
        # 初始階段 (資料量不足時使用 LAE)
        if i < self.N1 + 2:
            LAE_pose, LAE_vele, LAE_acce = LAE.LAE_online(self.dt, z)
            return LAE_vele, LAE_acce
            
        m = i + 1
        # m = i
        # 建立共用的 X (自變數: 常數項 + 位置) 與 Y (應變數: 速度、加速度)
        X = np.hstack([np.ones((len(self.Pos_data), 1)), np.array(self.Pos_data).reshape(-1, 1)])
        Y_all = np.hstack([np.array(self.vele).reshape(-1, 1), np.array(self.acce).reshape(-1, 1)])
        
        # =================================================================
        # 1. GLS 解速度
        # =================================================================
        X1 = X[m - self.N1 - 1:m - 1]
        Y_all1 = Y_all[m - self.N1 - 1:m - 1]
        P_list_clip1 = self.P_list[m - self.N1 - 1:m - 1]
        
        # 建立共變異矩陣 (使用 KF 的 P[1, 1] 作為 GLS 誤差協方差)
        Sigma_vel = block_diag(*[np.array([[Pm[1, 1]]]) for Pm in P_list_clip1])
        eps = 1e-8
        Sigma_vel += eps * np.eye(Sigma_vel.shape[0])
        Sigma_inv_vel = np.linalg.pinv(Sigma_vel)
        lambda_reg = 1e-6
        
        # 解出 beta 並預測當下速度
        beta_gls_vel = np.linalg.solve(
            X1.T @ Sigma_inv_vel @ X1 + lambda_reg * np.eye(X1.shape[1]), 
            X1.T @ Sigma_inv_vel @ Y_all1[:, 0]
        )
        # vel_pred = (X[m-1:m] @ beta_gls_vel)[-1]
        vel_pred = (X[-1:] @ beta_gls_vel)[-1]

        # =================================================================
        # 2. GLS 解加速度
        # =================================================================
        X2 = X[m - self.N2 - 1:m - 1]
        Y_all2 = Y_all[m - self.N2 - 1:m - 1]
        P_list_clip2 = self.P_list[m - self.N2 - 1:m - 1]
        
        # 建立共變異矩陣 (使用 KF 的 P[2, 2])
        Sigma_acc = block_diag(*[np.array([[Pm[2, 2]]]) for Pm in P_list_clip2])
        Sigma_acc += eps * np.eye(Sigma_acc.shape[0])
        Sigma_inv_acc = np.linalg.pinv(Sigma_acc)
        
        # 解出 beta 並預測當下加速度
        beta_gls_acc = np.linalg.solve(
            X2.T @ Sigma_inv_acc @ X2 + lambda_reg * np.eye(X2.shape[1]), 
            X2.T @ Sigma_inv_acc @ Y_all2[:, 1]
        )
        # acc_pred = (X[m-1:m] @ beta_gls_acc)[-1]
        acc_pred = (X[-1:] @ beta_gls_acc)[-1]
        
        return vel_pred, acc_pred