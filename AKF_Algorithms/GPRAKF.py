from BaseAKF import BaseAKF
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel, RationalQuadratic, Matern
from other_methods import LAE
import numpy as np
import warnings
from sklearn.exceptions import ConvergenceWarning
# 告訴 Python：只要是 ConvergenceWarning，全部當作沒看到！
warnings.filterwarnings("ignore", category=ConvergenceWarning)

class GPRAKF(BaseAKF):
    # 優化：只在物件建立時宣告一次 Kernel，避免每次迴圈重複浪費效能
    kernel = Matern(length_scale=0.001, nu=0.5, length_scale_bounds=(1e-4, 1e2)) + \
                    RationalQuadratic(length_scale=0.01, alpha=0.1,
                                    length_scale_bounds=(1e-4, 1e2), # 1
                                    alpha_bounds=(1e-3, 10)) + \
                    WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-6, 1e-2))

    def estimate_kinematics(self, i, z):
        """使用 GPR (高斯過程迴歸) 來估測速度與加速度"""
        
        if i < self.N1 + 2:
            LAE_pose, LAE_vele, LAE_acce = LAE.LAE_online(self.dt, z)
            return LAE_vele, LAE_acce
            
        m = i + 1
        X = np.array(self.Pos_data).reshape(-1, 1)
        Y_all = np.hstack([np.array(self.vele).reshape(-1, 1), np.array(self.acce).reshape(-1, 1)])
        
        # =================================================================
        # 1. GPR 預測速度
        # =================================================================
        X1 = X[m - self.N1 - 1:m - 1]
        Y_all1 = Y_all[m - self.N1 - 1:m - 1]
        P_list_clip1 = self.P_list[m - self.N1 - 1:m - 1]
        
        # 💡 依照你原程式碼的設計，這裡是提取 P[0, 1] 
        # 另外，sigma_vel + 1e-8 本身就是一個 1D array，可以直接傳給 alpha
        sigma_vel = np.array([P[0, 1] for P in P_list_clip1]).flatten()
        alpha_vel = sigma_vel + 1e-8 
        
        gpr_vel = GaussianProcessRegressor(kernel=self.kernel, alpha=alpha_vel, normalize_y=True)
        gpr_vel.fit(X1, Y_all1[:, 0])
        vel_pred_data, _ = gpr_vel.predict(X[m-1:m], return_std=True)
        vel_pred = vel_pred_data[-1]

        # =================================================================
        # 2. GPR 預測加速度
        # =================================================================
        X2 = X[m - self.N2 - 1:m - 1]
        Y_all2 = Y_all[m - self.N2 - 1:m - 1]
        P_list_clip2 = self.P_list[m - self.N2 - 1:m - 1]
        
        # 💡 依照你原程式碼的設計，這裡是提取 P[0, 2]
        sigma_acc = np.array([P[0, 2] for P in P_list_clip2]).flatten()
        alpha_acc = sigma_acc + 1e-8
        
        gpr_acc = GaussianProcessRegressor(kernel=self.kernel, alpha=alpha_acc, normalize_y=True)
        gpr_acc.fit(X2, Y_all2[:, 1])
        acc_pred_data, _ = gpr_acc.predict(X[m-1:m], return_std=True)
        acc_pred = acc_pred_data[-1]
        
        return vel_pred, acc_pred