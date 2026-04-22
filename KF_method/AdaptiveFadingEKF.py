import numpy as np
from KalmanMatricesConfig import KalmanMatrices

class AdaptiveFadingEKF:
    def __init__(self, params):
        """
        初始化論文中的 AFEKF 觀察器
        :param dt: 採樣時間 Ts [cite: 111]
        :param Q_init: 初始系統雜訊協方差矩陣 [cite: 144]
        :param R: 測量雜訊協方差矩陣 [cite: 144]
        :param P_init: 初始誤差協方差矩陣 [cite: 120]
        :param chi_alpha: 卡方分佈臨界值 (論文建議 2.8) [cite: 244]
        """
        self.dt = params['dt']
        matrix_manager = KalmanMatrices(mode=params['initial_params1'])
        self.Pm, self.Q, self.R = matrix_manager.get_matrices()
        self.xm = np.zeros((3, 1)) # 狀態向量 [pos, vel, acc]
        self.chi_alpha = params['chi_alpha']
        self.lambda_k = 1.0
        
        # 歷史紀錄
        self.pos_history = []
        self.vel_history = []
        self.acc_history = []
        self.lambda_history = []

    def f_func(self, x):
        """等加速度運動模型 [cite: 110]"""
        dt = self.dt
        return np.array([
            [x[0, 0] + x[1, 0] * dt + 0.5 * x[2, 0] * dt**2],
            [x[1, 0] + x[2, 0] * dt],
            [x[2, 0]]
        ])

    def get_F_jacobian(self):
        """狀態轉移矩陣的雅可比矩陣 [cite: 122]"""
        dt = self.dt
        return np.array([
            [1, dt, 0.5 * dt**2],
            [0, 1, dt],
            [0, 0, 1]
        ])

    def get_H_jacobian(self):
        """觀測模型的雅可比矩陣 (僅觀測位置) [cite: 131]"""
        return np.array([[1, 0, 0]])

    def predict(self):
        """時間更新 (Time Update) [cite: 128]"""
        # 1. 狀態預測
        self.xp = self.f_func(self.xm)
        
        # 2. 獲取線性化矩陣
        F = self.get_F_jacobian()
        
        # 3. 計算標準預測協方差 (尚未乘上 lambda) [cite: 129]
        self.Pp_standard = F @ self.Pm @ F.T + self.Q

    def update(self, z):
        """測量更新與遺忘因子計算 (Measurement Update & Fading) [cite: 130]"""
        H = self.get_H_jacobian()
        
        # 1. 計算殘差 (Innovation) eta_k [cite: 131]
        eta = z - (H @ self.xp)
        
        # 2. 計算標準殘差協方差 P_eta_standard [cite: 132]
        P_eta_s = H @ self.Pp_standard @ H.T + self.R
        
        # 3. 計算判斷指標 gamma_k (Mahalanobis 距離) [cite: 167]
        # 注意：論文定義為 eta.T * inv(P_eta) * eta
        gamma_k = (eta.T @ np.linalg.inv(P_eta_s) @ eta).item()
        
        # 4. 遺忘因子計算機制 (對應論文 Fig. 1) [cite: 192, 231]
        if gamma_k < self.chi_alpha:
            self.lambda_k = 1.0
        else:
            # 使用牛頓法疊代求解 lambda_k [cite: 185, 191]
            l_curr = self.lambda_k if self.lambda_k > 1.0 else 1.1
            for _ in range(2): # 論文流程圖建議疊代次數 [cite: 221]
                # 論文公式 (17) 的判定函數
                P_eta_bar = l_curr * P_eta_s
                gamma_bar = (eta.T @ np.linalg.inv(P_eta_bar) @ eta).item()
                
                # 牛頓法更新公式 (21) [cite: 191]
                l_curr = l_curr + (l_curr**2) * ((gamma_bar - self.chi_alpha) / gamma_k)
            
            self.lambda_k = max(l_curr, 1.0)

        # 5. 套用遺忘因子更新預測協方差 [cite: 162]
        self.Pp = self.lambda_k * self.Pp_standard
        
        # 6. 計算卡爾曼增益 [cite: 133]
        P_eta_final = H @ self.Pp @ H.T + self.R
        K = self.Pp @ H.T @ np.linalg.inv(P_eta_final)
        
        # 7. 更新狀態與協方差 [cite: 134]
        self.xm = self.xp + K @ eta
        self.Pm = (np.eye(3) - K @ H) @ self.Pp
        
        # 紀錄
        self.pos_history.append(self.xm[0, 0])
        self.vel_history.append(self.xm[1, 0])
        self.acc_history.append(self.xm[2, 0])
        self.lambda_history.append(self.lambda_k)

    def process(self, pos_measurements):
        """處理整個序列"""
        for z in pos_measurements:
            self.predict()
            self.update(z)
        return np.array(self.pos_history), np.array(self.vel_history), np.array(self.acc_history)