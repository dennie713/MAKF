import numpy as np
import time
from KalmanMatricesConfig import KalmanMatrices

class StandardKF:
    def __init__(self, params, mode, Q=None):
        """
        完全獨立的標準卡爾曼濾波器
        """
        self.dt = params['dt']
        
        self.A = np.array([[1, self.dt, 0.5 * self.dt**2],
                           [0, 1, self.dt],
                           [0, 0, 1]])
        self.C = np.array([[1, 0, 0]]) 
        
        self.xm = np.zeros((3, 1)) 
        matrix_manager = KalmanMatrices(mode)
        self.Pm, default_Q, self.R = matrix_manager.get_matrices()
        
        # 如果外面有傳 Q 進來就用外面的，沒有就用管理器給的
        self.Q = Q if Q is not None else default_Q
        
        # 4. 建立儲存歷史資料的清單 (名稱需與 DataProcessor 期望的一致)
        self.Pos_data = []
        self.pose = []
        self.vele = []
        self.acce = []
        self.P_list = []
        
        # 這些是為了給 ResultPlotter 畫圖用的變數 (防呆用)
        self.Q_pos = []
        self.Q_vel = []
        self.Q_acc = []
        self.Q_data_all = []
        self.P_k_update_data = []
        self.vel_pred_data_history = []
        self.acc_pred_data_history = []

    def process(self, Pos_array):
        """執行標準卡爾曼濾波核心運算"""
        start_time = time.time()
        
        for i, z in enumerate(Pos_array):
            self.Pos_data.append(z)
            
            # ==========================================
            # 1. 時間更新 (Time Update / Predict)
            # ==========================================
            xp = self.A @ self.xm
            Pp = self.A @ self.Pm @ self.A.T + self.Q
            
            # ==========================================
            # 2. 測量更新 (Measurement Update / Correct)
            # ==========================================
            # 計算殘差 (Innovation)
            y = z - (self.C @ xp)
            
            # 計算創新協方差 (Innovation Covariance)
            S = self.C @ Pp @ self.C.T + self.R
            
            # 計算卡爾曼增益 (Kalman Gain)
            Km = Pp @ self.C.T @ np.linalg.inv(S)
            
            # 更新狀態與後驗誤差協方差
            self.xm = xp + Km @ y
            self.Pm = (np.eye(3) - Km @ self.C) @ Pp
            
            # ==========================================
            # 3. 儲存結果 (供外部取用畫圖)
            # ==========================================
            self.pose.append(self.xm[0, 0])
            self.vele.append(self.xm[1, 0])
            self.acce.append(self.xm[2, 0])
            self.P_list.append(self.Pm.copy())
            self.P_k_update_data.append(self.Pm.flatten())
            
            # Q 矩陣是固定的，直接紀錄
            self.Q_pos.append(self.Q[0, 0])
            self.Q_vel.append(self.Q[1, 1])
            self.Q_acc.append(self.Q[2, 2])
            self.Q_data_all.append(self.Q.flatten())
            
            # 標準 KF 沒有預測速度，塞 0 給畫圖程式防呆
            self.vel_pred_data_history.append(0)
            self.acc_pred_data_history.append(0)

        # 結算運算時間
        total_time = time.time() - start_time
        data_count = len(Pos_array)
        # print("==================== Standard KF Time ====================")
        # print(f"總執行時間：{total_time:.4f} 秒 | 處理資料量：{data_count} 筆")
        # print(f"平均單筆運算時間：{total_time/data_count:.6f} 秒/筆")

        # （可選）如果你原本架構依賴 process 回傳數值，可以加這行
        return self.pose, self.vele, self.acce