import numpy as np
import time
from JudgmentCriteria import ConvergenceAnalyzer
from other_methods import LAE
from KalmanMatricesConfig import KalmanMatrices
from NISAnalyzer import NISAnalyzer

class BaseAKF:
    def __init__(self, params, adaptive_switch):
        self.nis_analyzer = NISAnalyzer()
        # 1. 參數初始化
        self.N = params['n'] # Q值自適應窗口
        self.N1 = params['n1']
        self.N2 = params['n2']
        self.dt = params['dt']

        # 宣告位置、速度、加速度求 Q 需要用到的暫存陣列
        self.u_p_values = []
        self.u_v_values = []
        self.u_a_values = []
        self.delta_x_values_pos = []
        self.delta_x_values_vel = []
        self.delta_x_values_acc = []
        
        # 2. 系統矩陣初始化
        self.A = np.array([[1, self.dt, 0.5*self.dt**2],
                           [0, 1, self.dt],
                           [0, 0, 1 ]])
        self.C = np.array([[1, 0, 0]]) 
        matrix_manager = KalmanMatrices(mode=params['initial_params1'])
        self.Pm, self.Q, self.R = matrix_manager.get_matrices()
        
        # 3. 狀態變數初始化
        self.xm = np.zeros((3, 1))
        self.Wt = 0
        self.s = 0 # 0:預測實際值 ; 1:預測誤差值
        
        # 4. 歷史資料儲存 (將原本的一大堆 list 變成 self 的屬性)
        self.Pos_data = []
        self.pose, self.vele, self.acce = [], [], []
        self.Q_pos, self.Q_vel, self.Q_acc = [], [], []
        self.Q_data_all = []
        self.P_list = []
        self.vel_pred_data_history = [] # 儲存預測出的速度
        self.acc_pred_data_history = [] # 儲存預測出的加速度
        self.scale = (1/self.dt)/100
        # ... (其他需要儲存的 list 也都在這裡宣告) ...

        # 5. 新增：斜率判斷與切換機制所需的變數
        self.P_k_update_data = []
        self.criteria_data = []
        self.slope_data = []
        self.num_of_criteria = params['num_of_criteria']
        self.threshold = params['threshold']
        self.criteria = 1 # 預設為 1 (未收斂)，當斜率判斷機制觸發時會切換為 0 (收斂)
        self.start_adaptive_switch = params['start_adaptive_switch']
        self.adaptive_switch = adaptive_switch #params['adaptive_switch']
        self.convergence_analyzer = ConvergenceAnalyzer(
            N=self.num_of_criteria, 
            threshold=self.threshold, 
            use_norm=True
        )

    def process(self, Pos_array):
        """主迴圈：處理所有的位置測量值"""
        star_time = time.time()
        
        for i, z in enumerate(Pos_array):
            self.Pos_data.append(z)
            
            # --- 1. 卡爾曼濾波預測與更新 ---
            Pp = np.dot(np.dot(self.A, self.Pm), self.A.T) + self.Q
            xp = np.dot(self.A, self.xm) + self.Wt
            # Km = np.dot(Pp, self.C.T) / (np.dot(np.dot(self.C, Pp), self.C.T) + self.R)
            S = np.dot(np.dot(self.C, Pp), self.C.T) + self.R
            Km = np.dot(Pp, self.C.T) / S
            y = (z - np.dot(self.C, xp))
            # y 和 S 交給 NIS 分析器去紀錄
            self.nis_analyzer.update(y, S)

            self.xm = xp + np.dot(Km, y)
            self.Pm = np.dot((np.eye(3) - np.dot(Km, self.C)), Pp)
            
            # --- 2. 斜率判斷與切換機制 (Switching) ---
            self.P_k_update_data.append(self.Pm.flatten())

            """以下是「每筆皆判斷」的寫法"""
            if i >= self.start_adaptive_switch and self.adaptive_switch == 1: # 判斷斜率是否收斂 (1:判斷, 0:不判斷)
                self.criteria, slope = self.convergence_analyzer.evaluate_realtime(self.P_k_update_data)          
                if self.criteria == 0 and not hasattr(self, 'has_printed_converge'):
                    print(f"\n[機制觸發] AKF 在第 {i} 步收斂並凍結 Q 值！當下斜率/誤差：{slope:.4e}")
                    self.has_printed_converge = True
            else:
                # 【開關關閉或還沒到啟動步數】：給予預設值
                # criteria = 1 代表保持 AKF 啟動；slope 給 0.0 墊檔
                self.criteria = 1 
                slope = 0.0

            """以下是「永久凍結機制」的寫法"""
            # # 建立一個變數來記錄是否已經「永久凍結」 (只在迴圈第一步初始化)
            # if not hasattr(self, 'is_permanently_frozen'):
            #     self.is_permanently_frozen = False 
            # if i >= self.start_adaptive_switch and self.adaptive_switch == 1:
            #     # 🌟 如果「還沒」被永久凍結，才去耗費運算資源呼叫判斷函式
            #     if not self.is_permanently_frozen:
            #         self.criteria, error_val = self.convergence_analyzer.evaluate_realtime(self.P_k_update_data)
            #         # 如果這次算出來發現收斂了 (criteria == 1)，立刻觸發永久鎖定！
                    # if self.criteria == 0:
                    #     print(f"\n[機制觸發] 第 {i} 步進入穩態，Q 值【永久凍結】！從此不再判斷！(誤差: {error_val:.4e})")
                    #     self.is_permanently_frozen = True
            #     else:
            #         # 🌟 如果已經永久凍結了，就直接強制設定為收斂狀態 (不計算)
            #         self.criteria = 0
            #         error_val = 0.0 # 凍結後的誤差紀錄給 0

            self.criteria_data.append(self.criteria)

            """根據判斷結果，決定是否要更新 Q 矩陣 (Adaptive)"""
            if self.criteria == 1: 
                if not getattr(self, 'is_adapting', False):
                    print(f"\n[AKF 啟動] 第 {i} 步：偵測到動態變化，開始【動態更新 Q 值】！")
                    self.is_adapting = True # 鎖上狀態，避免下一步重複印出
                # --- 3 & 4. 未收斂：執行 Q 值自適應 ---
                self._adapt_Q_position(i, z, xp, Km, Pp)
                vel_pred, acc_pred = self.estimate_kinematics(i, z) 
                self._adapt_Q_vel_acc(i, vel_pred, acc_pred, xp, Km, Pp)   
            else: 
                # 🌟 加入狀態切換提示：如果前一步還在更新，現在收斂了，就印出來！
                if getattr(self, 'is_adapting', True):
                    print(f"\n[AKF 休眠] 第 {i} 步：系統進入穩態，【停止更新】並凍結 Q 值！")
                    self.is_adapting = False # 解開狀態
                # --- 已收斂：停止更新 Q，保持最後一次的狀態 ---
                vel_pred, acc_pred = 0, 0 
                # 關鍵防呆：為了維持歷史陣列長度一致，還是要把目前的 Q 值塞進 list 裡
                self.Q_pos.append(self.Q[0, 0])
                self.Q_vel.append(self.Q[1, 1])
                self.Q_acc.append(self.Q[2, 2])
                self.Q_data_all.append(self.Q.flatten())   
            # --- 5. 儲存該 step 的資料 (這段只能出現一次！) ---
            self.pose.append(self.xm[0, 0])
            self.vele.append(self.xm[1, 0])
            self.acce.append(self.xm[2, 0])
            self.P_list.append(self.Pm.copy())
            self.vel_pred_data_history.append(vel_pred)
            self.acc_pred_data_history.append(acc_pred)
            
        # ==========================================
        # 迴圈結束後，計算總時間與平均時間
        # ==========================================
        end_time = time.time()
        total_time = end_time - star_time
        data_count = len(Pos_array)  # 取得實際跑了幾筆資料
        avg_time = total_time / data_count
        
        print("\n==================== Processing Time ====================")
        print(f"總執行時間：{total_time:.4f} 秒 | 處理資料量：{data_count} 筆")
        # print(f"處理資料量：{data_count} 筆")
        # 因為一筆的時間通常很小(例如 0.0001 秒)，所以建議小數點取到 6 位
        print(f"平均單筆運算時間：{avg_time:.6f} 秒/筆") 
        print(f"\n最終 Q 矩陣：\n{repr(self.Q)}")

    def _adapt_Q_position(self, i, z, xp, Km, Pp):
        """位置的 Q 值自適應演算法 (共用)"""
        
        ## 求M
        u_p = float(z - self.xm[0]) # 實際值-卡爾曼估測值 (對應原本的 Pos[i] - xm[0])
        self.u_p_values.append(u_p)

        # 這裡直接用 self.u_p_values 來計算平方
        u_sqr = [val**2 for val in self.u_p_values]
        # 完全保留你原本的邏輯：M = sum(u_sqr[:i])/(i+1)
        self.M = sum(u_sqr[:i]) / (i + 1)

        ## 求G_telda (你原本程式碼中最後使用的是 Pp[0][0] + R)
        Y1 = Pp[0, 0] + self.R
        G_tel1 = float((Km[0] ** 2) * Y1)
        
        ## 求G_hat
        delta_x = float(self.xm[0] - xp[0]) # x - x-
        self.delta_x_values_pos.append(delta_x)
        
        m = i + 1
        delta_x_values_sqr_pos = [val**2 for val in self.delta_x_values_pos]
        
        start_idx = max(0, m - self.N)
        G_hat1 = sum(delta_x_values_sqr_pos[start_idx:m]) / self.N
        
        ## 求S
        a = 1.0
        S = np.maximum(a, G_hat1 / G_tel1)
        
        ## 求Q_hat
        Q_hat = S * self.M 
        self.Q[0, 0] = Q_hat
        
        # 把算出來的 Q 存入歷史紀錄中 (如果需要的話)
        self.Q_pos.append(self.Q[0, 0])

    def _adapt_Q_vel_acc(self, i, vel_pred, acc_pred, xp, Km, Pp):
            """利用預測出的速度與加速度，更新 Q 矩陣 (共用)"""
            
            ##########################################################################################################
            ################                               速度求Q                               #####################
            ##########################################################################################################
            
            ## 求M
            if self.s == 0:
                u_v = float(vel_pred - self.xm[1]) # OLS/GLS/BSpline/GPR fusion
            elif self.s == 1:
                u_v = float(vel_pred)
                
            self.u_v_values.append(u_v)
            
            u_sqr_v = [val**2 for val in self.u_v_values]
            M_vel = sum(u_sqr_v[:i]) / (i + 1)
            # 2. 計算瞬時誤差與歷史平均的「無因次比率」
            instant_u_sqr_v = u_v ** 2
            ratio_vel = instant_u_sqr_v / (M_vel + 1e-8)
            # 3. 設定動態倍率：
            # 速度的突波不如加速度暴力，建議上限設在 10.0 ~ 50.0 之間即可
            scale_vel = np.clip(ratio_vel, 1.0, 1/self.dt)
            # print(f"Step {i}: ratio_vel={ratio_vel:.4e}, scale_vel={scale_vel:.4e}")
            M_vel = M_vel * self.scale  #1e1  # 依照原程式碼保留的縮放係數

            ## 求G_tel
            Y2 = Pp[1, 1] + self.R
            G_tel2 = float((Km[1] ** 2) * Y2)

            ## 求G_hat
            delta_x_v = float(self.xm[1] - xp[1]) # x - x-
            self.delta_x_values_vel.append(delta_x_v)
            
            m = i + 1
            delta_x_values_sqr_vel = [val**2 for val in self.delta_x_values_vel]
            start_idx_v = max(0, m - self.N)
            G_hat2 = sum(delta_x_values_sqr_vel[start_idx_v:m]) / self.N

            ## 求S
            b = 1.0
            S_vel = np.maximum(b, G_hat2 / G_tel2)

            ## 求Q_hat
            Q_hat_vel = S_vel * M_vel
            self.Q[1, 1] = Q_hat_vel
            
            # 紀錄歷史 Q 值
            self.Q_vel.append(self.Q[1, 1])


            ##########################################################################################################
            ################                              加速度求Q                               #####################
            ##########################################################################################################
            
            ## 求M
            if self.s == 0:
                u_a = float(acc_pred - self.xm[2]) # OLS/GLS/BSpline/GPR fusion
            elif self.s == 1:
                u_a = float(acc_pred)
                
            self.u_a_values.append(u_a)
            
            u_sqr_a = [val**2 for val in self.u_a_values]
            M_acc = sum(u_sqr_a[:i]) / (i + 1)
            # 2. 計算瞬時誤差與歷史平均的「無因次比率」
            instant_u_sqr_a = u_a ** 2
            ratio_acc = instant_u_sqr_a / (M_acc + 1e-8)
            # 3. 設定動態倍率：
            # 速度的突波不如加速度暴力，建議上限設在 10.0 ~ 50.0 之間即可
            scale_acc = np.clip(ratio_acc, 1.0, 1/(self.dt**2))
            # print(f"Step {i}: ratio_acc={ratio_acc:.4e}, scale_acc={scale_acc:.4e}")
            M_acc = M_acc * (self.scale)**2 #1e2 # 依照原程式碼註解保留：M越小越平滑，越大追越準

            ## 求G_telda
            Y3 = Pp[2, 2] + self.R
            G_tel3 = float((Km[2] ** 2) * Y3)

            ## 求G_hat
            delta_x_a = float(self.xm[2] - xp[2]) # x - x-
            self.delta_x_values_acc.append(delta_x_a)
            
            delta_x_values_sqr_acc = [val**2 for val in self.delta_x_values_acc]
            start_idx_a = max(0, m - self.N)
            G_hat3 = sum(delta_x_values_sqr_acc[start_idx_a:m]) / self.N

            ## 求S
            c = 1.0
            S_acc = np.maximum(c, G_hat3 / G_tel3) 
            
            ## 求Q_hat
            Q_hat_acc = S_acc * M_acc
            self.Q[2, 2] = Q_hat_acc
            
            # 紀錄歷史 Q 值
            self.Q_acc.append(self.Q[2, 2])
            
            # 將該 step 完整的 Q 矩陣攤平儲存
            self.Q_data_all.append(self.Q.flatten())

    def estimate_kinematics(self, i, z):
            """
            【核心差異點】
            這個函式負責預測當前的速度與加速度。
            在基礎類別中不實作，強迫子類別必須提供具體的演算法。
            """
            raise NotImplementedError("子類別必須實作 estimate_kinematics 方法！")