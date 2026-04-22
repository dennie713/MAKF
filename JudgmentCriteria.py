import numpy as np
import matplotlib.pyplot as plt
import os

class ConvergenceAnalyzer:
    def __init__(self, N, threshold, use_norm=True, folder_path=None, save_jpg=1, save_png=0):
        """
        初始化收斂分析器
        :param N: 計算斜率的滑動視窗大小
        :param threshold: 判斷收斂的斜率閾值
        :param use_norm: 是否使用矩陣的 Norm 進行計算 (False 則使用 Trace)
        :param folder_path: 繪圖儲存路徑 (若只是即時運算可不填)
        :param save_jpg: 是否存 JPG
        :param save_png: 是否存 PNG
        """
        self.N = N
        self.threshold = threshold
        self.use_norm = use_norm
        self.folder_path = folder_path
        self.save_jpg = save_jpg
        self.save_png = save_png
        
        # 若有指定路徑，則確保資料夾存在
        if self.folder_path is not None:
            os.makedirs(self.folder_path, exist_ok=True)

    """以P值得Norm或Trace的斜率來判斷收斂，這樣不受單位或初始P矩陣大小影響"""
    # def evaluate_realtime(self, P_k_update_data):
    #     """
    #     即時判斷協方差矩陣是否收斂 (用於 AKF 迴圈內)。
    #     """
    #     if len(P_k_update_data) < self.N:
    #         return 0, 0.0
    #     # 1. 擷取最後 N 筆
    #     recent_P = P_k_update_data[-self.N:]
    #     # 2. 計算指標
    #     Y = []
    #     for P_flat in recent_P:
    #         P_mat = P_flat.reshape(3, 3)
    #         val = np.linalg.norm(P_mat) if self.use_norm else np.trace(P_mat)
    #         Y.append(val)     
    #     # 3. 計算斜率
    #     X = np.arange(1, self.N + 1)
    #     slope, intercept = np.polyfit(X, Y, 1) 
    #     # 4. 判斷收斂 (1: 收斂, 0: 未收斂)
    #     # output = 1 if slope > self.threshold else 0 
    #     output = 1 if abs(slope) < abs(self.threshold) else 0
        
    #     return output, slope

    # def get_all_slopes(self, P_k_update_data):
    # """
    # 批次計算所有的斜率 (用於事後畫圖)。
    # """
    # if len(P_k_update_data) < self.N:
    #     return []

    # # 預先算好所有指標
    # metric_data = []
    # for P_flat in P_k_update_data:
    #     P_mat = P_flat.reshape(3, 3)
    #     val = np.linalg.norm(P_mat) if self.use_norm else np.trace(P_mat)
    #     metric_data.append(val)

    # # 滑動視窗算斜率
    # slope_data = []
    # X = np.arange(1, self.N + 1)
    
    # for j in range(self.N, len(metric_data)):
    #     Y = metric_data[j-self.N : j]
    #     slope, intercept = np.polyfit(X, Y, 1)
    #     slope_data.append(slope)
        
    # return slope_data
    
    """以相鄰兩步的 P_Norm 誤差來判斷收斂，這樣不受單位或初始 P 矩陣大小影響"""
    def evaluate_realtime(self, P_k_update_data):
        """
        即時判斷協方差矩陣是否收斂 (改為比較相鄰兩步 P_Norm 的誤差)。
        """
        # 至少需要 2 筆資料才能計算誤差
        if len(P_k_update_data) < 2:
            return 0, 0.0

        # 1. 擷取「當前步」與「前一步」的 P 矩陣
        P_curr_flat = P_k_update_data[-1]
        P_prev_flat = P_k_update_data[-2]
        
        P_curr_mat = P_curr_flat.reshape(3, 3)
        P_prev_mat = P_prev_flat.reshape(3, 3)
        
        # 2. 計算 Norm 或 Trace
        val_curr = np.linalg.norm(P_curr_mat) if self.use_norm else np.trace(P_curr_mat)
        val_prev = np.linalg.norm(P_prev_mat) if self.use_norm else np.trace(P_prev_mat)
                
        # 3. 計算相鄰兩次的誤差 
        # -------------------------------------------------------------------
        # 【寫法 A：絕對誤差】(直接計算兩者差值的絕對值)
        # error = abs(val_curr - val_prev)
        # -------------------------------------------------------------------
        # -------------------------------------------------------------------
        # 【寫法 B：相對誤差】
        error = abs(val_curr - val_prev) / (abs(val_prev) + 1e-12)
        # -------------------------------------------------------------------
        
        output = 0 if error < self.threshold else 1

        return output, error

    def get_all_errors(self, P_k_update_data):
        """
        批次計算所有的斜率 (用於事後畫圖)。
        """
        if len(P_k_update_data) < self.N:
            return []

        # 預先算好所有指標
        metric_data = []
        for P_flat in P_k_update_data:
            P_mat = P_flat.reshape(3, 3)
            val = np.linalg.norm(P_mat) if self.use_norm else np.trace(P_mat)
            metric_data.append(val)

        # 滑動視窗算斜率
        error_data = []
        X = np.arange(1, self.N + 1)
        
        for j in range(self.N, len(metric_data)):
            Y = metric_data[j-self.N : j]
            error = abs(Y[-1] - Y[-2]) / (abs(Y[-2]) + 1e-12) # 計算相鄰兩步的誤差
            error_data.append(error)
            
        return error_data
    
    def plot(self, P_k_update_data):
        """
        計算斜率、儲存數據並繪製圖表。
        """
        if self.folder_path is None:
            print("未設定 folder_path，無法繪製與儲存斜率圖。")
            return

        # data = self.get_all_slopes(P_k_update_data)
        data = self.get_all_errors(P_k_update_data)
        # output_data = self.get_all_outputs(P_k_update_data)
        
        if not data:
            print("資料量不足，無法繪製斜率圖。")
            return
        # 儲存資料到 txt 檔
        txt_path = os.path.join(self.folder_path, 'error_data_all_AKF.txt')
        np.savetxt(txt_path, data, fmt='%.8e', delimiter='\t')
        print(f"已儲存至：{txt_path}")

        # 畫圖
        plt.figure(figsize=(8, 6))
        # plt.subplot(2, 1, 1)
        plt.plot(data, color='r', linestyle='-', linewidth=1, label='P_norm error')  
        plt.axhline(y=self.threshold, color='gray', linestyle='--', label=f'Threshold ({self.threshold})')
        plt.xlabel(f'Iteration (after initial {self.N})')
        plt.ylabel('Error Value')
        plt.title('P Matrix Norm Slope/Error over Iterations')
        plt.legend()

        # plt.subplot(2, 1, 2)
        # plt.plot(output_data, color='blue', linestyle='-', linewidth=3, label='Switching Status')
        # plt.xlabel(f'Iteration (after initial {self.N})')
        # plt.ylabel('0: Converged, 1: Not Converged')
        # plt.ylim(-0.5, 1.5)
        # plt.title('Switching Status over Iterations')
        # plt.legend()
        plt.tight_layout()
        
        # 存圖
        if self.save_png == 1:
            plt.savefig(os.path.join(self.folder_path, "Slope.png"), format="png", dpi=300)
        if self.save_jpg == 1:
            plt.savefig(os.path.join(self.folder_path, "Slope.jpg"), format="jpg", dpi=300)