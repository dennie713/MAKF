import numpy as np
import matplotlib.pyplot as plt
import os

class PMatrixPlotter:
    def __init__(self, folder_path, save_jpg=1, save_png=0):
        """
        初始化 P 矩陣繪圖器，設定儲存路徑與畫布格式
        """
        self.folder_path = folder_path
        self.save_jpg = save_jpg
        self.save_png = save_png
        os.makedirs(self.folder_path, exist_ok=True)

    def plot_norm_trace(self, P_k_update_data, start_idx=0):
        """
        計算並繪製 P 矩陣的 Norm 與 Trace。
        """
        # print("==================== Plotting P Norm & Trace ====================")

        # ---------------------------------------------------------
        # 1. 向量化計算 (Vectorization)
        # ---------------------------------------------------------
        # 將 (N, 9) 的展平矩陣一次性轉換為 (N, 3, 3) 矩陣群
        P_matrices = np.array(P_k_update_data).reshape(-1, 3, 3)
        
        # 沿著最後兩個維度 (axis 1, 2) 同時計算所有矩陣的 Trace 與 Norm
        P_trace_data = np.trace(P_matrices, axis1=1, axis2=2)
        p_norm_data = np.linalg.norm(P_matrices, axis=(1, 2))

        # 檢查資料長度
        data_len = len(P_matrices)
        if start_idx >= data_len:
            print(f"警告：設定的起始索引 ({start_idx}) 大於資料長度 ({data_len})，無法繪圖。")
            return
            
        t = np.arange(start_idx, data_len, 1)

        # ---------------------------------------------------------
        # 2. 繪圖區
        # ---------------------------------------------------------
        plt.figure(figsize=(8, 6))

        # 繪製曲線 (若想看 Trace 可以把下面第一行解除註解)
        # plt.plot(t, P_trace_data[start_idx:], color='r', linestyle='-', linewidth=1, label='P_trace')
        plt.plot(t, p_norm_data[start_idx:], color='b', linestyle='-', linewidth=1, label='P_norm')

        plt.xlabel('Iteration (k)')
        plt.ylabel('Norm Value')
        plt.title('P Matrix Norm over Iterations')
        
        plt.legend()
        plt.tight_layout()

        # ---------------------------------------------------------
        # 3. 儲存圖片
        # ---------------------------------------------------------
        if self.save_png == 1:
            plt.savefig(os.path.join(self.folder_path, "P_trace_and_norm.png"), format="png", dpi=300)
        if self.save_jpg == 1:
            plt.savefig(os.path.join(self.folder_path, "P_trace_and_norm.jpg"), format="jpg", dpi=300)
        print(f"已儲存至：{self.folder_path}")
            
        # 如果需要彈出視窗顯示，把下方這行解除註解
        # plt.show()