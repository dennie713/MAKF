import numpy as np
import matplotlib.pyplot as plt
import os

class NISAnalyzer:
    def __init__(self, dof=1, folder_path=None, save_jpg=1, save_png=0):
        """
        初始化 NIS 分析器
        :param dof: 測量維度 (自由度)。因為你只量測位置(1維)，所以 dof=1。
        """
        self.nis_data = []
        self.dof = dof
        self.folder_path = folder_path
        self.save_jpg = save_jpg
        self.save_png = save_png
        
        # 自由度為 1 時，95% 信心水準的卡方分佈臨界值約為 3.84
        self.chi_square_95 = 3.84 

    def update(self, y, S):
        """
        計算單步的 NIS 值並記錄
        :param y: 新息 (Innovation / 殘差)
        :param S: 新息協方差矩陣 (Innovation Covariance)
        """
        # 確保格式可進行矩陣運算
        y_mat = np.atleast_1d(y)
        S_mat = np.atleast_2d(S)
        
        # 計算 NIS: y^T * S^-1 * y
        nis_val = (y_mat.T @ np.linalg.inv(S_mat) @ y_mat).item()
        
        self.nis_data.append(nis_val)
        return nis_val

    def plot_nis(self, method_name="AKF"):
        """繪製 NIS 曲線與信心閾值"""
        if not self.nis_data:
            print("沒有 NIS 數據可供繪製！")
            return
            
        plt.figure(figsize=(10, 5))
        plt.plot(self.nis_data, color='blue', linewidth=0.8, alpha=0.7, label='NIS Value')
        
        # 畫出 95% 信心水準的紅線 (3.84)
        plt.axhline(y=self.chi_square_95, color='red', linestyle='--', linewidth=2, label='95% Threshold (3.84)')
        
        # 美化圖表
        plt.ylim(0, max(10, np.percentile(self.nis_data, 99))) # 限制Y軸，避免被極端突波壓縮畫面
        plt.xlabel('Time Step')
        plt.ylabel('NIS')
        plt.title(f'Normalized Innovation Squared (NIS) - {method_name}')
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()

        # 儲存圖片
        if self.folder_path is not None:
            os.makedirs(self.folder_path, exist_ok=True)
            if self.save_png == 1:
                plt.savefig(os.path.join(self.folder_path, f"NIS_{method_name}.png"), format="png", dpi=300)
            if self.save_jpg == 1:
                plt.savefig(os.path.join(self.folder_path, f"NIS_{method_name}.jpg"), format="jpg", dpi=300)
                
        # 注意：不加 plt.show()，統一由你的 ResultPlotter.show_all() 顯示