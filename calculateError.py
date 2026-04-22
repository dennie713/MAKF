import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

class ErrorCalculator:
    def __init__(self, folder_path, save_jpg=1, save_png=0):
        """
        初始化誤差計算器
        :param folder_path: 圖片與數據儲存路徑
        """
        self.folder_path = folder_path
        self.save_jpg = save_jpg
        self.save_png = save_png
        os.makedirs(self.folder_path, exist_ok=True)

    @staticmethod
    def RMSE(y, y_true):
        """Calculate the Root Mean Square Error between true and predicted values."""
        return np.sqrt(np.mean((np.array(y).flatten() - np.array(y_true).flatten()) ** 2))

    @staticmethod
    def MAE(y, y_true):
        """Calculate the Mean Absolute Error between true and predicted values."""
        return np.mean(np.abs(np.array(y).flatten() - np.array(y_true).flatten()))

    def _compute_and_save_errors(self, ground_true_vel, ground_true_acc, vele, acce, 
                                 LSF_vele, LAE_acce, CFD_vele, CFD_acce, LSF28_vele, 
                                 LSF28_acce, BDE3_vele, TSE3_vele, TSE2_vele, 
                                 KF_vele, KF_acce, AKF_Paper_vele, AKF_Paper_acce, 
                                 suffix=""):
        """核心計算邏輯：計算所有誤差並建立 DataFrame"""
        
        # 1. 整理 RMSE 資料
        rmse_vel = [
            self.RMSE(vele, ground_true_vel),
            self.RMSE(LSF_vele, ground_true_vel),
            self.RMSE(LSF28_vele, ground_true_vel),
            self.RMSE(CFD_vele, ground_true_vel),
            self.RMSE(BDE3_vele, ground_true_vel),
            self.RMSE(TSE3_vele, ground_true_vel),
            self.RMSE(TSE2_vele, ground_true_vel),
            self.RMSE(KF_vele, ground_true_vel),
            self.RMSE(AKF_Paper_vele, ground_true_vel)
        ]
        
        rmse_acc = [
            self.RMSE(acce, ground_true_acc),
            self.RMSE(LSF28_acce, ground_true_acc),
            self.RMSE(LAE_acce, ground_true_acc),
            self.RMSE(CFD_acce, ground_true_acc),
            self.RMSE(KF_acce, ground_true_acc),
            self.RMSE(AKF_Paper_acce, ground_true_acc)
        ]

        # 2. 整理 MAE 資料
        mae_vel = [
            self.MAE(vele, ground_true_vel),
            self.MAE(LSF_vele, ground_true_vel),
            self.MAE(LSF28_vele, ground_true_vel),
            self.MAE(CFD_vele, ground_true_vel),
            self.MAE(BDE3_vele, ground_true_vel),
            self.MAE(TSE3_vele, ground_true_vel),
            self.MAE(TSE2_vele, ground_true_vel),
            self.MAE(KF_vele, ground_true_vel),
            self.MAE(AKF_Paper_vele, ground_true_vel)
        ]
        
        mae_acc = [
            self.MAE(acce, ground_true_acc),
            self.MAE(LSF28_acce, ground_true_acc),
            self.MAE(LAE_acce, ground_true_acc),
            self.MAE(CFD_acce, ground_true_acc),
            self.MAE(KF_acce, ground_true_acc),
            self.MAE(AKF_Paper_acce, ground_true_acc)
        ]

        # 建立一個字典把算好的數據包裝起來，方便傳給畫圖函式
        error_results = {
            'RMSE_vel': rmse_vel, 'RMSE_acc': rmse_acc,
            'MAE_vel': mae_vel, 'MAE_acc': mae_acc
        }
        
        # 這裡保留你原本儲存 Excel 的邏輯 (被註解掉的)
        # error_data = {"Method": [...], "Type": [...], "Value": [...]}
        # df = pd.DataFrame(error_data)
        # df.to_excel(f"{self.folder_path}/error_results{suffix}.xlsx", index=False)
        
        return error_results

    def _plot_error_bars(self, error_results, is_stable=False):
        """核心繪圖邏輯：畫出 2x2 的長條圖"""
        
        title_suffix = " -after stabilization" if is_stable else ""
        file_suffix = "_穩定後" if is_stable else ""
        
        plt.figure(figsize=(10, 7))
        plt.suptitle(f"RMSE and MAE Result{title_suffix}", fontsize=14, fontweight='bold')
        
        # 定義 X 軸標籤與顏色
        x_vel = ['AKF', 'LSF14', 'LSF28', 'CFD MA', 'BDE3', 'TSE3', 'TSE2', 'KF', 'AKF_Paper']
        x_acc = ['AKF', 'LSF28', 'LAE', 'CFD MA', 'KF', 'AKF_Paper']
        
        # 為了配合你原圖只有畫 6 個柱子，我們擷取前幾個要畫的
        x_plot = ['AKF', 'LSF14', 'LSF28', 'CFD MA', 'KF', 'AKF_Paper']
        c_plot = ['red', 'skyblue', 'orange', 'green', 'purple', 'pink']
        
        # 輔助函式：畫單一子圖
        def draw_bar_subplot(position, title, y_label, x_labels, data, colors):
            plt.subplot(2, 2, position)
            plt.title(title)
            # 你的原始程式碼中，Velocity 畫了 6 個方法，Acceleration 也畫了 6 個方法
            # 這裡我們只抓你需要顯示的特定幾項 (對應 indices)
            if 'Vel' in title:
                # AKF, LSF14, LSF28, CFD, KF, AKF_Paper -> index 0, 1, 2, 3, 7, 8
                plot_data = [data[0], data[1], data[2], data[3], data[7], data[8]]
            else:
                # AKF, LAE, LSF28, CFD, KF, AKF_Paper -> index 0, 2, 1, 3, 4, 5
                plot_data = [data[0], data[2], data[1], data[3], data[4], data[5]]
                
            bars = plt.bar(x_plot, plot_data, color=colors, width=0.2)
            for bar in bars:
                yval = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.8f}', 
                         ha='center', va='bottom', fontsize=10, fontweight='bold')
            plt.xticks(x_plot, x_plot)
            plt.xlabel('Method')
            plt.ylabel(y_label)

        # 畫四張圖
        draw_bar_subplot(1, "Vel RMSE Result", "rad/s", x_plot, error_results['RMSE_vel'], c_plot)
        draw_bar_subplot(2, "Acc RMSE Result", "rad/s^2", x_plot, error_results['RMSE_acc'], c_plot)
        draw_bar_subplot(3, "Vel MAE Result", "rad/s", x_plot, error_results['MAE_vel'], c_plot)
        draw_bar_subplot(4, "Acc MAE Result", "rad/s^2", x_plot, error_results['MAE_acc'], c_plot)

        plt.tight_layout()
        
        # 存圖
        if self.save_png == 1:
            plt.savefig(f"{self.folder_path}/AKF誤差比較{file_suffix}.png", format="png", dpi=300)
        if self.save_jpg == 1:
            plt.savefig(f"{self.folder_path}/AKF誤差比較{file_suffix}.jpg", format="jpg", dpi=300)

    def evaluate_all(self, ground_true_vel, ground_true_acc, vele, acce, 
                     LSF_vele, LAE_acce, CFD_vele, CFD_acce, LSF28_vele, 
                     LSF28_acce, BDE3_vele, TSE3_vele, TSE2_vele, 
                     KF_vele, KF_acce, AKF_Paper_vele, AKF_Paper_acce):
        """
        對外公開的接口：計算整體誤差並畫圖 (對應原本的 calError)
        """
        results = self._compute_and_save_errors(
            ground_true_vel, ground_true_acc, vele, acce, LSF_vele, LAE_acce, 
            CFD_vele, CFD_acce, LSF28_vele, LSF28_acce, BDE3_vele, TSE3_vele, TSE2_vele, 
            KF_vele, KF_acce, AKF_Paper_vele, AKF_Paper_acce
        )
        self._plot_error_bars(results, is_stable=False)
        
        # 🌟 儲存為 CSV 格式 (整體誤差)
        self.save_results(results, filename="error_summary_all.csv")

    def evaluate_stable(self, ground_true_vel, ground_true_acc, vele, acce, 
                        LSF_vele, LAE_acce, CFD_vele, CFD_acce, LSF28_vele, 
                        LSF28_acce, BDE3_vele, TSE3_vele, TSE2_vele, 
                        KF_vele, KF_acce, AKF_Paper_vele, AKF_Paper_acce, 
                        stable_start_idx=600):
        """
        對外公開的接口：計算穩定後的誤差並畫圖 (對應原本的 calError2)
        """
        results = self._compute_and_save_errors(
            ground_true_vel[stable_start_idx:], ground_true_acc[stable_start_idx:], 
            vele[stable_start_idx:], acce[stable_start_idx:], 
            LSF_vele[stable_start_idx:], LAE_acce[stable_start_idx:], 
            CFD_vele[stable_start_idx:], CFD_acce[stable_start_idx:], 
            LSF28_vele[stable_start_idx:], LSF28_acce[stable_start_idx:], 
            BDE3_vele[stable_start_idx:], TSE3_vele[stable_start_idx:], TSE2_vele[stable_start_idx:], 
            KF_vele[stable_start_idx:], KF_acce[stable_start_idx:], 
            AKF_Paper_vele[stable_start_idx:], AKF_Paper_acce[stable_start_idx:]
        )
        self._plot_error_bars(results, is_stable=True)
        
        # 🌟 儲存為 CSV 格式 (穩定後誤差)
        self.save_results(results, filename="error_summary_after_stable.csv")
        print(f"已儲存至：{self.folder_path}")

    def save_results(self, error_results, filename="error_summary.csv"):
        """
        將誤差數據整理成表格並存成 csv
        """
        # 1. 建立標籤對應表
        vel_methods = ['AKF', 'LSF14', 'LSF28', 'CFD_MA', 'BDE3', 'TSE3', 'TSE2', 'KF', 'AKF_Paper']
        acc_methods = ['AKF', 'LSF28', 'LAE', 'CFD_MA', 'KF', 'AKF_Paper']
        
        records = []
        
        # 2. 將所有數據轉換為 {Method, Metric, Value} 的長表格格式
        for m, val in zip(vel_methods, error_results['RMSE_vel']):
            records.append({'Method': m, 'Metric': 'RMSE_vel', 'Value': val})
        for m, val in zip(vel_methods, error_results['MAE_vel']):
            records.append({'Method': m, 'Metric': 'MAE_vel', 'Value': val})
            
        for m, val in zip(acc_methods, error_results['RMSE_acc']):
            records.append({'Method': m, 'Metric': 'RMSE_acc', 'Value': val})
        for m, val in zip(acc_methods, error_results['MAE_acc']):
            records.append({'Method': m, 'Metric': 'MAE_acc', 'Value': val})
            
        # 3. 使用 Pandas 進行樞紐轉換
        df = pd.DataFrame(records)
        pivot_df = df.pivot(index='Method', columns='Metric', values='Value')
        pivot_df = pivot_df[['RMSE_vel', 'MAE_vel', 'RMSE_acc', 'MAE_acc']]
        
        # 4. 儲存為逗號分隔的 CSV 檔案
        filepath = os.path.join(self.folder_path, filename)
        
        # 🌟 將 sep='\t' 改為 sep=','
        pivot_df.to_csv(filepath, sep=',', float_format='%.8e')
        