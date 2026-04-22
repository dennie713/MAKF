import matplotlib.pyplot as plt
import numpy as np

class ResultPlotter:
    def __init__(self, results_dict, params_dict):
        """
        接收運算結果字典 (results_dict) 和設定參數字典 (params_dict)
        """
        # 修正：將傳入的結果存入 self.results
        self.results = results_dict
        self.params = params_dict
        
        self.dt = params_dict.get('dt', 0.001)
        self.total_time = params_dict.get('total_time', 5.0)
        self.folder_path1 = params_dict.get('folder_path1', 'all_results/pics/test')
        self.save_png = params_dict.get('save_png', 0)
        self.save_jpg = params_dict.get('save_jpg', 1)
        
        # 為了讓後面的 plot 函式能抓到資料，將常用資料從 results 字典取出
        # 這裡要確保名稱與 DataProcessor.py 存放進去的一致
        self.x_true_data_noise = self.results.get('x_true_data_noise')
        self.true_pos = self.results.get('true_pos')
        self.filtered_CFD_vele = self.results.get('filtered_CFD_vele')
        self.filtered_CFD_acce = self.results.get('filtered_CFD_acce')

    # 畫出回歸方法的結果   
    def plot_regression_result(self):
        """畫出回歸結果 (對應原程式碼 CFD by Q 部分)"""
        plt.figure(figsize=(8, 6))
        plt.subplot(3, 1, 1) 
        plt.suptitle("Regression Result", fontsize=14, fontweight='bold')
        plt.plot(self.x_true_data_noise, "black", label="True Pos", linewidth=1)
        plt.xlabel("t")
        plt.ylabel("pos")
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.18, 0.5)).get_frame().set_visible(False)
        
        plt.subplot(3, 1, 2) 
        plt.plot(self.filtered_CFD_vele[:], "black", label="Ground Truth", linewidth=1)
        # plt.plot(self.results['LSF_vele'][:], "purple", label="LSF Vel", linewidth=1)
        plt.plot(self.results['vel1_values'][:], "blue", label="Vel by Regression Model", linewidth=1)
        if self.params['SecondAKF'] == 1:
            plt.plot(self.results['vel2_values'][:], "red", label="Vel by Regression Model", linewidth=1, linestyle="--")
        plt.xlabel("t")
        plt.ylabel("vel")
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.18, 0.5)).get_frame().set_visible(False)
        
        plt.subplot(3, 1, 3)
        plt.plot(self.filtered_CFD_acce[:], "black", label="Ground Truth", linewidth=1)
        # plt.plot(self.results['LAE_acce'][:], "purple", label="LAE Acc", linewidth=1)
        plt.plot(self.results['acc1_values'][:], "blue", label="Acc by Regression Model", linewidth=1)
        if self.params['SecondAKF'] == 1:
            plt.plot(self.results['acc2_values'][:], "red", label="Acc by Regression Model", linewidth=1, linestyle="--")
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.18, 0.5)).get_frame().set_visible(False)
        plt.xlabel("t")
        plt.ylabel("acc")
        plt.tight_layout()
        
        if self.save_png == 1:
            plt.savefig(f"{self.folder_path1}/回歸結果.png", format="png", dpi=300)
        if self.save_jpg == 1:
            plt.savefig(f"{self.folder_path1}/回歸結果.jpg", format="jpg", dpi=300)
    
    # 畫出akf與其他方法估測結果比較
    def plot_akf_comparison(self, stable_idx):
        """畫出 AKF 與其他方法的比較"""
        data_len = len(self.results['pose'])
        t = np.arange(0, data_len , 1)
        plt.figure(figsize=(8, 6))
        plt.suptitle("AKF compare with other methods", fontsize=14, fontweight='bold')
        
        # pos
        plt.subplot(3, 1, 1)
        plt.plot(t, self.results['KF_pose'], "orange", label="KF", linewidth=1)
        plt.plot(t, self.results['AKF_Paper_pose'], "purple", label="Paper Method", linewidth=1)
        plt.plot(t, self.results['pose'], "red", label="Proposed Method", linewidth=1)
        if self.params['SecondAKF'] == 1:
            plt.plot(t, self.results['AKF2_pose'], "lime", label="Proposed Method 2", linewidth=1, linestyle="--")
        plt.plot(t, self.true_pos, "black", label="Ground Truth", linewidth=1)
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
        plt.xlabel("t")
        plt.ylabel("Position")

        # vel
        plt.subplot(3, 1, 2)
        plt.plot(t, self.results['CFD_ma_vele'], "cyan", label="CFD MA", linewidth=1)
        plt.plot(t, self.results['LSF28_vele'], "green", label="LSF28", linewidth=1)
        plt.plot(t, self.results['LSF_vele'], "blue", label="LSF14", linewidth=1)
        plt.plot(t, self.results['KF_vele'], "orange", label="KF", linewidth=1)
        plt.plot(t, self.results['AKF_Paper_vele'], "purple", label="Paper Method", linewidth=1)
        plt.plot(t, self.results['vele'], "red", label="Proposed Method", linewidth=1)
        if self.params['SecondAKF'] == 1:
            plt.plot(t, self.results['AKF2_vele'], "lime", label="Proposed Method 2", linewidth=1, linestyle="--")
        plt.plot(t, self.filtered_CFD_vele, "black", label="Ground Truth", linewidth=1)
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
        plt.xlabel("t")
        plt.ylabel("Velocity")

        # acc
        plt.subplot(3, 1, 3)
        plt.plot(t, self.results['LSF28_acce'], "green", label="LSF28", linewidth=1)
        plt.plot(t, self.results['CFD_ma_acce'], "cyan", label="CFD MA", linewidth=1)
        plt.plot(t, self.results['LAE_acce'], "blue", label="LAE", linewidth=1)
        plt.plot(t, self.results['KF_acce'], "orange", label="KF", linewidth=1)
        plt.plot(t, self.results['AKF_Paper_acce'], "purple", label="Paper Method", linewidth=1)
        plt.plot(t, self.results['acce'], "red", label="Proposed Method", linewidth=1)
        if self.params['SecondAKF'] == 1:
            plt.plot(t, self.results['AKF2_acce'], "lime", label="Proposed Method 2", linewidth=1, linestyle="--")
        plt.plot(t, self.filtered_CFD_acce, "black", label="Ground Truth", linewidth=1)
        plt.xlabel("t")
        plt.ylabel("Acceleration")
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
        plt.tight_layout()
        
        if self.save_png == 1:
            plt.savefig(f"{self.folder_path1}/AKF比較.png", format="png", dpi=300)
        if self.save_jpg == 1:
            plt.savefig(f"{self.folder_path1}/AKF比較.jpg", format="jpg", dpi=300)
        
        # --------------------------------- 2. 取穩定後的數據 --------------------------------- #
        # 確保資料夠長才畫穩定後的圖
        # data_len = len(self.results['pose'])
        data_len = stable_idx + 500
        if data_len > stable_idx:
            t_stable = np.arange(0, data_len - stable_idx, 1)
            plt.figure(figsize=(8, 6))
            plt.suptitle("AKF compare with other methods -after stablization", fontsize=14, fontweight='bold')
            
            # pos
            plt.subplot(3, 1, 1)
            plt.plot(t_stable, self.results['KF_pose'][stable_idx:data_len], "orange", label="KF", linewidth=1)
            plt.plot(t_stable, self.results['AKF_Paper_pose'][stable_idx:data_len], "purple", label="Paper Method", linewidth=1)
            plt.plot(t_stable, self.results['pose'][stable_idx:data_len], "red", label="Proposed Method", linewidth=1)
            if self.params['SecondAKF'] == 1:
                plt.plot(t_stable, self.results['AKF2_pose'][stable_idx:data_len], "lime", label="Proposed Method 2", linewidth=1, linestyle="--")
            plt.plot(t_stable, self.true_pos[stable_idx:data_len], "black", label="Ground Truth", linewidth=1)
            plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
            plt.xlabel("t")
            plt.ylabel("Position")

            # vel
            plt.subplot(3, 1, 2)
            plt.plot(t_stable, self.results['CFD_ma_vele'][stable_idx:data_len], "cyan", label="CFD MA", linewidth=1)
            plt.plot(t_stable, self.results['LSF28_vele'][stable_idx:data_len], "green", label="LSF28", linewidth=1)
            plt.plot(t_stable, self.results['LSF_vele'][stable_idx:data_len], "blue", label="LSF14", linewidth=1)
            plt.plot(t_stable, self.results['KF_vele'][stable_idx:data_len], "orange", label="KF", linewidth=1)
            plt.plot(t_stable, self.results['AKF_Paper_vele'][stable_idx:data_len], "purple", label="Paper Method", linewidth=1)
            plt.plot(t_stable, self.results['vele'][stable_idx:data_len], "red", label="Proposed Method", linewidth=1)
            if self.params['SecondAKF'] == 1:
                plt.plot(t_stable, self.results['AKF2_vele'][stable_idx:data_len], "lime", label="Proposed Method 2", linewidth=1, linestyle="--")
            plt.plot(t_stable, self.filtered_CFD_vele[stable_idx:data_len], "black", label="Ground Truth", linewidth=1)
            plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
            plt.xlabel("t")
            plt.ylabel("Velocity")

            # acc
            plt.subplot(3, 1, 3)
            plt.plot(t_stable, self.results['LSF28_acce'][stable_idx:data_len], "green", label="LSF28", linewidth=1)
            plt.plot(t_stable, self.results['CFD_ma_acce'][stable_idx:data_len], "cyan", label="CFD MA", linewidth=1)
            plt.plot(t_stable, self.results['LAE_acce'][stable_idx:data_len], "blue", label="LAE", linewidth=1)
            plt.plot(t_stable, self.results['KF_acce'][stable_idx:data_len], "orange", label="KF", linewidth=1)
            plt.plot(t_stable, self.results['AKF_Paper_acce'][stable_idx:data_len], "purple", label="Paper Method", linewidth=1)
            plt.plot(t_stable, self.results['acce'][stable_idx:data_len], "red", label="Proposed Method", linewidth=1)
            if self.params['SecondAKF'] == 1:
                plt.plot(t_stable, self.results['AKF2_acce'][stable_idx:data_len], "lime", label="Proposed Method 2", linewidth=1, linestyle="--")
            plt.plot(t_stable, self.filtered_CFD_acce[stable_idx:data_len], "black", label="Ground Truth", linewidth=1)
            plt.xlabel("t")
            plt.ylabel("Acceleration")
            plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
            plt.tight_layout()
            
            if self.save_png == 1:
                plt.savefig(f"{self.folder_path1}/AKF比較-穩定後.png", format="png", dpi=300)
            if self.save_jpg == 1:
                plt.savefig(f"{self.folder_path1}/AKF比較-穩定後.jpg", format="jpg", dpi=300)
            
    # 畫出AKF與GROUND_TRUTH比較結果
    def plot_akf_tracking(self, stable_idx):
        """繪製 AKF 的位置、速度、加速度追蹤效果 (包含整體與穩定後)"""
        # 從 results 中提取資料
        x_true_data_noise = self.results['x_true_data_noise']
        pose = self.results['pose']
        filtered_CFD_vele = self.results['filtered_CFD_vele']
        vele = self.results['vele']
        filtered_CFD_acce = self.results['filtered_CFD_acce']
        acce = self.results['acce']
        
        # --------------------------------- 1. 繪製完整數據 --------------------------------- #
        plt.figure(figsize=(8, 6))
        plt.suptitle("AKF", fontsize=14, fontweight='bold')
        data_len = len(pose)
        # Pos
        plt.subplot(3, 1, 1)
        t = np.arange(0, data_len, 1)
        plt.plot(t, x_true_data_noise[:], "black", label="True Pos")
        plt.plot(t, pose[:], "blue", label="Proposed Method", linewidth=1)
        if self.params['SecondAKF'] == 1:
            plt.plot(t, self.results['AKF2_pose'][:], "red", label="Proposed Method 2", linewidth=1, linestyle="--")
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
        plt.xlabel("t")
        plt.ylabel("pos")

        # Vel
        plt.subplot(3, 1, 2)
        plt.plot(t, filtered_CFD_vele[:], "black", label="Ground Truth", linewidth=1)
        plt.plot(t, vele[:], "blue", label="Proposed Method", linewidth=1)
        if self.params['SecondAKF'] == 1:
            plt.plot(t, self.results['AKF2_vele'][:], "red", label="Proposed Method 2", linewidth=1, linestyle="--")
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
        plt.xlabel("t")
        plt.ylabel("vel")

        # Acc
        plt.subplot(3, 1, 3)
        plt.plot(t, filtered_CFD_acce[:], "black", label="Ground Truth", linewidth=1)
        plt.plot(t, acce[:], "blue", label="Proposed Method", linewidth=1)
        if self.params['SecondAKF'] == 1:
            plt.plot(t, self.results['AKF2_acce'][:], "red", label="Proposed Method 2", linewidth=1, linestyle="--")
        plt.xlabel("t")
        plt.ylabel("acc")
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
        plt.tight_layout()

        if self.save_png == 1:
            plt.savefig(f"{self.folder_path1}/AKF與GT比較.png", format="png", dpi=300)
        if self.save_jpg == 1:
            plt.savefig(f"{self.folder_path1}/AKF與GT比較.jpg", format="jpg", dpi=300)

        # --------------------------------- 2. 取穩定後的數據 --------------------------------- #
        # 確保資料夠長才畫穩定後的圖
        data_len = stable_idx + 500
        if data_len > stable_idx:
            t_stable = np.arange(0, data_len - stable_idx, 1)
            plt.figure(figsize=(8, 6))
            plt.suptitle("AKF -after stablization", fontsize=14, fontweight='bold')

            # Pos
            plt.subplot(3, 1, 1)
            plt.plot(t_stable, x_true_data_noise[stable_idx:data_len], "black", label="Ground Truth")
            plt.plot(t_stable, pose[stable_idx:data_len], "blue", label="Proposed Method", linewidth=1)
            if self.params['SecondAKF'] == 1:
                plt.plot(t_stable, self.results['AKF2_pose'][stable_idx:data_len], "red", label="Proposed Method 2", linewidth=1, linestyle="--")
            plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
            plt.xlabel("t")
            plt.ylabel("pos")
            
            # Vel
            plt.subplot(3, 1, 2)
            plt.plot(t_stable, filtered_CFD_vele[stable_idx:data_len], "black", label="Ground Truth", linewidth=1)
            plt.plot(t_stable, vele[stable_idx:data_len], "blue", label="Proposed Method", linewidth=1)
            if self.params['SecondAKF'] == 1:
                plt.plot(t_stable, self.results['AKF2_vele'][stable_idx:data_len], "red", label="Proposed Method 2", linewidth=1, linestyle="--")
            plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
            plt.xlabel("t")
            plt.ylabel("vel")

            # Acc
            plt.subplot(3, 1, 3)
            plt.plot(t_stable, filtered_CFD_acce[stable_idx:data_len], "black", label="Ground Truth", linewidth=1)
            plt.plot(t_stable, acce[stable_idx:data_len], "blue", label="Proposed Method", linewidth=1)
            if self.params['SecondAKF'] == 1:
                plt.plot(t_stable, self.results['AKF2_acce'][stable_idx:data_len], "red", label="Proposed Method 2", linewidth=1, linestyle="--")
            plt.xlabel("t")
            plt.ylabel("acc")
            plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
            plt.tight_layout()
            if self.save_png == 1:
                plt.savefig(f"{self.folder_path1}/AKF與GT比較-穩定後.png", format="png", dpi=300)
            if self.save_jpg == 1:
                plt.savefig(f"{self.folder_path1}/AKF與GT比較-穩定後.jpg", format="jpg", dpi=300)
    
    # 畫出不同kf估測結果
    def plot_kf_comparison(self, stable_idx):
        """畫出 AKF 與其他方法的比較"""
        # 從 results 中提取資料
        x_true_data_noise = self.results['x_true_data_noise']
        pose = self.results['pose']
        filtered_CFD_vele = self.results['filtered_CFD_vele']
        vele = self.results['vele']
        filtered_CFD_acce = self.results['filtered_CFD_acce']
        acce = self.results['acce']
        data_len = len(pose) 
        t = np.arange(0, data_len, 1)
        plt.figure(figsize=(8, 6))
        plt.suptitle("Different KF compare", fontsize=14, fontweight='bold')
        
        # pos
        plt.subplot(3, 1, 1)
        plt.plot(t, self.true_pos, "black", label="Ground Truth", linewidth=1)
        plt.plot(t, self.results['KF_pose'], "blue", label="KF", linewidth=1)
        plt.plot(t, self.results['KF_Q_pose'], "red", label="KF_Q", linewidth=1, linestyle="--")
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
        plt.xlabel("t")
        plt.ylabel("Position")

        # vel
        plt.subplot(3, 1, 2)
        plt.plot(t, filtered_CFD_vele, "black", label="Ground Truth", linewidth=1)
        plt.plot(t, self.results['KF_vele'], "blue", label="KF", linewidth=1)
        plt.plot(t, self.results['KF_Q_vele'], "red", label="KF_Q", linewidth=1, linestyle="--")
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
        plt.xlabel("t")
        plt.ylabel("Velocity")

        # acc
        plt.subplot(3, 1, 3)
        plt.plot(t, filtered_CFD_acce, "black", label="Ground Truth", linewidth=1)
        plt.plot(t, self.results['KF_acce'], "blue", label="KF", linewidth=1)
        plt.plot(t, self.results['KF_Q_acce'], "red", label="KF_Q", linewidth=1, linestyle="--")
        plt.xlabel("t")
        plt.ylabel("Acceleration")
        plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
        plt.tight_layout()
        
        if self.save_png == 1:
            plt.savefig(f"{self.folder_path1}/KF比較.png", format="png", dpi=300)
        if self.save_jpg == 1:
            plt.savefig(f"{self.folder_path1}/KF比較.jpg", format="jpg", dpi=300)
        
        # --------------------------------- 2. 取穩定後的數據 --------------------------------- #
        # 確保資料夠長才畫穩定後的圖
        data_len = stable_idx + 500
        if data_len > stable_idx:
            t_stable = np.arange(0, data_len - stable_idx, 1) 
            plt.figure(figsize=(8, 6))
            plt.suptitle("Different KF compare -after stablization", fontsize=14, fontweight='bold')
            
            # pos
            plt.subplot(3, 1, 1)
            plt.plot(t_stable, x_true_data_noise[stable_idx:data_len], "black", label="Ground Truth")
            plt.plot(t_stable, self.results['KF_pose'][stable_idx:data_len], "blue", label="KF", linewidth=1)
            plt.plot(t_stable, self.results['KF_Q_pose'][stable_idx:data_len], "red", label="KF_Q", linewidth=1, linestyle="--")
            plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
            plt.xlabel("t")
            plt.ylabel("Position")

            # vel
            plt.subplot(3, 1, 2)
            plt.plot(t_stable, filtered_CFD_vele[stable_idx:data_len], "black", label="Ground Truth", linewidth=1)
            plt.plot(t_stable, self.results['KF_vele'][stable_idx:data_len], "blue", label="KF", linewidth=1)
            plt.plot(t_stable, self.results['KF_Q_vele'][stable_idx:data_len], "red", label="KF_Q", linewidth=1, linestyle="--")
            plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
            plt.xlabel("t")
            plt.ylabel("Velocity")

            # acc
            plt.subplot(3, 1, 3)
            plt.plot(t_stable, filtered_CFD_acce[stable_idx:data_len], "black", label="Ground Truth", linewidth=1)
            plt.plot(t_stable, self.results['KF_acce'][stable_idx:data_len], "blue", label="KF", linewidth=1)
            plt.plot(t_stable, self.results['KF_Q_acce'][stable_idx:data_len], "red", label="KF_Q", linewidth=1, linestyle="--")
            plt.xlabel("t")
            plt.ylabel("Acceleration")
            plt.legend(loc='center', fontsize=8, bbox_to_anchor=(1.15, 0.5)).get_frame().set_visible(False)
            plt.tight_layout()
            
            if self.save_png == 1:
                plt.savefig(f"{self.folder_path1}/KF比較-穩定後.png", format="png", dpi=300)
            if self.save_jpg == 1:
                plt.savefig(f"{self.folder_path1}/KF比較-穩定後.jpg", format="jpg", dpi=300)
    
    # 劃出P、Q更新過程
    def plot_q_p_updates(self, start_idx):
        """繪製 Q 值與 P 值的更新過程 (2x2 子圖)"""
        
        # --- 1. 從 results 安全提取數據 ---
        Q_vel = self.results.get('Q_vel', [])
        Q_acc = self.results.get('Q_acc', [])
        P_list = self.results.get('P_list', [])
        
        # 提取 P 矩陣的對角線元素 (P[1,1] 是速度, P[2,2] 是加速度)
        if len(P_list) > 0:
            P_vel = [P[1, 1] for P in P_list]
            P_acc = [P[2, 2] for P in P_list]
        else:
            print("警告: 找不到 P_list 數據，無法繪製 P 值圖。")
            return

        # folder_path1 = self.params.get('folder_path1', './')
        # save_png = self.params.get('save_png', 0)
        # save_jpg = self.params.get('save_jpg', 1)

        # 防呆：確保資料長度大於 start_idx，否則從 0 開始畫
        plot_start = start_idx if len(Q_vel) > start_idx else 0

        # --- 2. 建立 2x2 的 Figure ---
        fig, axs = plt.subplots(2, 2, figsize=(10, 7))
        fig.suptitle('Q and P Values over Iterations', fontsize=14, fontweight='bold')

        # [左上] Q_vel
        axs[0, 0].plot(Q_vel[plot_start:], color='b', linestyle='-', marker='x', markersize=3, label="VEL_Q")
        axs[0, 0].set_xlabel('Iteration')
        axs[0, 0].set_ylabel('Q_vel Values')
        axs[0, 0].set_title('Q_vel Updates')
        axs[0, 0].legend(loc="upper right").get_frame().set_visible(False)

        # [右上] P_vel
        axs[0, 1].plot(P_vel[plot_start:], color='b', linestyle='-', marker='x', markersize=3, label="VEL_P")
        axs[0, 1].set_xlabel('Iteration')
        axs[0, 1].set_ylabel('P_vel Values')
        axs[0, 1].set_title('P_vel Updates')
        axs[0, 1].legend(loc="upper right").get_frame().set_visible(False)

        # [左下] Q_acc
        axs[1, 0].plot(Q_acc[plot_start:], color='r', linestyle='-', marker='x', markersize=3, label="ACC_Q")
        axs[1, 0].set_xlabel('Iteration')
        axs[1, 0].set_ylabel('Q_acc Values')
        axs[1, 0].set_title('Q_acc Updates')
        axs[1, 0].legend(loc="upper right").get_frame().set_visible(False)

        # [右下] P_acc
        axs[1, 1].plot(P_acc[plot_start:], color='r', linestyle='-', marker='x', markersize=3, label="ACC_P")
        axs[1, 1].set_xlabel('Iteration')
        axs[1, 1].set_ylabel('P_acc Values')
        axs[1, 1].set_title('P_acc Updates')
        axs[1, 1].legend(loc="upper right").get_frame().set_visible(False)

        # plt.tight_layout。。
        fig.tight_layout() # 確保子圖之間不重疊
        fig.subplots_adjust(top=0.90) # 留出空間給總標題

        # --- 3. 存檔 ---
        if self.save_png == 1:
            plt.savefig(f"{self.folder_path1}/Q and P_updates.png", format="png", dpi=300)
        if self.save_jpg == 1:
            plt.savefig(f"{self.folder_path1}/Q and P_updates.jpg", format="jpg", dpi=300)
        
        print(f"已儲存至：{self.folder_path1}")
    
    def plot_criteria(self):
        # print("正在繪製 Criteria 圖...")
        criteria_data = self.results.get('criteria_data', [])
        if len(criteria_data) == 0:
            print("警告: 找不到 criteria_data 數據，無法繪製 Criteria 圖。")
            return
        plt.figure(figsize=(8, 6))
        plt.plot(criteria_data, color='r', linestyle='-', markersize=4, drawstyle='steps-post', label="Criteria Value")
        plt.xlabel('Iteration')
        plt.ylabel('Criteria Value')
        plt.yticks([0, 1])
        plt.ylim(-0.5, 1.5)
        plt.title('Criteria Value over Iterations')
        plt.legend()
        plt.tight_layout()

    def show_all(self):
        """顯示所有圖片"""
        plt.show()