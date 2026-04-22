import numpy as np
import pandas as pd
import os
import itertools
from other_methods import LAE, CFD, LSF, TSE, BDE
from KF_method import KF, UKF, EKF
from KF_method.AdaptiveFadingEKF import AdaptiveFadingEKF
from KF_method.KF import StandardKF
# 引入你改寫的 AKF Classes
from AKF_Algorithms.AKF_Classes import AKF_METHOD_DICT

class DataProcessor:
    def __init__(self, params):
        self.params = params
        self.results = {} # 用來存放所有要回傳畫圖的資料
        
        # 設定資料夾路徑
        self.setup_directories()

    def setup_directories(self):
        c = "AKF_Method" # 這裡依你原邏輯決定名稱
        # ... (複製你原本建立 folder_path1, 2, 3 的邏輯) ...
        self.params['folder_path1'] = 'all_results/pics/test'
        self.params['folder_path2'] = 'all_results/output/test'
        self.params['folder_path3'] = 'all_results/error_record/test'
        os.makedirs(self.params['folder_path1'], exist_ok=True)
        os.makedirs(self.params['folder_path2'], exist_ok=True)
        os.makedirs(self.params['folder_path3'], exist_ok=True)

    def load_data(self):
        """讀取真實/模擬資料 (整合自 compareRealData.py 邏輯)"""
        p = self.params
        start = p['start_size']
        end = p['data_size']
        dt = p['dt']
        scara = p['scara']
        Motor_or_Mouse = p['Motor_or_Mouse']

        # print(f"==================== Loading Data (Type: {p['data_num']}) ====================")
        print("\n====================== Loading Data =====================")

        if p['data_num'] == 1: # ------------------ 1. SCARA 二軸機器人 ------------------
            path = 'real_dataset/scara_1.txt'
            data = np.genfromtxt(path, delimiter='\t')
            
            # 讀取指令值與實驗值
            pos_cmd1 = data[start:end, 0]
            pos_cmd2 = data[start:end, 1]
            vel_cmd1 = data[start:end+3, 2]
            vel_cmd2 = data[start:end+3, 3]
            acc_cmd1 = (vel_cmd1[2:end+2-start] - vel_cmd1[:end-start])/(2*dt)
            acc_cmd2 = (vel_cmd2[2:end+2-start] - vel_cmd2[:end-start])/(2*dt)
            pos_exp1 = data[start:end, 6]
            pos_exp2 = data[start:end, 7]

            # 根據參數選擇第一軸或第二軸 (此處以第二軸為例，可依需求加入 scara == 1 判斷)
            if scara == 1:
                self.results['x_true_data_noise'] = np.array(pos_exp1) 
                self.results['true_pos'] = np.array(pos_cmd1)
                self.results['true_vel'] = np.array(vel_cmd1[:end-start])
                self.results['true_acc'] = np.array(acc_cmd1)
                print("目前估測資料:二軸手臂-第一軸")
            elif scara == 2:
                self.results['x_true_data_noise'] = np.array(pos_exp2) 
                self.results['true_pos'] = np.array(pos_cmd2)
                self.results['true_vel'] = np.array(vel_cmd2[:end-start])
                self.results['true_acc'] = np.array(acc_cmd2)
                print("目前估測資料:二軸手臂-第二軸")

            # 讀取經過濾波的 Ground Truth (120,000 筆資料版本)
            gt_path = 'real_dataset/groundtruth_scara_1_120000.txt'
            gt_data = np.genfromtxt(gt_path, delimiter=' ').reshape(120000, 6)
            if p['scara'] == 1:
                self.results['filtered_CFD_pose'] = gt_data[start:end, 0]
                self.results['filtered_CFD_vele'] = gt_data[start:end, 1]
                self.results['filtered_CFD_acce'] = gt_data[start:end, 2]
            else:
                self.results['filtered_CFD_pose'] = gt_data[start:end, 3]
                self.results['filtered_CFD_vele'] = gt_data[start:end, 4]
                self.results['filtered_CFD_acce'] = gt_data[start:end, 5]

        elif p['data_num'] == 2: # ------------------ 2. 六軸機器人 ------------------
            path = 'real_dataset/6axis_2.txt'
            data = np.genfromtxt(path, delimiter='\t').reshape(100000, 19)
            
            # 根據軸向選擇資料 (axis 1=pos2/vel2, axis 2=pos3/vel3)
            if p['axis'] == 1:
                self.results['x_true_data_noise'] = data[start:end, 1]
                self.results['true_vel'] = data[start:end, 7]
                print("目前估測資料:六軸手臂-第二軸")
            else:
                self.results['x_true_data_noise'] = data[start:end, 2]
                self.results['true_vel'] = data[start:end, 8]
                print("目前估測資料:六軸手臂-第三軸")
            
            self.results['true_pos'] = self.results['x_true_data_noise']

            # 讀取六軸 Ground Truth
            gt_path = 'real_dataset/groundtruth_6axis_2_100000.txt'
            gt_data = np.genfromtxt(gt_path, delimiter=' ').reshape(100000, 6)
            idx_offset = 0 if p['axis'] == 1 else 3
            self.results['filtered_CFD_pose'] = gt_data[start:end, 0 + idx_offset]
            self.results['filtered_CFD_vele'] = gt_data[start:end, 1 + idx_offset]
            self.results['filtered_CFD_acce'] = gt_data[start:end, 2 + idx_offset]

        elif p['data_num'] == 3: # ------------------ 3. 模擬數據 ------------------
            # 這裡需要一個 b 參數來決定模擬類型，假設由 params 傳入
            type = p.get('type', 'sin(sin2t)') 
            path = f'sim_dataset/sim_{type}_15000.txt'
            data = np.genfromtxt(path, delimiter=' ')
            
            self.results['true_pos'] = data[start:end, 0]
            self.results['true_vel'] = data[start:end, 1]
            self.results['true_acc'] = data[start:end, 2]
            
            # 讀取預設的高斯雜訊
            noise_path = 'sim_dataset/GaussianNoise_1e-4.txt'
            noise = np.genfromtxt(noise_path, delimiter=' ')[start:end]
            self.results['x_true_data_noise'] = self.results['true_pos'] + noise
            
            # 模擬數據的 Ground Truth 即為原始無雜訊資料
            self.results['filtered_CFD_pose'] = self.results['true_pos']
            self.results['filtered_CFD_vele'] = self.results['true_vel']
            self.results['filtered_CFD_acce'] = self.results['true_acc']
            print(f"目前估測資料:{type}")

        elif p['data_num'] == 4: # ------------------ 4. 單軸馬達 ------------------
            type_Motor_Mouse = p.get('type_Motor_Mouse', 'IPS650_G50') 
            path = f'real_dataset/Motor_Mouse_Data_{type_Motor_Mouse}.txt'
            data = np.genfromtxt(path, delimiter=' ')
            # 根據軸向選擇資料 (axis 1=pos2/vel2, axis 2=pos3/vel3)
            if p['Motor_or_Mouse'] == 1: # 單軸馬達
                self.results['x_true_data_noise'] = data[start:end, 0]
                print("目前估測資料:單軸馬達")
            else: # 滑鼠
                self.results['x_true_data_noise'] = data[start:end, 4]
                print("目前估測資料:滑鼠")        
            self.results['true_pos'] = self.results['x_true_data_noise']

            # 讀取 Ground Truth
            idx_offset = 0 if p['Motor_or_Mouse'] == 1 else 4
            self.results['filtered_CFD_pose'] = data[start:end, 1 + idx_offset]
            self.results['filtered_CFD_vele'] = data[start:end, 2 + idx_offset]
            self.results['filtered_CFD_acce'] = data[start:end, 3 + idx_offset]
            print(f"目前估測資料:{type_Motor_Mouse}")

        print(f"Data loading complete. Shape: {self.results['x_true_data_noise'].shape}")

    def run_filters(self):
        """執行所有濾波器"""
        p = self.params
        data_noise = self.results['x_true_data_noise']
        
        # 1. 執行主要 AKF
        method_id = p['a']
        AKFClass = AKF_METHOD_DICT.get(method_id)
        if AKFClass is None:
            raise ValueError(f"找不到代號 {method_id} 的演算法，請檢查字典！")      
        akf = AKFClass(params=p, adaptive_switch=p['adaptive_switch1'])
        akf.process(data_noise)
        
        # 將真實結果存入 (注意這裡要接出 vel1_values 供畫圖使用)
        self.results['pose'] = akf.pose
        self.results['vele'] = akf.vele
        self.results['acce'] = akf.acce
        self.results['criteria_data'] = akf.criteria_data
        self.results['vel1_values'] = akf.vel_pred_data_history 
        self.results['acc1_values'] = akf.acc_pred_data_history

        # ==============================================================
        # 執行第二個 AKF (如果開啟)
        # ==============================================================
        if p.get('SecondAKF') == 1:
            method_id_2 = p['b']
            AKFClass2 = AKF_METHOD_DICT.get(method_id_2)
            if AKFClass2 is None:
                raise ValueError(f"找不到代號 {method_id_2} 的第二個演算法，請檢查字典！")      
            akf2 = AKFClass2(params=p, adaptive_switch=p['adaptive_switch2'])
            akf2.process(data_noise)
            
            # 將第二個 AKF 的結果存入字典，讓 Plotter 找得到
            self.results['AKF2_pose'] = akf2.pose
            self.results['AKF2_vele'] = akf2.vele
            self.results['AKF2_acce'] = akf2.acce
            self.results['vel2_values'] = akf2.vel_pred_data_history 
            self.results['acc2_values'] = akf2.acc_pred_data_history
        
        # 2. 執行其他基礎方法 (呼叫真實函數)
        self.results['LSF_vele'] = LSF.LSF14(data_noise)
        self.results['LSF28_vele'] = LSF.LSF28(data_noise)
        self.results['LSF28_acce'] = LSF.LSF28_Acc(data_noise)
        
        LAE_pose, LAE_vele, LAE_acce = LAE.LAE(p['dt'], data_noise)
        self.results['LAE_pose'] = LAE_pose
        self.results['LAE_vele'] = LAE_vele
        self.results['LAE_acce'] = LAE_acce
        
        self.results['TSE2_vele'] = TSE.TSE2(data_noise)
        self.results['TSE3_vele'] = TSE.TSE3(data_noise)
        self.results['BDE3_vele'] = BDE.BDE3(data_noise)
        
        # CFD MA
        _, cfd_v, cfd_a = CFD.CFD(data_noise)
        self.results['CFD_ma_vele'] = pd.Series(cfd_v).rolling(window=50).mean().fillna(0).values
        self.results['CFD_ma_acce'] = pd.Series(cfd_a).rolling(window=50).mean().fillna(0).values

        # 3. 執行 KF 
        # KF_pose, KF_vele, KF_acce = KF.KF_ORIG(p['dt'], data_noise)
        kf = StandardKF(params=p, mode=p['initial_params1'])
        KF_pose, KF_vele, KF_acce = kf.process(data_noise)
        self.results['KF_pose'] = KF_pose
        self.results['KF_vele'] = KF_vele
        self.results['KF_acce'] = KF_acce

        # 執行'使用自適應取得Q值'的KF  
        kf_Q = StandardKF(params=p, mode=p['initial_params2'])
        KF_Q_pose, KF_Q_vele, KF_Q_acce = kf_Q.process(data_noise)
        self.results['KF_Q_pose'] = KF_Q_pose
        self.results['KF_Q_vele'] = KF_Q_vele
        self.results['KF_Q_acce'] = KF_Q_acce
        
        # 執行PAPER方法的 AFEKF 
        afekf = AdaptiveFadingEKF(params=p)
        AKF_Paper_pose, AKF_Paper_vele, AKF_Paper_acce = afekf.process(data_noise)
        self.results['AKF_Paper_pose'] = AKF_Paper_pose
        self.results['AKF_Paper_vele'] = AKF_Paper_vele
        self.results['AKF_Paper_acce'] = AKF_Paper_acce

        # P, Q更新過程
        self.results['P_list'] = akf.P_list
        self.results['Q_pos'] = akf.Q_pos
        self.results['Q_vel'] = akf.Q_vel
        self.results['Q_acc'] = akf.Q_acc
        self.results['Q_data_all'] = akf.Q_data_all

        # 儲存斜率判斷機制的資料
        self.results['slope_data'] = akf.slope_data
        # 判斷NIS
        self.results['nis_analyzer'] = akf.nis_analyzer

    def save_results(self, folder_path, filename, filename1, filename2):    
        # AKF估測結果
        # 欄位定義：[AKF_pose, AKF_vele, AKF_acce]
        data_columns = [
            # AKF
            np.array(self.results['pose']).reshape(-1, 1),
            np.array(self.results['vele']).reshape(-1, 1),
            np.array(self.results['acce']).reshape(-1, 1),
        ]
        combined_matrix = np.hstack(data_columns) 
        os.makedirs(folder_path, exist_ok=True)
        save_path = os.path.join(folder_path, filename)
        np.savetxt(save_path, combined_matrix, fmt='%.8e', delimiter=' ')

        # "其他"卡爾曼濾波器方法估測結果
        # 欄位定義：[測量位置, GT速度, GT加速度, //不存了AKF_pose, AKF_vele, AKF_acce
        #           KF_pose, KF_vele, KF_acce, KF_Q_pose, KF_Q_vele, KF_Q_acce, AKF_Paper_pose, AKF_Paper_vele, AKF_Paper_acce]
        data_columns1 = [
            # 基準資料
            np.array(self.results['x_true_data_noise']).reshape(-1, 1),
            np.array(self.results['filtered_CFD_vele']).reshape(-1, 1),
            np.array(self.results['filtered_CFD_acce']).reshape(-1, 1),
            # # AKF
            # np.array(self.results['pose']).reshape(-1, 1),
            # np.array(self.results['vele']).reshape(-1, 1),
            # np.array(self.results['acce']).reshape(-1, 1),
            # KF
            np.array(self.results['KF_pose']).reshape(-1, 1),
            np.array(self.results['KF_vele']).reshape(-1, 1),
            np.array(self.results['KF_acce']).reshape(-1, 1),
            # KF
            np.array(self.results['KF_Q_pose']).reshape(-1, 1),
            np.array(self.results['KF_Q_vele']).reshape(-1, 1),
            np.array(self.results['KF_Q_acce']).reshape(-1, 1),
            # AKF_Paper Method 
            np.array(self.results['AKF_Paper_pose']).reshape(-1, 1),
            np.array(self.results['AKF_Paper_vele']).reshape(-1, 1),
            np.array(self.results['AKF_Paper_acce']).reshape(-1, 1),

        ]
        combined_matrix = np.hstack(data_columns1) 
        os.makedirs(folder_path, exist_ok=True)
        save_path = os.path.join(folder_path, filename1)
        np.savetxt(save_path, combined_matrix, fmt='%.8e', delimiter=' ')

        # 非卡爾曼濾波器方法估測結果
        # 欄位定義：[測量位置, GT速度, GT加速度, LSF_vele, LSF28_vele, LSF28_acce,
        #           LAE_pose, LAE_vele, LAE_acce, TSE2_vele, TSE3_vele, BDE3_vele,
        #           CFD_ma_vele, CFD_ma_acce]
        data_columns2 = [
            # 基準資料
            np.array(self.results['x_true_data_noise']).reshape(-1, 1),
            np.array(self.results['filtered_CFD_vele']).reshape(-1, 1),
            np.array(self.results['filtered_CFD_acce']).reshape(-1, 1),
            # LSF
            np.array(self.results['LSF_vele']).reshape(-1, 1),
            np.array(self.results['LSF28_vele']).reshape(-1, 1),
            np.array(self.results['LSF28_acce']).reshape(-1, 1),
            # LAE
            np.array(self.results['LAE_pose']).reshape(-1, 1),
            np.array(self.results['LAE_vele']).reshape(-1, 1),
            np.array(self.results['LAE_acce']).reshape(-1, 1),
            # TSE
            np.array(self.results['TSE2_vele']).reshape(-1, 1),
            np.array(self.results['TSE3_vele']).reshape(-1, 1),
            # BDE
            np.array(self.results['BDE3_vele']).reshape(-1, 1),
            # CFD MA
            np.array(self.results['CFD_ma_vele']).reshape(-1, 1),
            np.array(self.results['CFD_ma_acce']).reshape(-1, 1),
        ]
        # 2. 水平合併成大矩陣
        combined_matrix = np.hstack(data_columns2) 
        # 3. 執行儲存
        os.makedirs(folder_path, exist_ok=True)
        save_path = os.path.join(folder_path, filename2)
        # fmt='%.8e' 使用科學記號並保留 8 位小數，確保精度
        # 不加 header 是為了讓 MATLAB 的 load 指令能直接讀入成為變數
        np.savetxt(save_path, combined_matrix, fmt='%.8e', delimiter=' ')

        # 新增：儲存 P 與 Q 矩陣的對角線資料 (最常用於觀察收斂與自適應狀態)
        # 1. 整理 Q 矩陣對角線 [Q11, Q22, Q33]
        Q_diag_columns = [
            np.array(self.results['Q_pos']).reshape(-1, 1),
            np.array(self.results['Q_vel']).reshape(-1, 1),
            np.array(self.results['Q_acc']).reshape(-1, 1),
        ]
        Q_combined = np.hstack(Q_diag_columns)
        q_save_path = os.path.join(folder_path, "Q_diag_results.txt")
        np.savetxt(q_save_path, Q_combined, fmt='%.8e', delimiter=' ')

        # 2. 整理 P 矩陣對角線 [P11, P22, P33]
        # P_list 裡面裝的是 3x3 矩陣，我們只把它對角線抽出來存，比較好畫圖
        P_diag_data = np.array([[P[0, 0], P[1, 1], P[2, 2]] for P in self.results['P_list']])
        p_save_path = os.path.join(folder_path, "P_diag_results.txt")
        np.savetxt(p_save_path, P_diag_data, fmt='%.8e', delimiter=' ')

        
        print("\n====================== Saving Data ======================")
        print(f"已儲存至：{folder_path}")
        # print("\n====================== KF Results =======================")
        # print(f"[{filename}]欄位索引說明：")
        # print("Col 1: AKF_Pos        | Col 2: AKF_Vel        | Col 3: AKF_Acc")
        # print("\n====================== KF Results =======================")
        # print(f"[{filename1}]欄位索引說明：")
        # print("Col 1: Measured_Pos   | Col 2: GT_Vel         | Col 3: GT_Acc")
        # print("Col 4: KF_Pos         | Col 5: KF_Vel         | Col 6: KF_Acc")
        # print("Col 7: KF_Q_Pos       | Col 8: KF_Q_Vel       | Col 9: KF_Q_Acc")
        # print("Col 10: AKF_Paper_Pos | Col 11: AKF_Paper_Vel | Col 12: AKF_Paper_Acc")
        # print("\n===================== Other Results =====================")
        # print(f"[{filename2}]欄位索引說明：")
        # print("Col 1: Measured_Pos   | Col 2: GT_Vel         | Col 3: GT_Acc")
        # print("Col 4: LSF_vele       | Col 5: LSF28_vele     | Col 6: LSF28_acce")
        # print("Col 7: LAE_pose       | Col 8: LAE_vele       | Col 9: LAE_acce")
        # print("Col 10: TSE2_vele     | Col 11: TSE3_vele     | Col 12: BDE3_vele")
        # print("Col 13: CFD_ma_vele   | Col 14: CFD_ma_acce   | Col 15: NONE")

    def process_all(self):
        """主控流程"""
        self.load_data()
        self.run_filters()
        self.save_results(folder_path=self.params['folder_path2'], filename="AKF_results.txt", filename1="KF_results.txt", filename2="Other_Est_results.txt")
        return self.results