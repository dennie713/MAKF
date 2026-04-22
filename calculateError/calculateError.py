import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

# print("===================================== Calculating Error =====================================")
def RMSE(y, y_true):
    """Calculate the Root Mean Square Error between true and predicted values."""
    return np.sqrt(np.mean((y - y_true) ** 2))

def MAE(y, y_true):
    """Calculate the Mean Absolute Error between true and predicted values."""
    return np.mean(np.abs(y - y_true))

def calError(folder_path3, ground_true_vel, ground_true_acc, vele, acce, LSF_vele, LAE_acce, CFD_vele, CFD_acce, LSF28_vele, LSF28_acce, BDE3_vele, TSE3_vele, TSE2_vele, KF_vele, KF_acce, AKF_Paper_vele, AKF_Paper_acce):
    folder_path = 'error_record/新資料夾'
    os.makedirs(folder_path3, exist_ok=True) # 建立儲存數據資料夾
    #----------------------------------------儲存圖片-------------------------------------------#
    save_jpg = 1 # 0:no save, 1:save
    save_png = 0 # 0:no save, 1:save

    # 計算RMSE -> RMSE_pos = np.sqrt(np.mean((pose - true_pos)**2))
    vele = np.array(vele).flatten()
    acce = np.array(acce).flatten()
    LSF28_vele = np.array(LSF28_vele).flatten()
    LSF28_acce = np.array(LSF28_acce).flatten()
    # ================================= AKF ================================
    AKF_RMSE_vele = RMSE(vele, ground_true_vel)
    AKF_RMSE_acce = RMSE(acce, ground_true_acc)
    # ================================= AKF_Paper ================================
    AKF_Paper_RMSE_vele = RMSE(AKF_Paper_vele, ground_true_vel)
    AKF_Paper_RMSE_acce = RMSE(AKF_Paper_acce, ground_true_acc)
    # ================================= KF ================================
    KF_RMSE_vele = RMSE(KF_vele, ground_true_vel)
    KF_RMSE_acce = RMSE(KF_acce, ground_true_acc)
    # ================================= LSF ================================
    LSF_RMSE_vele = RMSE(LSF_vele, ground_true_vel)
    # ================================= LSF28 ================================
    LSF28_RMSE_vele = RMSE(LSF28_vele, ground_true_vel)
    LSF28_RMSE_acce = RMSE(LSF28_acce, ground_true_vel)
    # ================================= LAE ================================
    LAE_RMSE_acce = RMSE(LAE_acce, ground_true_acc)
    # ================================= CFD ================================
    CFD_RMSE_vele = RMSE(CFD_vele, ground_true_vel)
    CFD_RMSE_acce = RMSE(CFD_acce, ground_true_acc)
    # ================================= BDE3 ================================
    BDE3_RMSE_vele = RMSE(BDE3_vele, ground_true_vel)
    # ================================= TSE ================================
    TSE3_RMSE_vele = RMSE(TSE3_vele, ground_true_vel)  
    TSE2_RMSE_vele = RMSE(TSE2_vele, ground_true_vel) 

    # AKF_RMSE_vele = AKF_RMSE_vele.reshape(-1, 1)
    # AKF_RMSE_acce = AKF_RMSE_acce.reshape(-1, 1)

    # print results
    # print("--------------- Error Result ---------------")
    # print("------------------- RMSE -------------------")
    # print("AKF RMSE vel :", AKF_RMSE_vele)
    # print("AKF RMSE acc :", AKF_RMSE_acce)
    # print("AKF_Paper RMSE vel :", AKF_Paper_RMSE_vele)
    # print("AKF_Paper RMSE acc :", AKF_Paper_RMSE_acce)
    # print("KF RMSE vel :", KF_RMSE_vele)
    # print("KF RMSE acc :", KF_RMSE_acce)
    # print("LSF14 RMSE vel :", LSF_RMSE_vele)
    # print("LSF28 RMSE vel :", LSF28_RMSE_vele)
    # print("LSF28 RMSE acc :", LSF28_RMSE_acce)
    # print("LAE RMSE acc :", LAE_RMSE_acce)
    # print("CFD RMSE vel :", CFD_RMSE_vele)
    # print("CFD RMSE acc :", CFD_RMSE_acce)
    # print("BDE3 RMSE vel :", BDE3_RMSE_vele)
    # print("TSE3 RMSE vel :", TSE3_RMSE_vele)
    # print("TSE2 RMSE vel :", TSE2_RMSE_vele)
    # print("--------------------------------------------")

    # 建立誤差數據
    error_data = {
        "Method": ["AKF", "AKF", "LSF14", "LSF28", "LSF28", "LAE", "CFD MA", "CFD MA", "BDE3", "TSE3", "TSE2", "KF", "KF", "AKF_Paper", "AKF_Paper"],
        "Type":   ["RMSE_vel", "RMSE_acc", "RMSE_vel", "RMSE_vel", "RMSE_acc", "RMSE_acc", "RMSE_vel", "RMSE_acc", "RMSE_vel", "RMSE_vel", "RMSE_vel", "RMSE_vel", "RMSE_acc", "RMSE_vel", "RMSE_acc"],
        "Value":  [AKF_RMSE_vele, AKF_RMSE_acce, LSF_RMSE_vele, LSF28_RMSE_vele, LSF28_RMSE_acce, 
                LAE_RMSE_acce, CFD_RMSE_vele, CFD_RMSE_acce, BDE3_RMSE_vele, 
                TSE3_RMSE_vele, TSE2_RMSE_vele, KF_RMSE_vele, KF_RMSE_acce, AKF_Paper_RMSE_vele, AKF_Paper_RMSE_acce]
    }
    # 建立 DataFrame
    df = pd.DataFrame(error_data)
    # 存成 Excel
    # df.to_excel("error_record/RMSE_error_results.xlsx", index=False)

    # 計算MAE -> MAE_pos = np.mean(np.abs(pose - true_pos))
    # ================================= AKF ================================
    AKF_MAE_vele = MAE(vele, ground_true_vel)
    AKF_MAE_acce = MAE(acce, ground_true_acc)
    # ================================= AKF_Paper ================================
    AKF_Paper_MAE_vele = MAE(AKF_Paper_vele, ground_true_vel)
    AKF_Paper_MAE_acce = MAE(AKF_Paper_acce, ground_true_acc)
    # ================================= KF ================================
    KF_MAE_vele = MAE(KF_vele, ground_true_vel)
    KF_MAE_acce = MAE(KF_acce, ground_true_acc)
    # ================================= LSF ================================
    LSF_MAE_vele = MAE(LSF_vele, ground_true_vel)
    # ================================= LSF28 ================================
    LSF28_MAE_vele = MAE(LSF28_vele, ground_true_vel)
    LSF28_MAE_acce = MAE(LSF28_acce, ground_true_vel)
    # ================================= LAE ================================
    LAE_MAE_acce = MAE(LAE_acce, ground_true_acc)
    # ================================= CFD ================================
    CFD_MAE_vele = MAE(CFD_vele, ground_true_vel)
    CFD_MAE_acce = MAE(CFD_acce, ground_true_acc)
    # ================================= BDE3 ================================
    BDE3_MAE_vele = MAE(BDE3_vele, ground_true_vel)
    # ================================= TSE ================================
    TSE3_MAE_vele = MAE(TSE3_vele, ground_true_vel)  
    TSE2_MAE_vele = MAE(TSE2_vele, ground_true_vel) 

    # print results
    # print("------------------- MAE -------------------")
    # print("AKF MAE vel :", AKF_MAE_vele)
    # print("AKF MAE acc :", AKF_MAE_acce)
    # print("AKF_Paper MAE vel :", AKF_Paper_MAE_vele)
    # print("AKF_Paper MAE acc :", AKF_Paper_MAE_acce)
    # print("KF MAE vel :", KF_MAE_vele)
    # print("KF MAE acc :", KF_MAE_acce)
    # print("LSF14 MAE vel :", LSF_MAE_vele)
    # print("LSF28 MAE vel :", LSF28_MAE_vele)
    # print("LSF28 MAE acc :", LSF28_MAE_acce)
    # print("LAE MAE acc :", LAE_MAE_acce)
    # print("CFD MAE vel :", CFD_MAE_vele)
    # print("CFD MAE acc :", CFD_MAE_acce)
    # print("BDE3 MAE vel :", BDE3_MAE_vele)
    # print("TSE3 MAE vel :", TSE3_MAE_vele)
    # print("TSE2 MAE vel :", TSE2_MAE_vele)
    # print("--------------------------------------------")

    # 建立誤差數據
    error_data = {
        "Method": ["AKF", "AKF", "LSF14", "LSF28", "LSF28", "LAE", "CFD MA", "CFD MA", "BDE3", "TSE3", "TSE2", "KF", "KF", "AKF_Paper", "AKF_Paper"],
        "Type":   ["MAE_vel", "MAE_acc", "MAE_vel", "MAE_vel", "MAE_acc", "MAE_acc", "MAE_vel", "MAE_acc", "MAE_vel", "MAE_vel", "MAE_vel", "MAE_vel", "MAE_acc", "MAE_vel", "MAE_acc"],
        "Value":  [AKF_MAE_vele, AKF_MAE_acce, LSF_MAE_vele, LSF28_MAE_vele, LSF28_MAE_acce, 
                LAE_MAE_acce, CFD_MAE_vele, CFD_MAE_acce, BDE3_MAE_vele, 
                TSE3_MAE_vele, TSE2_MAE_vele, KF_MAE_vele, KF_MAE_acce, AKF_Paper_MAE_vele, AKF_Paper_MAE_acce]
    }
    # 建立 DataFrame
    df = pd.DataFrame(error_data)
    # 存成 Excel
    # df.to_excel("error_record/MAE_error_results.xlsx", index=False)

    # ================================== plot RMSE and MAE =====================================
    # plot RMSE
    plt.figure(figsize=(10, 7))
    plt.suptitle("RMSE and MAE Result", fontsize=14, fontweight='bold')
    plt.subplot(2, 2, 1)
    plt.title("Vel RMSE Result")
    # x = ['AKF', 'LSF14', 'LSF28', 'TSE2', 'TSE3', 'BDE3', 'CFD', 'KF']
    # h = [AKF_RMSE_vele, LSF_RMSE_vele, LSF28_RMSE_vele, TSE2_RMSE_vele, TSE3_RMSE_vele, BDE3_RMSE_vele, CFD_RMSE_vele, KF_RMSE_vele]
    # c = ['skyblue', 'orange', 'green', 'red', 'purple', 'pink', 'brown', 'blue']
    x = ['AKF', 'LSF14', 'LSF28', 'CFD MA', 'KF', 'AKF_Paper']
    h = [AKF_RMSE_vele, LSF_RMSE_vele, LSF28_RMSE_vele, CFD_RMSE_vele, KF_RMSE_vele, AKF_Paper_RMSE_vele]
    c = ['red', 'skyblue', 'orange', 'green', 'purple', 'pink']
    bars = plt.bar(x, h, color=c, width=0.2)
    for bar in bars:
        yval = bar.get_height()  # 取得 bar 的高度（數值）
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.8f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.xticks(x, x)
    plt.xlabel('Method')
    plt.ylabel('rad/s')
    # plt.legend()

    plt.subplot(2, 2, 2)
    x = np.arange(2)
    width = 0.4
    plt.title("Acc RMSE Result")
    x = ['AKF', 'LAE', 'LSF28', 'CFD MA', 'KF', 'AKF_Paper']
    h = [AKF_RMSE_acce, LAE_RMSE_acce, LSF28_RMSE_acce, CFD_RMSE_acce, KF_RMSE_acce, AKF_Paper_RMSE_acce]
    c = ['red', 'skyblue', 'orange', 'green', 'purple', 'pink']
    bars = plt.bar(x, h, color=c, width=0.2)
    for bar in bars:
        yval = bar.get_height()  # 取得 bar 的高度（數值）
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.8f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.xticks(x, x)
    # plt.yscale('log')
    plt.xlabel('Method')
    plt.ylabel('rad/s^2')
    # plt.legend()

    plt.subplot(2, 2, 3)
    plt.title("Vel MAE Result")
    # x = ['AKF', 'LSF14', 'LSF28', 'TSE2', 'TSE3', 'BDE3', 'CFD', 'KF']
    # h = [AKF_MAE_vele, LSF_MAE_vele, LSF28_MAE_vele, TSE2_MAE_vele, TSE3_MAE_vele, BDE3_MAE_vele, CFD_MAE_vele, KF_MAE_vele]
    # c = ['skyblue', 'orange', 'green', 'red', 'purple', 'pink', 'brown', 'blue']
    x = ['AKF', 'LSF14', 'LSF28', 'CFD MA', 'KF', 'AKF_Paper']
    h = [AKF_MAE_vele, LSF_MAE_vele, LSF28_MAE_vele, CFD_MAE_vele, KF_MAE_vele, AKF_Paper_MAE_vele]
    c = ['red', 'skyblue', 'orange', 'green', 'purple', 'pink']
    bars = plt.bar(x, h, color=c, width=0.2)
    for bar in bars:
        yval = bar.get_height()  # 取得 bar 的高度（數值）
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.8f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.xticks(x, x)
    plt.xlabel('Method')
    plt.ylabel('rad/s')
    # plt.legend()
    
    plt.subplot(2, 2, 4)
    plt.title("Acc MAE Result")
    x = ['Proposed Method', 'LAE', 'LSF28', 'CFD MA', 'KF', 'Paper Method']
    h = [AKF_MAE_acce, LAE_MAE_acce, LSF28_MAE_acce, CFD_MAE_acce, KF_MAE_acce, AKF_Paper_MAE_acce]
    c = ['red', 'skyblue', 'orange', 'green', 'purple', 'pink']
    bars = plt.bar(x, h, color=c, width=0.2)
    for bar in bars:
        yval = bar.get_height()  # 取得 bar 的高度（數值）
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.8f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.xticks(x, x)
    # plt.yscale('log')
    plt.xlabel('Method')
    plt.ylabel('rad/s^2')
    # plt.legend()
    plt.tight_layout()
    # 存圖
    if save_png == 1:
        plt.savefig(f"{folder_path3}/AKF誤差比較.png", format="png", dpi=300)
    if save_jpg == 1:
        plt.savefig(f"{folder_path3}/AKF誤差比較.jpg", format="jpg", dpi=300)
    # plt.close()

# ===================================== Calculating Error -after stabilization =====================================
def calError2(folder_path3, ground_true_vel, ground_true_acc, vele, acce, LSF_vele, LAE_acce, CFD_vele, CFD_acce, LSF28_vele, LSF28_acce, BDE3_vele, TSE3_vele, TSE2_vele, KF_vele, KF_acce, AKF_Paper_vele, AKF_Paper_acce):
    #----------------------------------------儲存圖片-------------------------------------------#
    save_jpg = 1 # 0:no save, 1:save
    save_png = 0 # 0:no save, 1:save

    # 計算RMSE -> RMSE_pos = np.sqrt(np.mean((pose - true_pos)**2))
    vele = np.array(vele).flatten()
    acce = np.array(acce).flatten()
    LSF28_vele = np.array(LSF28_vele).flatten()
    LSF28_acce = np.array(LSF28_acce).flatten()
    # ================================= AKF ================================
    AKF_RMSE_vele = RMSE(vele, ground_true_vel)
    AKF_RMSE_acce = RMSE(acce, ground_true_acc)
    # ================================= AKF_Paper ================================
    AKF_Paper_RMSE_vele = RMSE(AKF_Paper_vele, ground_true_vel)
    AKF_Paper_RMSE_acce = RMSE(AKF_Paper_acce, ground_true_acc)
    # ================================= KF ================================
    KF_RMSE_vele = RMSE(KF_vele, ground_true_vel)
    KF_RMSE_acce = RMSE(KF_acce, ground_true_acc)
    # ================================= LSF ================================
    LSF_RMSE_vele = RMSE(LSF_vele, ground_true_vel)
    # ================================= LSF28 ================================
    LSF28_RMSE_vele = RMSE(LSF28_vele, ground_true_vel)
    LSF28_RMSE_acce = RMSE(LSF28_acce, ground_true_vel)
    # ================================= LAE ================================
    LAE_RMSE_acce = RMSE(LAE_acce, ground_true_acc)
    # ================================= CFD ================================
    CFD_RMSE_vele = RMSE(CFD_vele, ground_true_vel)
    CFD_RMSE_acce = RMSE(CFD_acce, ground_true_acc)
    # ================================= BDE3 ================================
    BDE3_RMSE_vele = RMSE(BDE3_vele, ground_true_vel)
    # ================================= TSE ================================
    TSE3_RMSE_vele = RMSE(TSE3_vele, ground_true_vel)  
    TSE2_RMSE_vele = RMSE(TSE2_vele, ground_true_vel) 

    # AKF_RMSE_vele = AKF_RMSE_vele.reshape(-1, 1)
    # AKF_RMSE_acce = AKF_RMSE_acce.reshape(-1, 1)

    # print results
    # print("--------------- Error Result -after stabilization ---------------")
    # print("------------------- RMSE -------------------")
    # print("AKF RMSE vel :", AKF_RMSE_vele)
    # print("AKF RMSE acc :", AKF_RMSE_acce)
    # print("AKF_Paper RMSE vel :", AKF_Paper_RMSE_vele)
    # print("AKF_Paper RMSE acc :", AKF_Paper_RMSE_acce)
    # print("KF RMSE vel :", KF_RMSE_vele)
    # print("KF RMSE acc :", KF_RMSE_acce)
    # print("LSF14 RMSE vel :", LSF_RMSE_vele)
    # print("LSF28 RMSE vel :", LSF28_RMSE_vele)
    # print("LSF28 RMSE acc :", LSF28_RMSE_acce)
    # print("LAE RMSE acc :", LAE_RMSE_acce)
    # print("CFD RMSE vel :", CFD_RMSE_vele)
    # print("CFD RMSE acc :", CFD_RMSE_acce)
    # print("BDE3 RMSE vel :", BDE3_RMSE_vele)
    # print("TSE3 RMSE vel :", TSE3_RMSE_vele)
    # print("TSE2 RMSE vel :", TSE2_RMSE_vele)
    # print("--------------------------------------------")

    # 建立誤差數據
    error_data = {
        "Method": ["AKF", "AKF", "LSF14", "LSF28", "LSF28", "LAE", "CFD", "CFD", "BDE3", "TSE3", "TSE2", "KF", "KF", "AKF_Paper", "AKF_Paper"],
        "Type":   ["RMSE_vel", "RMSE_acc", "RMSE_vel", "RMSE_vel", "RMSE_acc", "RMSE_acc", "RMSE_vel", "RMSE_acc", "RMSE_vel", "RMSE_vel", "RMSE_vel", "RMSE_vel", "RMSE_acc", "RMSE_vel", "RMSE_acc"],
        "Value":  [AKF_RMSE_vele, AKF_RMSE_acce, LSF_RMSE_vele, LSF28_RMSE_vele, LSF28_RMSE_acce, 
                LAE_RMSE_acce, CFD_RMSE_vele, CFD_RMSE_acce, BDE3_RMSE_vele, 
                TSE3_RMSE_vele, TSE2_RMSE_vele, KF_RMSE_vele, KF_RMSE_acce, AKF_Paper_RMSE_vele, AKF_Paper_RMSE_acce]
    }
    # 建立 DataFrame
    df = pd.DataFrame(error_data)
    # 存成 Excel
    # df.to_excel("error_record/RMSE_error_results.xlsx", index=False)

    # 計算MAE -> MAE_pos = np.mean(np.abs(pose - true_pos))
    # ================================= AKF ================================
    AKF_MAE_vele = MAE(vele, ground_true_vel)
    AKF_MAE_acce = MAE(acce, ground_true_acc)
    # ================================= AKF_Paper ================================
    AKF_Paper_MAE_vele = MAE(AKF_Paper_vele, ground_true_vel)
    AKF_Paper_MAE_acce = MAE(AKF_Paper_acce, ground_true_acc)
    # ================================= KF ================================
    KF_MAE_vele = MAE(KF_vele, ground_true_vel)
    KF_MAE_acce = MAE(KF_acce, ground_true_acc)
    # ================================= LSF ================================
    LSF_MAE_vele = MAE(LSF_vele, ground_true_vel)
    # ================================= LSF28 ================================
    LSF28_MAE_vele = MAE(LSF28_vele, ground_true_vel)
    LSF28_MAE_acce = MAE(LSF28_acce, ground_true_vel)
    # ================================= LAE ================================
    LAE_MAE_acce = MAE(LAE_acce, ground_true_acc)
    # ================================= CFD ================================
    CFD_MAE_vele = MAE(CFD_vele, ground_true_vel)
    CFD_MAE_acce = MAE(CFD_acce, ground_true_acc)
    # ================================= BDE3 ================================
    BDE3_MAE_vele = MAE(BDE3_vele, ground_true_vel)
    # ================================= TSE ================================
    TSE3_MAE_vele = MAE(TSE3_vele, ground_true_vel)  
    TSE2_MAE_vele = MAE(TSE2_vele, ground_true_vel) 

    # print results
    # print("------------------- MAE -------------------")
    # print("AKF MAE vel :", AKF_MAE_vele)
    # print("AKF MAE acc :", AKF_MAE_acce)
    # print("AKF_Paper MAE vel :", AKF_Paper_MAE_vele)
    # print("AKF_Paper MAE acc :", AKF_Paper_MAE_acce)
    # print("KF MAE vel :", KF_MAE_vele)
    # print("KF MAE acc :", KF_MAE_acce)
    # print("LSF14 MAE vel :", LSF_MAE_vele)
    # print("LSF28 MAE vel :", LSF28_MAE_vele)
    # print("LSF28 MAE acc :", LSF28_MAE_acce)
    # print("LAE MAE acc :", LAE_MAE_acce)
    # print("CFD MAE vel :", CFD_MAE_vele)
    # print("CFD MAE acc :", CFD_MAE_acce)
    # print("BDE3 MAE vel :", BDE3_MAE_vele)
    # print("TSE3 MAE vel :", TSE3_MAE_vele)
    # print("TSE2 MAE vel :", TSE2_MAE_vele)
    # print("--------------------------------------------")

    # 建立誤差數據
    error_data = {
        "Method": ["AKF", "AKF", "LSF14", "LSF28", "LSF28", "LAE", "CFD MA", "CFD MA", "BDE3", "TSE3", "TSE2", "KF", "KF", "AKF_Paper", "AKF_Paper"],
        "Type":   ["MAE_vel", "MAE_acc", "MAE_vel", "MAE_vel", "MAE_acc", "MAE_acc", "MAE_vel", "MAE_acc", "MAE_vel", "MAE_vel", "MAE_vel", "MAE_vel", "MAE_acc", "MAE_vel", "MAE_acc"],
        "Value":  [AKF_MAE_vele, AKF_MAE_acce, LSF_MAE_vele, LSF28_MAE_vele, LSF28_MAE_acce, 
                LAE_MAE_acce, CFD_MAE_vele, CFD_MAE_acce, BDE3_MAE_vele, 
                TSE3_MAE_vele, TSE2_MAE_vele, KF_MAE_vele, KF_MAE_acce, AKF_Paper_MAE_vele, AKF_Paper_MAE_acce]
    }
    # 建立 DataFrame
    df = pd.DataFrame(error_data)
    # 存成 Excel
    # df.to_excel("error_record/MAE_error_results.xlsx", index=False)

    # ================================== plot RMSE and MAE =====================================
    # plot RMSE
    plt.figure(figsize=(10, 7))
    plt.suptitle("RMSE and MAE Result -after stabilization", fontsize=14, fontweight='bold')
    plt.subplot(2, 2, 1)
    plt.title("Vel RMSE Result")
    # x = ['AKF', 'LSF14', 'LSF28', 'TSE2', 'TSE3', 'BDE3', 'CFD', 'KF']
    # h = [AKF_RMSE_vele, LSF_RMSE_vele, LSF28_RMSE_vele, TSE2_RMSE_vele, TSE3_RMSE_vele, BDE3_RMSE_vele, CFD_RMSE_vele, KF_RMSE_vele]
    # c = ['skyblue', 'orange', 'green', 'red', 'purple', 'pink', 'brown', 'blue']
    x = ['Proposed Method', 'LAE', 'LSF28', 'CFD MA', 'KF', 'Paper Method']
    h = [AKF_RMSE_vele, LSF_RMSE_vele, LSF28_RMSE_vele, CFD_RMSE_vele, KF_RMSE_vele, AKF_Paper_RMSE_vele]
    c = ['red', 'skyblue', 'orange', 'green', 'purple', 'pink']
    bars = plt.bar(x, h, color=c, width=0.2)
    for bar in bars:
        yval = bar.get_height()  # 取得 bar 的高度（數值）
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.8f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.xticks(x, x)
    plt.xlabel('Method')
    plt.ylabel('rad/s')
    # plt.legend()

    plt.subplot(2, 2, 2)
    x = np.arange(2)
    width = 0.4
    plt.title("Acc RMSE Result") 
    x = ['AKF', 'LAE', 'LSF28', 'CFD MA', 'KF', 'AKF_Paper']
    h = [AKF_RMSE_acce, LAE_RMSE_acce, LSF28_RMSE_acce, CFD_RMSE_acce, KF_RMSE_acce, AKF_Paper_RMSE_acce]
    c = ['red', 'skyblue', 'orange', 'green', 'purple', 'pink']
    bars = plt.bar(x, h, color=c, width=0.2)
    for bar in bars:
        yval = bar.get_height()  # 取得 bar 的高度（數值）
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.8f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.xticks(x, x)
    # plt.yscale('log')
    plt.xlabel('Method')
    plt.ylabel('rad/s^2')
    # plt.legend()

    plt.subplot(2, 2, 3)
    plt.title("Vel MAE Result")
    # x = ['AKF', 'LSF14', 'LSF28', 'TSE2', 'TSE3', 'BDE3', 'CFD', 'KF']
    # h = [AKF_MAE_vele, LSF_MAE_vele, LSF28_MAE_vele, TSE2_MAE_vele, TSE3_MAE_vele, BDE3_MAE_vele, CFD_MAE_vele, KF_MAE_vele]
    # c = ['skyblue', 'orange', 'green', 'red', 'purple', 'pink', 'brown', 'blue']
    x = ['AKF', 'LSF14', 'LSF28', 'CFD MA', 'KF', 'AKF_Paper']
    h = [AKF_MAE_vele, LSF_MAE_vele, LSF28_MAE_vele, CFD_MAE_vele, KF_MAE_vele, AKF_Paper_MAE_vele]
    c = ['red', 'skyblue', 'orange', 'green', 'purple', 'pink']
    bars = plt.bar(x, h, color=c, width=0.2)
    for bar in bars:
        yval = bar.get_height()  # 取得 bar 的高度（數值）
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.8f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.xticks(x, x)
    plt.xlabel('Method')
    plt.ylabel('rad/s')
    # plt.legend()
    
    plt.subplot(2, 2, 4)
    plt.title("Acc MAE Result")
    x = ['AKF', 'LAE', 'LSF28', 'CFD MA', 'KF', 'AKF_Paper']
    h = [AKF_MAE_acce, LAE_MAE_acce, LSF28_MAE_acce, CFD_MAE_acce, KF_MAE_acce, AKF_Paper_MAE_acce]
    c = ['red', 'skyblue', 'orange', 'green', 'purple', 'pink']
    bars = plt.bar(x, h, color=c, width=0.2)
    for bar in bars:
        yval = bar.get_height()  # 取得 bar 的高度（數值）
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.8f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.xticks(x, x)
    # plt.yscale('log')
    plt.xlabel('Method')
    plt.ylabel('rad/s^2')
    # plt.legend()
    plt.tight_layout()
    # 存圖
    if save_png == 1:
        plt.savefig(f"{folder_path3}/AKF誤差比較_穩定後.png", format="png", dpi=300)
    if save_jpg == 1:
        plt.savefig(f"{folder_path3}/AKF誤差比較_穩定後.jpg", format="jpg", dpi=300)
    # plt.close()