import numpy as np
import matplotlib.pyplot as plt
import zero_phase_filter, CFD
# from other_methods import LAE, CFD, LSF, TSE, BDE
# from KF_method import KF, AKF_modify_v1, AllQs, AKF_GLS, AKF_old, AKF, SqrAKF2, AKF_smoother, MY_AKF, EKF, UKF, KalmanFilter, RTSsmoother

########################################################## main ##############################################################
if __name__ == "__main__":
    dt = 0.001      
    start_size = 0 # 1700
    data_size = 120000
    t = np.arange(0, (data_size - start_size), 1)
    total_time = (data_size - start_size) / 1000 #1.5
    
#-----------------------------------二軸收回資料-------------------------------------------#
    path = 'real_dataset/scara.txt'
    data = np.genfromtxt(path, delimiter='\t')
    # pos_cmd1 = data[start_size:data_size, 0]
    # pos_cmd2 = data[start_size:data_size, 1]
    # vel_cmd1 = data[start_size:data_size+3, 2]
    # vel_cmd2 = data[start_size:data_size+3, 3]
    # acc_cmd1 = (vel_cmd1[2:data_size+2-start_size] - vel_cmd1[:data_size-start_size])/(2*dt)
    # acc_cmd2 = (vel_cmd2[2:data_size+2-start_size] - vel_cmd2[:data_size-start_size])/(2*dt)
    pos_exp1 = data[start_size:data_size, 6]
    pos_exp2 = data[start_size:data_size, 7]
    # # 加入更多雜訊
    # pos_exp2_addNoise = pos_exp2 + np.random.normal(0, 0.05, len(pos_exp2))
    # vel_exp1 = data[start_size:data_size, 8]
    # vel_exp2 = data[start_size:data_size, 9]

#-------------------------------------------------------------------#
    # path = 'real_dataset/6axis_1.txt' """6軸共有三組不同的收回資料"""
    # data = np.genfromtxt(path, delimiter='\t')
    # # print("shape =", data.shape)
    # data = data.reshape(100000, 19)
    # pos_exp1 = data[start_size:data_size, 0]
    # pos_exp2 = data[start_size:data_size, 1]
    # pos_exp3 = data[start_size:data_size, 2]
    # pos_exp4 = data[start_size:data_size, 3]
    # pos_exp5 = data[start_size:data_size, 4]
    # pos_exp6 = data[start_size:data_size, 5]
    # x_true_data_noise = np.array(pos_exp1) 
    # # print("shape =", x_true_data_noise.shape)


    # 零相位濾波器
    filtered_x_true_data_noise1 = zero_phase_filter.zero_phase_filter(3, 50/12, np.array(pos_exp1)) # 浩倫學長:50/12
    filtered_x_true_data_noise2 = zero_phase_filter.zero_phase_filter(3, 50/12, np.array(pos_exp2)) # 浩倫學長:50/12
    # 儲存濾波後的位置資料
    filtered_x_true_data_noise = np.concatenate((filtered_x_true_data_noise1.reshape(-1, 1), filtered_x_true_data_noise2.reshape(-1, 1)), axis=1)
    
    # 速度及加速度的Ground Truth計算:對濾波後的位置資料進行微分
    CFD_pose1, CFD_vele1, CFD_acce1 = CFD.CFD(filtered_x_true_data_noise1)
    CFD_pose2, CFD_vele2, CFD_acce2 = CFD.CFD(filtered_x_true_data_noise2)
    # 儲存濾波後的位置、速度及加速度資料
    filtered_x_true_data_groundtruth = np.concatenate((CFD_pose1.reshape(-1, 1), CFD_vele1.reshape(-1, 1), CFD_acce1.reshape(-1, 1), CFD_pose2.reshape(-1, 1), CFD_vele2.reshape(-1, 1), CFD_acce2.reshape(-1, 1)), axis=1)

    # np.savetxt('./real_dataset/filtered_scara_1_120000.txt', filtered_x_true_data_noise, delimiter=' ')
    np.savetxt('./real_dataset/groundtruth_scara_1_120000.txt', filtered_x_true_data_groundtruth, delimiter=' ')
