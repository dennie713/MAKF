import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.linalg import qr
from scipy.linalg import qr, cholesky

## 速度\加速度Q值分開調整
def SqrAKF2(dt, Pos):
    A = np.array([[1, dt, 0.5*dt**2],
                  [0, 1, dt],
                  [0, 0, 1 ]])
    B = np.array([[0.5*dt**2],
                  [dt],
                  [1]])
    # u = AccCmd
    C = np.array([[1, 0, 0]]) 
    
    # 不用事先計算任何相關數值
    # Q = np.array([[0.01, 0, 0],
    #               [0, 1, 0],
    #               [0, 0, 100]]) 
    Q = np.array([[0.01, 0, 0],
                  [0, 0.01, 0],
                  [0, 0, 0.01]]) 
    Q = np.array([[0.1, 0, 0],
                  [0, 0.01, 0],
                  [0, 0, 0.001]])
    Q = np.array([[0.01, 0.01, 0.01],
                  [0.01, 0.01, 0.01],
                  [0.01, 0.01, 0.01]])
    Q = np.array([[1e-4, 1e-4, 1e-4],
                  [1e-4, 1e-4, 1e-4],
                  [1e-4, 1e-4, 1e-4]])
    Q = np.array([[1e-12, 1e-09, 1e-06],
                    [1e-09, 1e-06, 1e-03],
                    [1e-06, 1e-03, 1e+00]])
    # Q = np.array([[1e-4, 0.01, 0.01],
    #               [0.01, 1e-4, 0.01],
    #               [0.01, 0.01, 1e-4]])
    Q = np.array([[1e-4, 0, 0],
                  [0, 1e-4, 0],
                  [0, 0, 1e-4]])
    # Q = 0.01 * np.eye(3)
    # Q = np.array([[1e-2, 0, 0],
    #               [0, 1e-2, 0],
    #               [0, 0, 1e-2]])
    # Q = np.array([[1e-6, 0, 0],
    #               [0, 1e-6, 0],
    #               [0, 0, 1e-6]])
    # Q = np.array([[1e-8, 0, 0],
    #               [0, 1e-8, 0],
    #               [0, 0, 1e-8]])
    # Q = np.array([[1e-6, 1e-4, 1e-2],
    #               [1e-4, 1e-3, 1e-1],
    #               [1e-2, 1e-1, 1e0]])
    # Q = np.array([[1e-10, 1e-9, 1e-7],
    #               [1e-9, 1e-7, 1e-4],
    #               [1e-7, 1e-4, 1e0]])
    # Q = np.array([[1e-6, 1e-5, 1e-4],
    #               [1e-5, 1e-4, 1e-3],
    #               [1e-4, 1e-3, 1e-2]])
    # Q = np.array([[1e-6, 1e-5, 1e-5],
    #               [1e-5, 1e-4, 1e-3],
    #               [1e-5, 1e-3, 1e-0]])
    # Q = np.array([[1, 0, 0],
    #               [0, 1, 0],
    #               [0, 0, 1]])  
    # Q = np.array([[0.001, 0.01, 0.1],
    #               [0.01, 0.001, 0.01],
    #               [0.1, 0.01, 0.001]]) 
    # Q = np.array ([[1.37318165e+04,8.23669486e-03,8.23669486e+00],
    #                 [8.23669486e-03,3.52812352e+04,2.56892899e+04],
    #                 [8.23669486e+00,2.56892899e+04,1.30035431e+06]])
    # Q = np.array ([[1.15753083e-01,1.44723478e-01,1.44723478e+02],
    #                 [1.44723478e-01,5.24216051e+01,4.06162767e+05],
    #                 [1.44723478e+02,4.06162767e+05,2.01654777e+06]]) # 15000筆之最小Q without noise
    # Q = np.array ([[6.88107483e-02,1.44723478e-01,1.44723478e+02],
    #                 [1.44723478e-01,1.59461490e+01,4.06162767e+05],
    #                 [1.44723478e+02,4.06162767e+05,4.79293703e+06]]) # 15000筆之最小Q with noise
    # Q = np.array ([[2.29063303e-01,1.44723478e-01,1.44723478e+02],
    #                 [1.44723478e-01,8.74873112e+01,4.06162767e+05],
    #                 [1.44723478e+02,4.06162767e+05,3.99632011e+06]]) # 1000筆之最小Q without noise
    # Q = np.array ([[1.92789882e-01,1.44723478e-01,1.44723478e+02],
    #                 [1.44723478e-01,6.13500828e+01,4.06162767e+05],
    #                 [1.44723478e+02,4.06162767e+05,5.06160834e+06]]) # 1000筆之最小Q with noise
    # Q = np.array ([[1.95385210e-01,1.44723478e-01,1.44723478e+02],
    #                  [1.44723478e-01,6.27003545e+01,4.06162767e+05],
    #                  [1.44723478e+02,4.06162767e+05,5.19795402e+06]])
#     Q = np.array ([[1.61840821e-01,1.27516429e+00,1.23241483e+02],
#  [1.27516429e+00,1.55113034e+02,8.02527454e+05],
#  [1.23241483e+02,8.02527454e+05,2.18372549e+04]])
    # u_a, u_v用km去調整
    # Q = np.array ([[2.88889287e+00,1.44723478e-01,1.44723478e+02],
    #                  [1.44723478e-01,1.72881162e+00,4.06162767e+05],
    #                  [1.44723478e+02,4.06162767e+05,2.36342967e+10]]) 
    
    # Q by variance Q = A@sigma@A.T
    # Q = np.array([[1.25124714e+01, 1.27516429e+00, 1.23241483e+02],
    #                 [1.27516429e+00, 1.74838225e+03, 8.02527454e+05],
    #                 [1.23241483e+02, 8.02527454e+05, 5.35272247e+08]]) # sin
    # Q = np.array([[0.01, 1.27516429e+00, 1.23241483e+02],
    #                 [1.27516429e+00, 0.01, 8.02527454e+05],
    #                 [1.23241483e+02, 8.02527454e+05, 0.01]]) # sin
    # Q = np.array([[1.64521896e-06, 1.35746221e-05, 1.00125342e-04],
    #             [1.35746221e-05, 1.17514489e-04, 2.37265766e-03],
    #             [1.00125342e-04, 2.37265766e-03, 1.02581682e+00]]) # scara
    # Q = np.array([[0.01, 1.35746221e-05, 1.00125342e-04],
    #             [1.35746221e-05, 0.01, 2.37265766e-03],
    #             [1.00125342e-04, 2.37265766e-03, 0.01]]) # scara
    # Q = np.array([[0.1, 1.27516429e+00, 1.23241483e+02],
    #                 [1.27516429e+00, 0.01, 8.02527454e+05],
    #                 [1.23241483e+02, 8.02527454e+05, 0.001]]) # sin
    # Q = np.array([[3.12074048e-12, 3.95791583e-09, 3.95390581e-06],
    #                 [3.95791583e-09, 5.27454910e-06, 5.27054108e-03],
    #                 [3.95390581e-06, 5.27054108e-03, 5.27053707e+00]]) # variance
    # Q = np.array([[2.25419019e-10, 1.79357357e-09, 1.71851852e-07],
    #                 [1.79357357e-09, 8.76395395e-07, 9.59723724e-04],
    #                 [1.71851852e-07, 9.59723724e-04, 1.91990390e+00]])
    # Q = np.array([[1.88180523e-12, 2.43791389e-09, 2.43791389e-06],
    #                 [2.43791389e-09, 3.25024925e-06, 3.25024925e-03],
    #                 [2.43791389e-06, 3.25024925e-03, 3.25024925e+00]]) # exp1
    # Q = np.array([[3.11761662e-12, 3.95395395e-09, 3.94994795e-06],
                    # [3.95395395e-09, 5.26926927e-06, 5.26526527e-03],
                    # [3.94994795e-06, 5.26526527e-03, 5.26526126e+00]]) # exp2

    
    # R = 0.00126*2 # 3*10e-4 # 3000 # 5000 # 5000 #150 #500 #1000 #100 #10 #1.5 #1 #與誤差有關 -> 影響平滑度
    # R = 0.0022151714012120923
    R = 0.01
    # R = 1.1966744310659976e-07
    P = np.array([[1e-4, 0, 0],
                  [0, 1e-4, 0],
                  [0, 0, 1e-4]])
    # P = np.array([[1e-4, 1e-4, 1e-4],
    #                 [1e-4, 1e-4, 1e-4],
    #                 [1e-4, 1e-4, 1e-4]])
    P = np.array([[1e-2, 1e-2, 1e-2],
                    [1e-2, 1e-2, 1e-2],
                    [1e-2, 1e-2, 1e-2]])
    # P = np.array([[1e-5, 1e-5, 1e-5],
    #                 [1e-5, 1e-5, 1e-5],
    #                 [1e-5, 1e-5, 1e-5]])
    # P = np.array([[1e-6, 1e-6, 1e-6],
    #                 [1e-6, 1e-6, 1e-6],
    #                 [1e-6, 1e-6, 1e-6]])
    # P = np.array([[1e-8, 1e-8, 1e-8],
    #                 [1e-8, 1e-8, 1e-8],
    #                 [1e-8, 1e-8, 1e-8]])
    P = np.array([[1e-10, 1e-10, 1e-10],
                    [1e-10, 1e-10, 1e-10],
                    [1e-10, 1e-10, 1e-10]])
    # P = 0.01 * np.eye(3)
    # P = np.array([[1e3, 1e3, 1e3],
                    # [1e3, 1e3, 1e3],
                    # [1e3, 1e3, 1e3]])
    # P = np.array([[2.251936e-10, 1.791780e-09, 1.716800e-07],
    #             [1.791780e-09, 8.755190e-07, 9.587640e-04],
    #             [1.716800e-07, 9.587640e-04, 1.917984e+00]]) # exp2
    # P = np.array([[1.61666696e-06, 1.33466683e-05, 9.81673270e-05],
    #                 [1.33466683e-05, 1.13681196e-04, 1.34549400e-03],
    #                 [9.81673270e-05, 1.34549400e-03, 1.02479100e+00]]) # exp1
    # P = np.array([[1e-4, 0, 0],
    #               [0, 0, 0],
    #               [0, 0, 0]])
    # P = np.array([[ 1.25376079e+01,  2.52943116e-01, -4.96150568e+02],
    #             [ 2.52943116e-01,  6.78389579e+02,  2.67310130e+05],
    #             [-4.96150568e+02,  2.67310130e+05,  5.35777931e+08]])
    # P = np.array([[1e-8, 1e-8, 1e-8],
    #                 [1e-8, 1e-8, 1e-8],
    #                 [1e-8, 1e-8, 1e-8]])
    Wt = 0
    pose = np.zeros(len(Pos))
    vele = np.zeros(len(Pos))
    acce = np.zeros(len(Pos))
    xm = np.zeros((3, 1))  
    Pm = P
    u_p_values = []
    u_v_values = []
    u_a_values = []
    y_values = []
    delta_x_values = []
    Q_acc = []
    Q_vel = []
    Q_pos = []
    Q_0err = []
    Q_save = []
    v_data = [0]
    a_data = [0, 0]
    v_cov_data = []
    a_cov_data = []
    ek_2_data = []

    x_k_update_data = []
    k_y_data = []
    x_tel = []
    x_true_data = [] 
    x_true_data_noise = []
    x_k_predict_data = []

    P_k_update_data = []
    KCP_data = []

    count0 = 0
    count1 = 0
    count2 = 0

    v1_values = []
    v2_values = []
    a1_values = []
    a2_values = []

    vel1_values = []
    vel2_values = []
    acc1_values = []
    acc2_values = []

    vele_data = []
    acce_data = []

    star_time = time.time()
    for i in range(len(Pos)): # m = measurement;p = predict len(pos)
        #---------------------------KF---------------------------#
        # Pp = np.dot(np.dot(A, Pm), A.T) + Q
        # print("Q =", Q)
        # print("Pp =", Pp)
        # xp = np.dot(A, xm) + Wt
        # Km = np.dot(Pp, C.T) / (np.dot(np.dot(C, Pp), C.T) + R)
        # dk = (Pos[i] - np.dot(C, xp)) # dk = zk - hk*xk
        # y = (Pos[i] - np.dot(C, xp))
        # k_y = Km @ y
        # xm = xp + np.dot(Km, y) # =x_hat
        # ek = (Pos[i] - np.dot(C, xm)) # ek = zk - hk*xk+1
        # Pm = np.dot((np.eye(3) - np.dot(Km, C)), Pp)
        # KCP = np.dot((np.dot(Km, C)), Pp)

        #---------------------------SqrKF---------------------------#
        # S = np.eye(3)  # P 的平方根（Cholesky 分解）
        S = np.linalg.cholesky(Pm)
        F = A  # 狀態轉移矩陣
        # Q = (Q + Q.T) / 2
        # epsilon = 1e-4
        # Q += epsilon * np.eye(Q.shape[0])           
        # Q_sqrt = np.linalg.cholesky(Q) # 過程噪聲的平方根
        Q_sqrt, _ = np.linalg.qr(Q)
        H = C  # 觀測矩陣
        R_sqrt = np.array([[0.01]])  # 觀測噪聲的平方根

        # 預測步驟
        xp = np.dot(A, xm)
        S_pred = np.hstack([F @ S, Q_sqrt])  # 組合矩陣
        print("S_pred =", S_pred)
        # S_pred, _ = qr(S_pred, mode='economic')  # QR 分解
        S_pred, r = np.linalg.qr(S_pred)  # QR 分解
        # print("r =", r)
        S_pred = S_pred.T  # 轉置回來
        print("S_pred =", S_pred)

        # 觀測更新
        y = (Pos[i] - np.dot(C, xp))
        Km = np.dot(S_pred, H.T) / (np.dot(np.dot(H, S_pred), H.T) + R)
        k_y = Km @ y
        xm = xp + np.dot(Km, y)
        S_update = np.hstack([S_pred, H.T @ R_sqrt])
        # S_update, _ = qr(S_update, mode='economic')
        S_update, _ = np.linalg.qr(S_update)
        S_update = S_update.T
        
        # Q = Q_sqrt
        # Pm = S
        Q = Q_sqrt @ Q_sqrt.T
        # Pm = S @ S.T
        # print("Pm =", Pm)
        Pm = S_update @ S_update.T
        Pp = S_pred @ S_pred.T
        # print("Pp =", Pp)
        KCP = np.dot((np.dot(Km, C)), Pp)

    # #--------------------------------------------數據儲存--------------------------------------------#
        # x_data_all
        x_k_update_data.append(xm.flatten())
        k_y_data.append(k_y.flatten())
        x_true_data.append(xm[0].flatten())
        x_tel = np.array(x_true_data) - np.array(x_k_update_data)
        # x_tel.append(xm.flatten())
        x_true_data_noise = np.append(x_true_data_noise, Pos[i])
        x_true_data_noise = np.expand_dims(x_true_data_noise, axis=1)
        # print("x_true_data_noise.shape =", x_true_data_noise.shape)
        x_k_predict_data.append(xp.flatten())
        # P_data_all
        P_k_update_data.append(Pm.flatten())
        KCP_data.append(KCP.flatten())
 
    #--------------------------------------------Q值自適應--------------------------------------------#
        ##-------位置求Q-------##
        # print("-------位置求Q-------")
        ## 求M
        u_p = (Pos[i]- xm[0]) # 實際值-卡爾曼估測值
        print("u_p=", u_p)
        u_p_values.append(u_p)
        n = i + 1
        N = 10
        u_sqr = [val**2 for val in u_p_values[:n]]
        # M = sum(u_sqr[:n])/n
        M = sum(u_sqr[n-N:n])/N
        ## 求G_telda
        Y = np.dot(np.dot(C, Pp), C.T) + R
        # print("Y =", Y)
        G_tel = Km[0]**2 * Y
        ## 求G_hat
        delta_x = xm[0] - xp[0] # x - x-
        delta_x_values.append(delta_x)
        m = i + 1
        delta_x_values_sqr = [val**2 for val in delta_x_values[:m]]
        # G_hat = sum(delta_x_values_sqr[:m]) / m
        G_hat = sum(delta_x_values_sqr[m - N:m]) / N
        ## 求S
        G = G_hat/G_tel
        print("G0=", G)
        a = 1e-1
        # a = 0.5
        a = 1 
        S = np.maximum(a, G_hat/G_tel)
        # S = G_hat/G_tel
        # if i == 0:
        #     S = 1
        if G>1:
            count0 = count0 + 1
        ## 求Q_hat
        Q_hat = S * M
        # Q_hat = np.maximum(Q_hat, 1e-14)
        # a = Q_hat
        # Q_hat_matrix = Q
        Q[0, 0] = Q_hat
        ## 更新Q值
        # Q_new = Q_hat_matrix
        # Q = Q_new
        Q_pos.append(Q[0, 0])
        # MIN_Q_VALUE[1, 1] = np.mean(Q_vel)
        # print("--------------------------------------------------")
        
        ##-------速度求Q-------##
        # print("-------速度求Q-------")
        ## 求M
        u_p = (Pos[i] - xm[0]) # 實際值-卡爾曼估測值

    #--------------------------------------------------------------------------#

        if i == 0:
            #1.61666696e-06, 1.33466683e-05
            # u_v = (1.33466683e-05/1.61666696e-06)* Pos[i] - xm[1]
            u_v = (1/1)* Pos[i] - xm[1]
            # u_v = 0 
        
        else:
        # if i >= 0:
            v1 = (Km[1] / Km[0])
            if v1 == 0 or v1 == float('inf'):
                v1 = 1
            v1_values.append(v1)
            s = 1
            # M = sum(u_sqr[:n])/n
            # v1 = sum(v1_values[n-s:n])/s
            x_mean = sum(Pos[:i])/(i+1)
            # print("x_mean =", x_mean)
            # v_mean = sum(xm[:i])/i
            # u_v1 = v1 * (Pos[i] - x_mean) + v_mean
            u_v1 = v1 * Pos[i]
            print("u_v1 =", u_v1)
            v2 = (Pm[0][1] / Pm[0][0])
            if v2 == 0 or v2 == float('inf'):
                v2 = 1
            v2_values.append(v2)
            # M = sum(u_sqr[:n])/n
            # v2 = sum(v2_values[n-N:n])/N
            # u_v2 = v2 * (Pos[i] - x_mean) + v_mean
            u_v2 = v2 * Pos[i]
            print("u_v2 =", u_v2)
            alpha = 0.5 # 越小越平滑
            # alpha = v1 / (v1 + v2)
            u_v = (1-alpha) * u_v1 + alpha * u_v2 - xm[1]
            print("u_v =", u_v)

        #-----------------------------儲存模擬速度----------------------------------#
        ## 用Q求速度
            vel1 = u_v1
            vel1_values.append(vel1)
        ## 用P求速度
            vel2= u_v2
            vel2_values.append(vel2)
        #--------------------------------------------------------------------------#

        u_v_values.append(u_v)
        n = i + 1
        # N = 5
        u_sqr = [val**2 for val in u_v_values[:n]]
        # u_sqr = u_sqr * 1e3
        # M = sum(u_sqr[:n])/n
        M = sum(u_sqr[n-N:n])/N
        M = M * 1e0
        ## 求G_tel
        G_tel = Km[1]**2 * Y
        ## 求G_hat
        delta_x = xm[1] - xp[1] # x - x-
        delta_x_values.append(delta_x)
        m = i + 1
        delta_x_values_sqr = [val**2 for val in delta_x_values[:m]]
        # G_hat = sum(delta_x_values_sqr[:m]) / m
        G_hat = sum(delta_x_values_sqr[m - N:m]) / N
        ## 求S
        G = G_hat/G_tel
        b = 1e-2
        b = 1e-1
        b = 1
        S = np.maximum(b, G_hat/G_tel)
        # S = G_hat/G_tel
        print("G1=", G)
        if S > b:
            count1 = count1 + 1
        ## 求Q_hat
        Q_hat = S * M
        Q[1, 1] = Q_hat
        Q_vel.append(Q[1, 1])

        # print("--------------------------------------------------")

        ##-------加速度求Q-------##
        # print("-------加速度求Q-------")
        ## 求M
        u_p = (Pos[i] - xm[0]) # y(k)-x_hat(k)  實際值-卡爾曼估測值

    #--------------------------------------------------------------------------#

        if i == 0:
            # 1.61666696e-06, 1.33466683e-05, 9.81673270e-05
            # u_a = (9.81673270e-05/1.61666696e-06) * Pos[i] - xm[2]
            u_a = (1/1)* Pos[i] - xm[2]
            # u_a = 0
    
        else:
        # if i >= 0:
            a1 = (Km[2] / Km[0])
            if a1 == 0 or a1 == float('inf'):
                a1 = 1
            a1_values.append(a1)
            # N = 5
            s = 1
            # M = sum(u_sqr[:n])/n
            # a1 = sum(a1_values[n-s:n])/s
            # u_a1 = a1 * (Pos[i] - x_mean) + a_mean
            u_a1 = a1 * Pos[i]
            print("u_a1 =", u_a1)
            a2 = (Pm[0][2] / Pm[0][0])
            if a2 == 0 or a2 == float('inf'):
                a2 = 1
            a2_values.append(a2)
            N = 5
            # M = sum(u_sqr[:n])/n
            # a2 = sum(a2_values[n-N:n])/N
            # u_a2 = a2 * (Pos[i] - x_mean) + a_mean
            u_a2 = a2 * Pos[i]
            print("u_a2 =", u_a2)   
            alpha = 0.5 #越小越平滑 # u_v:0 ，u_a:0.1
            # alpha = a1 / (a1 + a2)
            u_a = (1-alpha) * u_a1 + alpha * u_a2 - xm[2]
            print("u_a =", u_a)
        
        #-----------------------------儲存模擬速度----------------------------------#
        ## 用Q求加加速度
            acc1 = u_a1
            acc1_values.append(acc1)
        ## 用P求加速度
            acc2= u_a2
            acc2_values.append(acc2)
        #--------------------------------------------------------------------------#
        
        u_a_values.append(u_a)
        n = i + 1
        # N = 5
        u_sqr = [val**2 for val in u_a_values[:n]]
        # M = sum(u_sqr[:n])/n
        M = sum(u_sqr[n-N:n])/N
        M = M * 1e0 *4 # M越小越平滑，越大追越準
        ## 求G_telda
        Y = np.dot(np.dot(C, Pp), C.T) + R
        G_tel = Km[2]**2 * Y
        ## 求G_hat
        delta_x = xm[2] - xp[2] # x - x-
        print("delta_x =", delta_x)
        delta_x_values.append(delta_x)
        m = i + 1
        delta_x_values_sqr = [val**2 for val in delta_x_values[:m]]
        # G_hat = sum(delta_x_values_sqr[:m]) / m
        G_hat = sum(delta_x_values_sqr[m - N:m]) / N
        ## 求S
        print("G_hat=", G_hat)
        print("G_tel=", G_tel)
        G = G_hat/G_tel
        # S = np.maximum(1, G_hat/G_tel)
        c = 1e-4
        c = 1e-1
        c = 1
        S = np.maximum(c, G_hat/G_tel)
        # S = G_hat/G_tel
        print("G2=", G)
        print("-----------------")
        # if i == 0:
        #     S = 1
        if S > c:
            count2 = count2 + 1
        ## 求Q_hat
        Q_hat = S * M 
        # Q_hat = np.maximum(Q_hat, 1e-14)

        # Q_hat_matrix = Q
        Q[2, 2] = Q_hat
        Q_acc.append(Q[2, 2])
        Q_save.append(Q.flatten())

        pose[i] = xm[0]
        vele[i] = xm[1]
        acce[i] = xm[2]

        # print(i)
        vele_data.append(vele[i]) 
        # print("vele_data =", vele_data)
        # if i == 0
        #     v_mean = sum(vele_data[:i]) / 1
        # else:
        v_mean = sum(vele_data[:i]) / (i+1)

        acce_data.append(acce[i]) 
        # if i == 0:
        #     a_mean = sum(acce_data[:i]) / 1
        # else:
        a_mean = sum(acce_data[:i]) / (i+1)

    #------------------------------------------------資料儲存---------------------------------------------#
        x_data_all = np.concatenate((x_k_update_data, k_y_data, x_tel, x_true_data, x_true_data_noise, x_k_predict_data), axis=1)# me
        P_data_all = np.concatenate((P_k_update_data, KCP_data), axis=1)# me
        # print("u_p_values =", u_p_values)

    print("count0 =", count0)
    print("count1 =", count1)
    print("count2 =", count2)
    end_time = time.time()
    print("執行時間：", end_time - star_time)
    print("平均時間：", (end_time - star_time) / len(Pos))

    return pose, vele, acce, Q_pos, Q_acc, Q_vel, u_p_values, u_v_values, u_a_values, Q_save, x_data_all, P_data_all, vel1_values, vel2_values, acc1_values, acc2_values

