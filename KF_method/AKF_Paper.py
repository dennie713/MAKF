import numpy as np
import matplotlib.pyplot as plt

## 速度\加速度Q值分開調整
def AKF_Paper(dt, Pos):
    A = np.array([[1, dt, 0.5*dt**2],
                  [0, 1, dt],
                  [0, 0, 1 ]])
    B = np.array([[0.5*dt**2],
                  [dt],
                  [1]])
    # u = AccCmd
    C = np.array([[1, 0, 0]]) 
    
    # Q = np.array([[0.0, 0, 0],
    #               [0, 0.0, 0],
    #               [0, 0, 0.0]]) 
    # # 弦波Q值
    # c = 5.0          # 振幅
    # # 可調參數
    # b = 0.01
    # omega = 2 * np.pi # 角頻率（1 Hz）
    # sigma_a2 = b * (c * omega**2)**2
    # sigma_a2 = 1
    # Q = sigma_a2 * np.array([[dt**5/20, dt**4/8, dt**3/6],
    #                             [dt**4/8, dt**3/3, dt**2/2],
    #                             [dt**3/6, dt**2/2, dt]])
    # 不用事先計算任何相關數值
    # Q = np.array([[0.01, 0, 0],
    #               [0, 1, 0],
    #               [0, 0, 100]]) 
    # Q = np.array([[0.01, 0, 0],
    #               [0, 0.01, 0],
    #               [0, 0, 0.01]]) 
    # Q = np.array([[0.1, 0, 0],
    #               [0, 0.01, 0],
    #               [0, 0, 0.001]]) 
    # Q = np.array([[0.1, 0.01, 0.01],
    #               [0.01, 0.01, 0.01],
    #               [0.01, 0.01, 0.001]]) 
    # Q = np.array([[1e-4, 0, 0],
    #               [0, 1e-4, 0],
    #               [0, 0, 1e-4]])
    Q = np.array([[1e-2, 0, 0],
                [0, 1e-2, 0],
                [0, 0, 1e-2]])
    Q = np.array([[1e-6, 0, 0],
                  [0, 1e-6, 0],
                  [0, 0, 1e-6]])
    Q = np.array([[1e-6, 0, 0],
                  [0, 1e-4, 0],
                  [0, 0, 1e0]])
    # Q = np.array([[1e-6, 1e-6, 1e-6],
    #               [1e-6, 1e-6, 1e-6],
    #               [1e-6, 1e-6, 1e-6]])
    # Q = np.array([[1e-3, 0, 0],
    #             [0, 1e-3, 0],
    #             [0, 0, 1e-2]])
    # Q = np.array([[3.1176166156721103e-12, 0.00000000e+00, 0.00000000e+00],
    #             [0.00000000e+00, 5.269269269360047e-06, 0.00000000e+00],
    #             [0.00000000e+00, 0.00000000e+00, 5.265261257343797]])
    # 用AKF找到的收斂Q值 -scara 1
    # Q = np.array([[1.658019520905252685e-03, 0.00000000e+00, 0.00000000e+00],
    #             [0.00000000e+00, 8.127325136584291967e-03, 0.00000000e+00],
    #             [0.00000000e+00, 0.00000000e+00, 2.345862893956421431e+01]])
    # 2.361472929567382147e-04 0.000000000000000000e+00 0.000000000000000000e+00 0.000000000000000000e+00 7.130347351307663936e-03 0.000000000000000000e+00 0.000000000000000000e+00 0.000000000000000000e+00 3.669123637039850223e+02
    # 用AKF找到的收斂Q值 -取第12000筆
    # Q = np.array([[2.169991324592342901e-07, 0.00000000e+00, 0.00000000e+00],
    #             [0.00000000e+00, 9.092987158325130099e-05, 0.00000000e+00],
    #             [0.00000000e+00, 0.00000000e+00, 2.953710598644237706e+01]])
    # scara 2
    # Q = np.array([[2.361472929567382147e-04, 0.00000000e+00, 0.00000000e+00],
    #             [0.00000000e+00, 7.130347351307663936e-03, 0.00000000e+00],
    #             [0.00000000e+00, 0.00000000e+00, 3.669123637039850223e+02]])
    # Q = np.array([[2.33818346e-05, 7.94154146e-05, 1.42501367e-04],
    #         [7.94154146e-05, 2.95220054e-04, 3.61807804e-03],
    #         [1.42501367e-04, 3.61807804e-03, 2.02470010e+00]])
    # Q = np.array([[2.16757262e-04, 0.00000000e+00, 0.00000000e+00],
    #             [0.00000000e+00, 2.66217151e-04, 0.00000000e+00],
    #             [0.00000000e+00, 0.00000000e+00, 2.80553433e+01]])
    # Q = np.array([[3.1176166156721103e-12, 0.00000000e+00, 0.00000000e+00],
    #             [0.00000000e+00, 5.269269269360047e-06, 0.00000000e+00],
    #             [0.00000000e+00, 0.00000000e+00, 5.265261257343797]])
    
    # Q = np.array([[1e-6, 0, 0],
    #               [0, 1e-6, 0],
    #               [0, 0, 1e-6]])
    # Q = np.array([[1e-8, 0, 0],
    #               [0, 1e-8, 0],
    #               [0, 0, 1e-8]])
 
    R = 0.001
    # R = 1
    # R = 1.1966744310659976e-07
    P = np.array([[1e-2, 0, 0],
                  [0, 1e-2, 0],
                  [0, 0, 1e-2]])
    P = np.array([[1e-8, 0, 0],
                    [0, 1e-8, 0],
                    [0, 0, 1e-8]])
    # P = np.array([[1e-4, 0, 0],
    #               [0, 1e-4, 0],
    #               [0, 0, 1e-4]])
    # P = np.array([[1e-12, 0, 0],
    #               [0, 1e-12, 0],
    #               [0, 0, 1e-12]])
    # P = np.array([[1e-4, 1e-4, 1e-4],
    #                 [1e-4, 1e-4, 1e-4],
    #                 [1e-4, 1e-4, 1e-4]])
    # P = np.array([[1e-12, 1e-12, 1e-12],
    #             [1e-12, 1e-12, 1e-12],
    #             [1e-12, 1e-12, 1e-12]])
    # P = np.array([[1e-8, 1e-8, 1e-8],
    #                 [1e-8, 1e-8, 1e-8],
    #                 [1e-8, 1e-8, 1e-8]])
    # P = np.array([[6.30483907e-04, 1.67430840e-02, 2.18054616e-01],
    #             [1.67430840e-02, 6.38148331e+00, 8.53902285e+01],
    #             [2.18054616e-01, 8.53902285e+01, 2.22588502e+03]])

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
    Q_values = []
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
    count = 0
    ek_2_data = []

    #---------------------------EKF---------------------------#
    def f(x, u):
        """非線性狀態轉移模型"""
        # 這裡用的是等加速度模型
        return np.array([x[0] + x[1] * dt + 0.5 * x[2] * dt**2,
                        x[1] + x[2] * dt,
                        x[2]])

    def h(x):
        """非線性觀測模型，這裡假設我們只觀測位置"""
        return np.array([x[0]])

    def F(x, u):
        """狀態轉移模型的雅可比矩陣"""
        return np.array([[1, dt, 0.5 * dt**2],
                         [0, 1, dt],
                         [0, 0, 1]])

    def H(x):
        """觀測模型的雅可比矩陣"""
        return np.array([[1, 0, 0]])
    
    # 選擇Q值更新的策略
    Q_Method = 5

    if Q_Method == 4:
        f = 1
    for i in range(len(Pos)): # m = measurement;p = predict len(pos)
        """加入fading factor :lembda"""
        # fading factor Paper method
        # if Q_Method == 5:
        #     if i == 0:
        #         lembda = 1.06
        #     Pp = lembda * (np.dot(np.dot(A, Pm), A.T) + Q)
        # else:
        #     lembda = 1.06
        #     # lembda = 1.1
        #     # lembda = 2
        #     lembda = 1
        #     Pp = lembda * np.dot(np.dot(A, Pm), A.T) + Q  
        # # Pp = np.dot(np.dot(A, Pm), A.T) + Q
        # xp = np.dot(A, xm) + Wt
        # Km = np.dot(Pp, C.T) / (np.dot(np.dot(C, Pp), C.T) + R)
        # # dk = (Pos[i] - np.dot(C, xp)) # dk = zk - hk*xk
        # y = (Pos[i] - np.dot(C, xp))
        
        # if Q_Method == 4:
        #     xm = xp + f * np.dot(Km, y) # =x_hat
        # else:
        #     xm = xp + np.dot(Km, y) # =x_hat
        # ek = (Pos[i] - np.dot(C, xm)) # ek = zk - hk*xk+1
        # Pm = np.dot((np.eye(3) - np.dot(Km, C)), Pp)

        #---------------------------EKF---------------------------#
        # fading factor Paper method
        if Q_Method == 5:
            if i == 0:
                lembda = 1
            Pp = lembda * (np.dot(np.dot(F(xm, 0), Pm), F(xm, 0).T) + Q)
        else:
            lembda = 1.06
            # lembda = 1.1
            # lembda = 2
            lembda = 1
            Pp = lembda * np.dot(np.dot(F(xm, 0), Pm), F(xm, 0).T) + Q
        # Pp = np.dot(np.dot(F(xm, 0), Pm), F(xm, 0).T) + Q  # 預測協方差
        xp = f(xm, 0)  # 預測狀態
        # Km = np.dot(Pp, H(xm).T) / (np.dot(np.dot(H(xm), Pp), H(xm).T) + R)  # 卡爾曼增益
        Km = np.dot(Pp, H(xm).T) @ np.linalg.inv(np.dot(np.dot(H(xm), Pp), H(xm).T) + R)  # 卡爾曼增益
        y = (Pos[i] - h(xp))  # 創新
        k_y = Km @ y
        xm = xp + np.dot(Km, y)
        # ek = (Pos[i] - np.dot(C, xm)) # ek = zk - hk*xk+1
        ek = (Pos[i] - h(xm)) # ek = zk - hk*xk+1
        Pm = np.dot((np.eye(3) - np.dot(Km, H(xm))), Pp)  # 更新協方差
        KCP = np.dot(np.dot(Km, H(xm)), Pp)

        #--------------------------------------------自適應調整Q值--------------------------------------------#
        
        """方法1""" #同時調整Q值和R值，用Km, y調整Q
        if Q_Method == 1:
            delta = 0.8
            del_Q = (np.dot(Km, y)) @ (np.dot(Km, y).T)
            del_Q_diag = np.diag(del_Q)
            Q_new = delta * Q + (1-delta) * del_Q
            alpha = 1 # 0.8
            R_new = alpha * R + (1 - alpha) * (ek * ek + np.dot(np.dot(C, Pp), C.T))

        """方法2""" #同時調整Q值和R值，用歷史誤差調整Q
        if Q_Method == 2:
            delta = 0.8
            n = i + 1
            N = 10
            y_values.append(y.item())
            y_sqr = [val**2 for val in y_values[:n]]
            # M = sum(y_sqr[:i])/(i+1)
            M = sum(y_sqr[n-N:n])/N
            del_Q = np.dot(Km, Km.T) * M
            del_Q_diag = np.diag(del_Q)
            Q_new = delta * Q + (1-delta) * del_Q_diag
            alpha = 1
            R_new = alpha * R + (1 - alpha) * (ek * ek + np.dot(np.dot(C, Pp), C.T))
        
        """方法3""" #同時調整Q值和R值，用Km, y及Km_adapt, y調整Q
        if Q_Method == 3:
            delta = 0.8
            del_Q = (np.dot(Km, y)) @ (np.dot(Km, y).T)
            del_Q_diag = np.diag(del_Q)
            Km_adapt = np.dot(Pp, C.T) / (np.dot(np.dot(C, Pp), C.T) + np.dot(np.dot(C, Pp), C.T))
            del_Q2 = (np.dot(Km_adapt, y)) @ (np.dot(Km_adapt, y).T)
            del_Q_diag2 = np.diag(del_Q2)
            # 在B值為1時,等價於方法1
            B = 0.9 # 0.7<=B<=1
            # Q_new3 = B * (delta * Q + (1-delta) * del_Q) + (1-B) * del_Q
            Q_new = B * (delta * Q + (1-delta) * del_Q_diag) + (1-B) * del_Q_diag2
            alpha = 0.8
            R_new = alpha * R + (1 - alpha) * (ek * ek + np.dot(np.dot(C, Pp), C.T))
            # R_new = R
        
        """方法4"""
        # 在f設為1時,等價於方法1
        if Q_Method == 4:
            delta = 0.9
            del_Q = (np.dot(Km, y)) @ (np.dot(Km, y).T)
            del_Q_diag = np.diag(del_Q)
            Q_new = f * (delta * Q + (1-delta) * del_Q_diag) + (1 - f) * Q
            alpha = 0.8
            R_new = f * (alpha * R + (1 - alpha) * (ek * ek + np.dot(np.dot(C, Pp), C.T))) + (1 - f) * R
        
        """方法5""" # 最後在論文中用來比較的fading factor方法
        if Q_Method == 5:
            # x_a = 5e-5 # 1e-4
            x_a = 0.611 # 11.3449
            P_n = (np.dot(np.dot(C, Pp), C.T) + R)
            r_k = y @ (1/P_n) @ y
            r_k_bar = y @ (1/(lembda * P_n)) @ y
            if r_k < x_a:
                lembda = 1
            else:
                lembda = lembda + lembda**2 * ((r_k_bar-x_a) / (r_k))
            Q_new = Q
            R_new = R
        
        """方法6""" # 僅調整Q值
        if Q_Method == 6:
            N = 5
            n = i + 1
            del_Q = (np.dot(Km, y)) @ (np.dot(Km, y).T)
            del_Q_diag = np.diag(del_Q)
            Q_values.append(del_Q_diag)
            # Q_sqr = [val**2 for val in Q_values[:n]]
            # M = sum(y_sqr[:i])/(i+1)
            del_Q = sum(Q_values[n-N:n])/N
            del_Q = np.diag(del_Q)
            print("del_Q =", del_Q)
            Q_new = Q + del_Q
            R_new = R
        # #--------------------------------------------自適應調整R值--------------------------------------------#
        # alpha = 0.8
        # R = alpha * R + (1 - alpha) * (ek * ek + np.dot(np.dot(C, Pp), C.T))
        # # # R = alpha * R + (1 - alpha) * (ek * ek + np.dot(np.dot(H(xm), Pp), H(xm).T))
        # # # R = alpha * R + (1 - alpha) * (y * y + np.dot(np.dot(H(xm), Pp), H(xm).T))
        # # # R = (1 - alpha) * R + (alpha) * (ek * ek + np.dot(np.dot(H(xm), Pp), H(xm).T))

        Q = Q_new
        R = R_new
        Q_save.append(Q)
        Q_pos.append(Q[0, 0])
        Q_vel.append(Q[1, 1])
        Q_acc.append(Q[2, 2])
        #--------------------------------------------------#

        pose[i] = xm[0]
        vele[i] = xm[1]
        acce[i] = xm[2]      

    return pose, vele, acce