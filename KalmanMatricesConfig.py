import numpy as np

class KalmanMatrices:
    def __init__(self, mode):
        """
        統一管理卡爾曼濾波器的 P, Q, R 初始矩陣。
        可透過 mode 參數切換不同的參數組合。
        """
        if mode == "default":
            # 這是你 BaseAKF 和 AFEKF 原本預設的參數
            # self.Pm = np.array([[1e-6, 0, 0], 
            #                     [0, 1e-6, 0], 
            #                     [0, 0, 1e-6]])
            self.Pm = np.array([[1e-4, 0, 0], 
                                [0, 1e-4, 0], 
                                [0, 0, 1e-4]])
            # self.Q = np.array([[1e-12, 0, 0], 
            #                    [0, 1e-7, 0],
            #                    [0, 0, 1e-6]])
            self.Q = np.array([[1e-1, 0, 0],
                               [0, 1e-1, 0],
                               [0, 0, 1e-1]]) 
            self.R = 1e-4
        elif mode == "high_tolerance":
            self.Pm = np.array([[1e-0, 0, 0], 
                                [0, 1e-0, 0], 
                                [0, 0, 1e-0]])
            self.Q = np.array([[1e-1, 0, 0], 
                               [0, 1e-1, 0],
                               [0, 0, 1e-1]])
            self.R = 1e-4

        elif mode == "low_tolerance":
            self.Pm = np.array([[1e-6, 0, 0], 
                                [0, 1e-6, 0], 
                                [0, 0, 1e-6]])
            self.Q = np.array([[1e-12, 0, 0], 
                               [0, 1e-7, 0],
                               [0, 0, 1e-6]])
            self.R = 1e-4

        elif mode == "Motor_Mouse_Original": # 以前測滑鼠用的參數，現在改成給 StandardKF 當對照組
            self.Pm = np.array([[1e-4, 0, 0],
                                [0, 1e-4, 0],
                                [0, 0, 1e-4]])
            # self.Pm = np.array([[1e-6, 0, 0], 
            #                     [0, 1e-6, 0], 
            #                     [0, 0, 1e-6]])
            self.Q = np.array([[1e-6, 0, 0],
                               [0, 0.05501, 0],
                               [0, 0, 5501*289*10**-3]]) 
            # self.Q = np.array([[1e-6, 0, 0],
            #                    [0, 1e-2, 0],
            #                    [0, 0, 1e3]]) 
            self.R = 0.00126*2

        elif mode == "Motor_Mouse_exp":
            self.Pm = np.array([[1e-4, 0, 0], 
                                [0, 1e-4, 0], 
                                [0, 0, 1e-4]])
            self.Q = np.array([[1e-6, 0, 0],
                               [0, 1e-2, 0],
                               [0, 0, 1e3]]) 
            self.Q = np.array([[4.16684149e-06, 0.00000000e+00, 0.00000000e+00],
                                [0.00000000e+00, 2.97172607e-02, 0.00000000e+00],
                                [0.00000000e+00, 0.00000000e+00, 2.04695467e+03]])
            self.R = 1e-4

        elif mode == "scara_exp":
            # 由自適應後取得
            self.Pm = np.array([[1e-4, 0, 0], 
                                [0, 1e-4, 0], 
                                [0, 0, 1e-4]])
            self.Q = np.array([[1.59702337e-10, 0.00000000e+00, 0.00000000e+00],
                                [0.00000000e+00, 7.81045614e-04, 0.00000000e+00],
                                [0.00000000e+00, 0.00000000e+00, 7.16216664e+03]])
            self.R = 1e-4 

        elif mode == "aggressive":
            # 追蹤力極強的參數
            self.Pm = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            self.Q = np.array([[1e-4, 0, 0], [0, 1e-2, 0], [0, 0, 1e2]])
            self.R = 1e-4
        else:
            raise ValueError(f"未知的矩陣模式：{mode}")

    def get_matrices(self):
        """回傳矩陣 (使用 .copy() 避免記憶體連動覆蓋)"""
        # 注意：如果 R 是純量(float)，就不需要 .copy()
        R_out = self.R.copy() if isinstance(self.R, np.ndarray) else self.R
        return self.Pm.copy(), self.Q.copy(), R_out