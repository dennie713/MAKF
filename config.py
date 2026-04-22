from dataclasses import dataclass, field

@dataclass
class Config:
    # 宣告變數名稱與它們的「型別」與「預設值」
    dt: float = 0.001 # 採樣時間
    start_size: int = 0 # 從第一筆開始
    data_size: int = 2000 # 上機用12000;模擬用5000;馬達滑鼠資料不一定1774 //不能小於600
    
    # 估測資料選擇
    data_num: int = 3 # 1:scara; 2:6-axis; 3:other data(sim data); 4:單軸馬達與滑鼠
    # data_num: int = 1
    scara: int = 2 # 1:scara第一軸資料, 2:scara第二軸資料
    # data_num: int = 2
    axis: int = 2 # 1:六軸第2軸資料6axis2, 2:六軸第3軸資料6axis3
    # data_num: int = 3
    # ================= sim data模擬函數參數列表 =================
    sim_func_list: tuple = ( #自行選擇要測試的模擬函數
        'sin2.5_cos2.5',
        'sin_exp_w2_0.1',
        'sin(sin2t)',
    )
    # 選擇要執行的模擬函數 
    type: str = 'sin(sin2t)'
    # data_num: int = 4
    # ================= 單軸馬達與滑鼠 =================
    Motor_or_Mouse: int = 2 # 1:單軸馬達, 2:滑鼠
    Motor_Mouse_Data_list: tuple = ( #自行選擇要測試的規格
        'IPS650_G50', # 1774筆
        'IPS750_G50', # 1656筆
    )
    # 選擇要執行的模擬函數 
    type_Motor_Mouse: str = 'IPS750_G50'

    # 是否使用第二個AKF
    SecondAKF: int = 0  # 1:on, 0:off
    # 1: OLSAKF, 2: GLSAKF, 3: BSplineAKF, 4: GPRAKF
    a: int = 1 # 第一個AKF的回歸方法
    b: int = 1 # 第二個AKF的回歸方法

    # 第一/二個AKF是否啟用斜率判斷機制
    adaptive_switch1: int = 1  # 第一個AKF 1:啟用, 0:不啟用
    adaptive_switch2: int = 0  # 第二個AKF 1:啟用, 0:不啟用
    start_adaptive_switch: int = 100 # 從第幾步開始啟用自適應切換
    num_of_criteria: int = 10 # 計算斜率時使用的資料點數量
    threshold: float = 1e-4 # 判斷收斂的斜率閾值 (負值表示斜率越小越收斂) //馬達與滑鼠1.17

    # 先宣告變數
    n: int = 5 # Q值自適應窗口
    n1: int = 5 # n1的滑動視窗長度
    n2: int = n1 # n2的滑動視窗長度

    # 圖片儲存格式
    save_jpg: int = 1 # 儲存為.jpg
    save_png: int = 0 # 儲存為.png

    #====================== 所有KF初始參數 ======================
    initial_params1: str = "Motor_Mouse_exp" # 所有比較的KF的初始矩陣參數模式(包括AFEKF和StandardKF，以及我的AKF)
    initial_params2: str = "Motor_Mouse_Original" # 第二個KF的初始矩(用自適應取得Q值的KF)
    #====================== AFEKF ======================
    # 3.84 對應 1 個自由度、95% 信心水準的卡方臨界值 (論文建議使用這個值)
    # 6.63 對應 1 個自由度、99% 信心水準的卡方臨界值 (如果想要更嚴格的判斷可以使用這個值)
    chi_alpha: int = 3.84 #0.611

    # 測試迴圈設定
    # 1: OLSAKF, 2: GLSAKF, 3: BSplineAKF, 4: GPRAKF
    # 從(start_method, end_method, 1)開始測試 // 目前註解掉，改成直接指定要測試的AKF方法
    # start_method: int = 1 # 開始方法
    # end_method: int = start_method+1 # 結束方法 
    # n_list: tuple = (3,) # [5, 10, ...]以此類推Q值自適應窗口
    # n1_list: tuple = (3,) # [5, 10, ...]包含n1和n2的滑動視窗長度
    # n2_list = n1_list

    # 3. 宣告 total_time 為正常變數 (使用 field(init=False) 代表它不需要在建立物件時手動輸入)
    total_time: float = field(init=False)

    # 4. 使用函式自動計算
    def __post_init__(self):
        self.total_time = (self.data_size - self.start_size) / 1000.0