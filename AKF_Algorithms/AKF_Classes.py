# --- akf_algorithms/AKF_Registry.py ---
# 1. 從各自的獨立檔案中，把 Class import 進來
# 語法：from 檔案名稱 import 類別名稱
from .OLSAKF import OLSAKF
from .GLSAKF import GLSAKF
from .GPRAKF import GPRAKF
from .BSplineAKF import BSplineAKF
# 如果有其他的，繼續加在這裡...

# 2. 建立並匯出字典
AKF_METHOD_DICT = { 
    1: OLSAKF,
    2: GLSAKF,
    3: BSplineAKF,
    4: GPRAKF,
    # 5: OLSModifiedAKF
}