from DataProcessor import DataProcessor
from ResultPlotter import ResultPlotter
from calculateError import ErrorCalculator
from config import Config
from AKF_Algorithms.AKF_Classes import AKF_METHOD_DICT
from plotPTraceNorm import PMatrixPlotter
from JudgmentCriteria import ConvergenceAnalyzer
import itertools
import dataclasses  

if __name__ == "__main__":

    cfg = Config()
    # --- 2. 主迴圈執行區 ---
    # for a in range(cfg.start_method, cfg.end_method, 1):
    print("\n=========================================================")
    print("====================== Running AKF ======================")
    AKFClass = AKF_METHOD_DICT.get(cfg.a)
    # 2. 利用 __name__ 屬性把 Class 的名稱轉成字串 
    AKF_method_name = AKFClass.__name__ if AKFClass else "Unknown Method"
    # 抓取第二個 AKF 的名字 (如果有開啟的話)
    if cfg.SecondAKF == 1:
        AKFClass2 = AKF_METHOD_DICT.get(cfg.b)
        AKF_method_name2 = AKFClass2.__name__ if AKFClass2 else "Unknown Method"
        status1 = "開啟" if cfg.adaptive_switch1 == 1 else "關閉"
        status2 = "開啟" if cfg.adaptive_switch2 == 1 else "關閉"
        print(f"目前對比方法: [{AKF_method_name}-{status1}切換機制] vs [{AKF_method_name2}-{status2}切換機制]")
    else:
        status1 = "開啟" if cfg.adaptive_switch1 == 1 else "關閉"
        print(f"目前AKF方法: [{AKF_method_name}-{status1}切換機制]")

    # for n, n1, n2 in itertools.product(cfg.n_list, cfg.n1_list, cfg.n2_list):
    print(f'估測參數: N = {cfg.n}, N1 = {cfg.n1}, N2 = {cfg.n2}')
    
    # cfg.n = n
    # cfg.n1 = n1
    # cfg.n2 = n2
    
    # 將 dataclass 物件轉換成 DataProcessor 認識的 dictionary 格式
    current_params_dict = dataclasses.asdict(cfg)
    
    # 初始化資料處理器 (傳入字典)
    processor = DataProcessor(current_params_dict)
    
    # 執行所有運算，並取得結果字典
    results_dict = processor.process_all()
    
    # 取得更新過後的參數 (例如資料夾路徑)
    updated_params = processor.params
    
    # --- 3. 誤差計算區 (Error Calculation) ---
    print("\n=================== Calculating Error ===================")
    error_calc = ErrorCalculator(
        folder_path=updated_params['folder_path3'], 
        save_jpg=updated_params['save_jpg'], 
        save_png=updated_params['save_png']
    )
    
    # 計算整體誤差
    error_calc.evaluate_all(
        results_dict['filtered_CFD_vele'], results_dict['filtered_CFD_acce'], 
        results_dict['vele'], results_dict['acce'], 
        results_dict['LSF_vele'], results_dict['LAE_acce'], 
        results_dict['CFD_ma_vele'], results_dict['CFD_ma_acce'], 
        results_dict['LSF28_vele'], results_dict['LSF28_acce'], 
        results_dict['BDE3_vele'], results_dict['TSE3_vele'], results_dict['TSE2_vele'], 
        results_dict['KF_vele'], results_dict['KF_acce'], 
        results_dict['AKF_Paper_vele'], results_dict['AKF_Paper_acce']
    )
    
    # 計算穩定後誤差
    error_calc.evaluate_stable(
        results_dict['filtered_CFD_vele'], results_dict['filtered_CFD_acce'], 
        results_dict['vele'], results_dict['acce'], 
        results_dict['LSF_vele'], results_dict['LAE_acce'], 
        results_dict['CFD_ma_vele'], results_dict['CFD_ma_acce'], 
        results_dict['LSF28_vele'], results_dict['LSF28_acce'], 
        results_dict['BDE3_vele'], results_dict['TSE3_vele'], results_dict['TSE2_vele'], 
        results_dict['KF_vele'], results_dict['KF_acce'], 
        results_dict['AKF_Paper_vele'], results_dict['AKF_Paper_acce'],
        stable_start_idx=600
    )

    # --- 4. 繪圖區 ---
    print("\n====================== Plotting... ======================")
    plotter = ResultPlotter(results_dict, updated_params)
    
    plotter.plot_regression_result()
    plotter.plot_akf_comparison(stable_idx=200)
    plotter.plot_akf_tracking(stable_idx=200)
    plotter.plot_kf_comparison(stable_idx=200)
    plotter.plot_q_p_updates(start_idx=0)
    plotter.plot_criteria()
    # plotter.plot_akf_rts()
    # plotter.plot_q_update()

    # 畫出 P 矩陣斜率收斂圖
    print("\n==================== Plotting Slope =====================")
    slope_plotter = ConvergenceAnalyzer(
                    N=updated_params['num_of_criteria'],
                    threshold=updated_params['threshold'],
                    folder_path=updated_params['folder_path1'],
                    save_jpg=updated_params['save_jpg'],
                    save_png=updated_params['save_png']
                )
    # 直接把 P_list 丟給它畫
    slope_plotter.plot(results_dict['P_list'])

    # 劃出整體
    print("\n================ Plotting P Norm & Trace ================")
    # 1. 實例化繪圖器 (傳入路徑和圖片格式)
    p_plotter = PMatrixPlotter(
        folder_path=updated_params['folder_path1'], 
        save_jpg=updated_params['save_jpg'], 
        save_png=updated_params['save_png']
    )

    # 2. 呼叫畫圖功能 (只需傳入資料，以及選擇性傳入 start_idx)
    p_plotter.plot_norm_trace(
        P_k_update_data=results_dict['P_list'], 
        start_idx=0  # 想要跳過前面不穩定的幾筆，可以直接改這裡，例如 start_idx=200
    )
    
    # 畫出 NIS 圖
    print("\n==================== Plotting NIS =======================")
    if 'nis_analyzer' in results_dict:
        nis_tool = results_dict['nis_analyzer']
        nis_tool.folder_path = updated_params['folder_path1'] # 指定存檔路徑
        nis_tool.save_jpg = updated_params['save_jpg']
        nis_tool.plot_nis(method_name=AKF_method_name)

    # 顯示這一次迴圈的所有圖片
    plotter.show_all()
    print("\n========================= End ===========================")
    if cfg.SecondAKF == 1:
        print(f"完成估測: [{AKF_method_name}-{status1}切換機制] vs [{AKF_method_name2}-{status2}切換機制]")
    else:
        print(f"完成估測: [{AKF_method_name}-{status1}切換機制]")
    print(f'估測參數: N = {cfg.n}, N1 = {cfg.n1}, N2 = {cfg.n2}')
    print("=========================================================")