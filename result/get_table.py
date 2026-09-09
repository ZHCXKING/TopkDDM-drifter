# %%
import os
import sys

# 允许从任意目录运行：把项目根目录加入 sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from utils.framework import Framework
import pandas as pd
import numpy as np
from tqdm import tqdm
import warnings

# 每个配置的随机种子数；快速验证：NUM_RUNS=5 python result/get_table.py
NUM_RUNS = int(os.environ.get('NUM_RUNS', '100'))
# %%
def run_metrics(control):
    drift_position = control['synth_control']['position']
    drift_width = control['synth_control']['width']
    start_point = drift_position - drift_width / 2
    end_point = drift_position + drift_width / 2
    falses = []
    detecteds = []
    misseds = []
    delays = []
    for i in tqdm(range(NUM_RUNS), desc="运行种子"):
        control['seed'] = i
        work = Framework(**control)
        detections = work.start_synth()
        false = 0
        detected = 0
        missed = 0
        delay = np.nan
        if not detections:
            missed = 1
        else:
            first_detection = detections[0]
            if first_detection < start_point:
                false = 1
            elif start_point <= first_detection <= end_point:
                detected = 1
                delay = first_detection - start_point 
            else:
                missed = 1
        falses.append(false)
        detecteds.append(detected)
        misseds.append(missed)
        delays.append(delay)
    total_falses = np.sum(falses)
    total_detecteds = np.sum(detecteds)
    total_misseds = np.sum(misseds)
    denom_p = total_detecteds + total_falses
    denom_r = total_detecteds + total_misseds
    Precision = total_detecteds / denom_p if denom_p > 0 else 0.0
    Recall = total_detecteds / denom_r if denom_r > 0 else 0.0
    F1_Score = 2 * (Precision * Recall) / (Precision + Recall) if (Precision + Recall) > 0 else 0.0
    mean_delay = np.nanmean(delays)
    return total_falses, total_detecteds, total_misseds, mean_delay, Precision, Recall, F1_Score
# %%
def run_k(k_list, control):
    results = []
    k_name = []
    for k in tqdm(k_list, desc='运行k数'):
        control['k'] = k
        false, detected, missed, delay, precision, recall, f1 = run_metrics(control)
        results.append([false, detected, missed, delay, precision, recall, f1])
        k_name.append('k=' + str(k))
    df = pd.DataFrame(results, columns=['false', 'detected', 'missed', 'delay', 'precision', 'recall', 'f1'], index=k_name)
    return df
# %%
def run_noise(noises, k_list, control):
    results = []
    noise_name = []
    for noise in tqdm(noises, desc='运行噪声'):
        control['synth_control']['noise_percentage'] = noise
        df = run_k(k_list, control)
        results.append(df)
        noise_name.append('noise=' + str(noise))
    combined_df = pd.concat(results, axis=0, keys=noise_name)
    return combined_df
# %%
def run_width(widths, noises, k_list, control):
    results = []
    width_name = []
    for width in tqdm(widths, desc='运行宽度'):
        control['synth_control']['width'] = width
        df = run_noise(noises, k_list, control)
        results.append(df)
        width_name.append('width=' + str(width))
    combined_df = pd.concat(results, axis=0, keys=width_name)
    return combined_df
# %%
def run_drifter(drifters, widths, noises, k_list, control):
    results = []
    for drifter in tqdm(drifters, desc='运行检测器'):
        control['drifter'] = drifter
        df = run_width(widths, noises, k_list, control)
        results.append(df)
    combined_df = pd.concat(results, axis=1, keys=drifters)
    return combined_df
# %%
def aggregate_table(combined_df, drifters, num_runs):
    """把各 (width, noise) 配置的结果 macro-average 成论文 Table 1。"""
    rows = []
    for dr in drifters:
        sub = combined_df[dr]
        rows.append({
            'Detector': dr,
            'False Alarm %': round(sub['false'].mean() / num_runs * 100, 2),
            'Detected %': round(sub['detected'].mean() / num_runs * 100, 2),
            'Missed %': round(sub['missed'].mean() / num_runs * 100, 2),
            'Overall F1 %': round(sub['f1'].mean() * 100, 2),
        })
    return pd.DataFrame(rows)


def save_results(table, combined_df):
    os.makedirs(os.path.join(ROOT, 'result', 'table'), exist_ok=True)
    out_xlsx = os.path.join(ROOT, 'result', 'table', 'results.xlsx')
    try:
        with pd.ExcelWriter(out_xlsx, engine='openpyxl') as writer:
            table.to_excel(writer, sheet_name='Table1', index=False)
            combined_df.to_excel(writer, sheet_name='raw', index=True)
        print(f'\n已保存：{out_xlsx}（sheet: Table1 / raw）')
    except ImportError:
        out_csv = os.path.join(ROOT, 'result', 'table', 'results_Table1.csv')
        table.to_csv(out_csv, index=False)
        print(f'\nopenpyxl 未安装，Table1 已保存为 CSV：{out_csv}')
# %%
warnings.filterwarnings("ignore")
if __name__ == '__main__':
    k_list = [10]
    noises = [0.05, 0.1]
    widths = [1000, 2000]
    drifters = ['Topk-DDM', 'DDM', 'MWDDM-H', 'MWDDM-M', 'VFDDM-H', 'VFDDM-M', 'VFDDM-K', 'EDDM']

    control = {
        'path': 'RBF',
        'synth_control': None,
        'RecData_control': None,
        'k': 10,
        'train_size': 500,
        'test_size': 5000,
        'seed': 42,
        'model': 'MLP',
        'drifter': 'DDM'}
    control['synth_control'] = {
        'noise_percentage': 0,
        'position': 2500,
        'width': 500}

    combined = run_drifter(drifters, widths, noises, k_list, control)
    table = aggregate_table(combined, drifters, NUM_RUNS)

    print('\n===== Table 1 — RandomRBF（width x noise 四配置 macro-average，NUM_RUNS=%d）=====' % NUM_RUNS)
    print(table.to_string(index=False))
    save_results(table, combined)