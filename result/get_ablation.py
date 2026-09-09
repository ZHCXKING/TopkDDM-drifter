# %%
"""
消融实验：2×2 因子设计，隔离 Top-k DDM 的两个组件（回应审稿人 #1/#2/#3）
  {二进制, rank} × {无 C2ST, C2ST}
  - rank 信号（vs 二进制 hit/miss）：rank 臂 vs 二进制臂（控制 C2ST）
  - C2ST 验证：有 C2ST 臂 vs 无 C2ST 臂（控制信号）

包含两部分，并最终合并为一张「结论表」：
  1) 检测准确率消融（RandomRBF）—— Detection F1 %
  2) 下游推荐质量消融（RecData 合成流）—— HR@10 / NDCG@10 / Refits

用法：NUM_RUNS=5 python result/get_ablation.py   （默认 100 种子；下游消融固定单种子）
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'result'))

import pandas as pd
import warnings

from utils.framework import Framework
from get_table import run_drifter, aggregate_table, NUM_RUNS

warnings.filterwarnings("ignore")

# 2×2：{二进制, rank} × {无 C2ST, C2ST}
ABLATION_DRIFTERS = ['Topk-DDM-binary-noverify', 'Topk-DDM-noverify', 'Topk-DDM-binary', 'Topk-DDM']

# 下游消融配置（可加 'BiVAECF'、'HPF'，但训练更慢）
DOWNSTREAM_MODELS = ['BPR']
DOWNSTREAM_REFIT_TIMES = 10
DOWNSTREAM_SEED = 6

# 开关：只想跑某一项时置 False（下游 BPR 较慢）
RUN_DETECTION = True
RUN_DOWNSTREAM = True


def run_ablation():
    """RandomRBF 检测准确率消融。"""
    k_list = [10]
    noises = [0.05, 0.1]
    widths = [1000, 2000]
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
    combined = run_drifter(ABLATION_DRIFTERS, widths, noises, k_list, control)
    table = aggregate_table(combined, ABLATION_DRIFTERS, NUM_RUNS)
    return combined, table


def run_downstream_ablation(models=DOWNSTREAM_MODELS,
                            refit_times=DOWNSTREAM_REFIT_TIMES,
                            seed=DOWNSTREAM_SEED):
    """下游推荐质量消融（RecData 合成流）。返回汇总表。"""
    control = {
        'path': 'RecData',
        'synth_control': None,
        'RecData_control': None,
        'k': 10,
        'train_size': 1000,
        'vaild_size': 0,
        'test_size': 20000,
        'seed': seed,
        'model': 'MLP',       # 仅占位，start_recdata 内部会用 creat_recmodel 覆盖
        'drifter': 'DDM'}
    control['RecData_control'] = {'n_users': 100, 'n_items': 50, 'n_features': 5}

    rows = []
    for model in models:
        for dr in ABLATION_DRIFTERS:
            control['drifter'] = dr
            work = Framework(**control)
            HR_list, NDCG_list, refits, cpu_elapsed = work.start_recdata(model, refit_times)
            rows.append({
                'Model': model,
                'Detector': dr,
                'HR@10 (final)': round(float(HR_list[-1]), 4),
                'NDCG@10 (final)': round(float(NDCG_list[-1]), 4),
                'Refits': len(refits),
                'CPU(s)': round(cpu_elapsed, 1),
            })
    return pd.DataFrame(rows)


def merge_ablation(table_det, table_down):
    """把检测 F1 与下游 HR/NDCG/Refits 合并成一张结论表。"""
    det = table_det[['Detector', 'Overall F1 %']].rename(
        columns={'Overall F1 %': 'Detection F1 %'})
    down = table_down[['Model', 'Detector', 'HR@10 (final)', 'NDCG@10 (final)', 'Refits']].rename(
        columns={'HR@10 (final)': 'HR@10', 'NDCG@10 (final)': 'NDCG@10'})

    merged = down.merge(det, on='Detector', how='left')
    cols = ['Model', 'Detector', 'Detection F1 %', 'HR@10', 'NDCG@10', 'Refits']
    if merged['Model'].nunique() == 1:      # 单模型时隐藏 Model 列
        cols.remove('Model')
    return merged[cols]


def save_ablation(table_summary, table_det, combined, table_down):
    os.makedirs(os.path.join(ROOT, 'result', 'table'), exist_ok=True)
    out_xlsx = os.path.join(ROOT, 'result', 'table', 'ablation.xlsx')
    try:
        with pd.ExcelWriter(out_xlsx, engine='openpyxl') as writer:
            if table_summary is not None:
                table_summary.to_excel(writer, sheet_name='Summary', index=False)
            if table_det is not None:
                table_det.to_excel(writer, sheet_name='Detection', index=False)
            if table_down is not None:
                table_down.to_excel(writer, sheet_name='Downstream', index=False)
            if combined is not None:
                combined.to_excel(writer, sheet_name='raw', index=True)
        print(f'\n已保存：{out_xlsx}（sheet: Summary / Detection / Downstream / raw）')
    except ImportError:
        out_csv = os.path.join(ROOT, 'result', 'table', 'ablation.csv')
        if table_summary is not None:
            table_summary.to_csv(out_csv, index=False)
        print(f'\nopenpyxl 未安装，已保存 CSV：{out_csv}')


if __name__ == '__main__':
    table_det = None
    combined = None
    table_down = None
    table_summary = None

    if RUN_DETECTION:
        combined, table_det = run_ablation()
        print('\n===== 消融 A：检测准确率 — RandomRBF（width x noise 四配置 macro-average，NUM_RUNS=%d）=====' % NUM_RUNS)
        print(table_det.to_string(index=False))

    if RUN_DOWNSTREAM:
        table_down = run_downstream_ablation()
        print('\n===== 消融 B：下游推荐质量 — RecData（%s，seed=%d，refit_times=%d）====='
              % (','.join(DOWNSTREAM_MODELS), DOWNSTREAM_SEED, DOWNSTREAM_REFIT_TIMES))
        print(table_down.to_string(index=False))

    if table_det is not None and table_down is not None:
        table_summary = merge_ablation(table_det, table_down)
        print('\n2×2 变体说明：')
        print('  Topk-DDM-binary-noverify = 二进制 hit/miss 信号，无 C2ST')
        print('  Topk-DDM-noverify        = rank 信号，无 C2ST')
        print('  Topk-DDM-binary          = 二进制信号 + C2ST')
        print('  Topk-DDM                 = rank 信号 + C2ST（完整方法）')
        print('\n===== ★ 消融结论（一张表）=====')
        print(table_summary.to_string(index=False))

    if RUN_DETECTION or RUN_DOWNSTREAM:
        save_ablation(table_summary, table_det, combined, table_down)
