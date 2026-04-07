# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
import matplotlib
from src.Topk_DDM import Topk_DDM
from experiment.experiment_synthetic import Generate_Drift_Data
from experiment.experiment_realdata import load_dataset, load_best_params, run_drift_experiment
# %%
warnings.filterwarnings("ignore")
matplotlib.rcParams['font.family'] = 'Times New Roman'
# %%
class Ablation_Topk_DDM(Topk_DDM):
    def __init__(self, k: int, soft_label: bool = True, verification_test: str = 'Classifier', **kwargs):
        super().__init__(k=k, verification_test=verification_test, **kwargs)
        self.soft_label = soft_label
    def update_monitor(self, rank: int | None = None):
        if rank is None:
            error = 1
            self.DDM.update(error)
        else:
            if self.soft_label:
                center = self.k / 2.0
                error_prob = 1.0 / (1.0 + np.exp(-(rank - center)))
                error = 1 if self.rng.random() < error_prob else 0
            else:
                error = 1 if rank > self.k else 0
            self.DDM.update(error)
# %%
def run_ablation_experiment(n_runs=100, K=20, tolerance=1000):
    # 根据描述更新变体名称，确保与论文文本一致
    variants = {
        "V1: Full": {"soft_label": True, "verification_test": 'Classifier'},
        "V2: Soft-Only": {"soft_label": True, "verification_test": 'None'},
        "V3: Verif-Only": {"soft_label": False, "verification_test": 'Classifier'},
        "V4: Base": {"soft_label": False, "verification_test": 'None'}
    }
    stats = {name: {'TP': 0, 'FA': 0, 'MD': 0, 'delays': []} for name in variants}
    train_size, valid_size, test_size = 200, 200, 5000

    for run in tqdm(range(n_runs), desc="Ablation Runs"):
        df, true_drift = Generate_Drift_Data(
            seed=run, drift_type='gradual',
            train_size=train_size, valid_size=valid_size, test_size=test_size,
            gradual_window=800, n_users=10, n_items=25, temperature=0.1
        )
        detectors = {}
        for name, config in variants.items():
            detector = Ablation_Topk_DDM(k=K, **config)
            ref_df = df[df['timestep'] < train_size]
            ref_x = np.stack(ref_df['user_emb'].values)
            ref_y = np.stack(ref_df['item_emb'].values)
            ref_rank = ref_df['rank'].values
            detector.set_reference(ref_x, ref_y, ref_rank)
            detectors[name] = detector

        test_df = df[df['timestep'] >= (train_size + valid_size)]
        first_alarms = {name: None for name in variants}
        active_models = set(variants.keys())
        for _, row in test_df.iterrows():
            if not active_models: break
            t = row['timestep']
            for name in list(active_models):
                detectors[name].update(row['user_emb'], row['item_emb'], row['rank'])
                if detectors[name].drift_detected:
                    first_alarms[name] = t
                    active_models.remove(name)

        for name in variants.keys():
            alarm_t = first_alarms[name]
            if alarm_t is None:
                stats[name]['MD'] += 1
            elif alarm_t < true_drift:
                stats[name]['FA'] += 1
            elif true_drift <= alarm_t <= true_drift + tolerance:
                stats[name]['TP'] += 1
                stats[name]['delays'].append(alarm_t - true_drift)
            else:
                stats[name]['MD'] += 1

    results = []
    for name in variants.keys():
        tp, fa, md = stats[name]['TP'], stats[name]['FA'], stats[name]['MD']
        delays = stats[name]['delays']
        precision = tp / (tp + fa) if (tp + fa) > 0 else 0.0
        recall = tp / n_runs
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        results.append({
            "Variant": name, "TP": tp, "FA": fa, "MD": md,
            "F1 Score": f1,
            "Avg Delay": np.mean(delays) if delays else 0,
            "Std Delay": np.std(delays) if delays else 0,
            "FA Rate": fa / n_runs,
            "Delays_List": delays
        })
    res_df = pd.DataFrame(results)
    plot_ablation_results(res_df)
    return res_df
# %%
def plot_ablation_results(res_df, save_path="ablation_synthetic_results.pdf"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = sns.color_palette("Set2", len(res_df))

    TITLE_SIZE = 16
    LABEL_SIZE = 14
    TICK_SIZE = 12

    # 1. 绘制 F1 Score 子图
    sns.barplot(x="Variant", y="F1 Score", data=res_df, ax=axes[0], palette=colors, edgecolor='black')
    axes[0].set_title("Detection F1 Score", fontsize=TITLE_SIZE, fontweight='bold', pad=15)
    axes[0].set_ylim(0, 1.1)
    # 修改纵坐标标签以符合描述
    axes[0].set_ylabel("Detection F1 Score", fontsize=LABEL_SIZE)

    # 2. 绘制 FA Rate 子图
    sns.barplot(x="Variant", y="FA Rate", data=res_df, ax=axes[1], palette=colors, edgecolor='black')
    axes[1].set_title("False Alarm (FA) Rate", fontsize=TITLE_SIZE, fontweight='bold', pad=15)
    axes[1].set_ylim(0, 1.1)
    # 修改纵坐标标签以符合描述
    axes[1].set_ylabel("False Alarm (FA) Rate", fontsize=LABEL_SIZE)

    for ax in axes:
        ax.set_xlabel("")
        # 自动处理换行，保持横坐标整洁
        labels = [v.split('(')[0].strip() + f"\n({v.split('(')[1]}" if '(' in v else v
                  for v in res_df["Variant"]]
        ax.set_xticklabels(labels, rotation=0, ha='center', fontsize=TICK_SIZE)
        ax.tick_params(axis='y', labelsize=TICK_SIZE)

    plt.tight_layout(pad=3.0)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
# %%
def run_realdata_ablation(
    dataset_name: str,
    rec_model_name: str,
    k_list: list,
    seeds: list,
    train_size: int = 20000,
    val_size: int = 200,
    dim: int = 10,
    epochs: int = 10,
    max_retrains: int = 1
):
    train_df, val_df, test_df = load_dataset(dataset_name, train_size, val_size)
    best_params_dict = load_best_params()
    VARIANTS = {
        "V0: No Retrain": None,  # 不使用探测器
        "V1: Ours (Soft+Verif)": {"soft_label": True, "verification_test": 'Classifier'},
        "V2: w/o Verif (Soft only)": {"soft_label": True, "verification_test": 'None'},
        "V3: Hard Label (Verif only)": {"soft_label": False, "verification_test": 'Classifier'},
        "V4: Base DDM (Hard+None)": {"soft_label": False, "verification_test": 'None'}
    }
    all_results = []
    for k in k_list:
        param_key = f"{dataset_name}|{rec_model_name}|Topk-DDM|K={k}"
        base_params = best_params_dict.get(param_key, {'warning_threshold': 2.0, 'drift_threshold': 3.0})
        for variant_name, config in VARIANTS.items():
            for seed in seeds:
                if config is None:
                    detector = None
                else:
                    detector_params = {**base_params, **config}
                    detector = Ablation_Topk_DDM(k=k, seed=seed, **detector_params)
                res = run_drift_experiment(
                    model_type=rec_model_name,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    drifter=detector,
                    k=k,
                    dim=dim,
                    epochs=epochs,
                    max_retrains=max_retrains,
                    seed=seed
                )
                all_results.append({
                    "Dataset": dataset_name,
                    "K": k,
                    "Variant": variant_name,
                    "Seed": seed,
                    "HR": res["hr"],
                    "NDCG": res["ndcg"],
                    "Retrain Count": res["drift_count"] if detector is not None else 0
                })
                print(f"K={k} | {variant_name} | Seed={seed} | HR={res['hr']:.4f} | Retrains={res['drift_count'] if detector is not None else 0}")
    df_results = pd.DataFrame(all_results)
    with pd.ExcelWriter('results.xlsx', engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        df_results.to_excel(writer, index=False, sheet_name='ablation_results')
    return df_results
# %%
if __name__ == "__main__":
    run_ablation_experiment(n_runs=100, K=20, tolerance=1000)
    # CONFIG = {
    #     "dataset_name": "Twitch",
    #     "rec_model_name": "BPR",
    #     "k_list": [50],
    #     "seeds": [13, 72, 92, 97, 99],
    #     "train_size": 20000,
    #     "val_size": 200,
    #     "dim": 10,
    #     "epochs": 10,
    #     "max_retrains": 5
    # }
    # run_realdata_ablation(**CONFIG)