# %%
import pandas as pd
import numpy as np
import optuna
from tqdm import tqdm
from river.drift.binary import DDM, EDDM, HDDM_A, HDDM_W, FHDDM
from src.Topk_DDM import Topk_DDM
from src.other_drifter import BDDM, MWDDM, VFDDM
import matplotlib.pyplot as plt
import matplotlib
import warnings
# %%
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
matplotlib.rcParams['font.family'] = 'Times New Roman'
# %%
def Generate_Drift_Data(
    train_size: int = 200,
    valid_size: int = 1000,
    test_size: int = 4000,
    seed: int = 42,
    n_users: int = 100,
    n_items: int = 300,
    n_features: int = 5,
    temperature: float = 0.15,
    drift_type: str = 'gradual',
    gradual_window: int = 500
):
    total_timesteps = train_size + valid_size + test_size
    rng = np.random.default_rng(seed)
    item_embs = rng.uniform(0.0, 0.2, size=(n_items, n_features))
    item_focus = np.arange(n_items) % n_features
    item_embs[np.arange(n_items), item_focus] = rng.uniform(0.7, 0.9, size=n_items)
    base_user_embs = rng.uniform(0.0, 0.2, size=(n_users, n_features))
    old_embs = base_user_embs.copy()
    old_embs[:, 0] = rng.uniform(0.6, 0.8, size=n_users)
    new_embs = base_user_embs.copy()
    new_embs[:, 0] = rng.uniform(0.3, 0.5, size=n_users)
    new_embs[:, 1] = rng.uniform(0.5, 0.7, size=n_users)
    true_user_embs = old_embs.copy()
    legacy_model_user_embs = old_embs.copy()
    drift_start = train_size + valid_size + (test_size // 2)
    drift_end = drift_start + gradual_window if drift_type == 'gradual' else drift_start
    data = []
    for t in range(total_timesteps):
        if drift_type == 'abrupt':
            if t == drift_start:
                true_user_embs = new_embs.copy()
        elif drift_type == 'gradual':
            if drift_start <= t <= drift_end:
                alpha = (t - drift_start) / gradual_window
                true_user_embs = (1 - alpha) * old_embs + alpha * new_embs
            elif t > drift_end:
                true_user_embs = new_embs.copy()
        u_id = rng.choice(n_users)
        true_u_emb = true_user_embs[u_id]
        true_scores = np.dot(item_embs, true_u_emb)
        probs = np.exp((true_scores - np.max(true_scores)) / temperature)
        probs /= np.sum(probs)
        i_id = rng.choice(n_items, p=probs)
        model_u_emb = legacy_model_user_embs[u_id]
        model_scores = np.dot(item_embs, model_u_emb)
        ranked_items = np.argsort(-model_scores)
        rank = int(np.where(ranked_items == i_id)[0][0]) + 1
        data.append({
            'timestep': t,
            'user_emb': model_u_emb,
            'item_emb': item_embs[i_id],
            'rank': rank
        })
    df = pd.DataFrame(data)
    return df, drift_start
# %%
def get_default_params(model_name: str) -> dict:
    default_params = {
        "Topk-DDM": {'warning_threshold': 2.0, 'drift_threshold': 3.0},
        "BDDM": {'window_size': 200, 'delta': 0.25},
        "MWDDM-H": {'short_window_size': 200, 'long_window_size': 500, 'delta': 0.01, 'mode': 'H'},
        "MWDDM-M": {'short_window_size': 200, 'long_window_size': 500, 'delta': 0.01, 'mode': 'M'},
        "VFDDM-H": {'window_size': 200, 'delta': 10e-7, 'test_type': 'H'},
        "VFDDM-M": {'window_size': 200, 'delta': 10e-7, 'test_type': 'M'},
        "VFDDM-K": {'window_size': 200, 'delta': 10e-7, 'test_type': 'K'},
        "DDM": {'warning_threshold': 2.0, 'drift_threshold': 3.0},
        "EDDM": {'alpha': 0.95, 'beta': 0.9},
        "HDDM-A": {'warning_confidence': 0.005, 'drift_confidence': 0.001,},
        "HDDM-W": {'warning_confidence': 0.005, 'drift_confidence': 0.001,},
        "FHDDM": {'sliding_window_size': 100, 'confidence_level': 0.000001,'short_window_size': None}
    }
    return default_params.get(model_name, {})
# %%
def get_all_default_params(model_names: list) -> dict:
    return {name: get_default_params(name) for name in model_names}
# %%
def create_detector(model_name: str, params: dict, K: int):
    if model_name == "Topk-DDM":
        return Topk_DDM(k=K, **params)
    elif model_name == "BDDM":
        return BDDM(**params)
    elif model_name in ["MWDDM-H", "MWDDM-M"]:
        return MWDDM(**params)
    elif model_name in ["VFDDM-H", "VFDDM-M", "VFDDM-K"]:
        return VFDDM(**params)
    elif model_name == "DDM":
        return DDM(**params)
    elif model_name == "EDDM":
        return EDDM(**params)
    elif model_name == "HDDM-A":
        return HDDM_A(**params)
    elif model_name == "HDDM-W":
        return HDDM_W(**params)
    elif model_name == "FHDDM":  # 新增 FHDDM 实例化
        return FHDDM(**params)
    else:
        raise ValueError(f"Unknown model: {model_name}")
# %%
def get_other_models() -> list:
    return [
        "BDDM",
        "MWDDM-H", "MWDDM-M",
        "VFDDM-H", "VFDDM-M", "VFDDM-K"
    ]
# %%
def get_river_models() -> list:
    return ["DDM", "EDDM", "HDDM-A", "HDDM-W", "FHDDM"]
# %%
def tune_hyperparameters(
    model_names: list,
    drift_type: str,
    train_size: int,
    valid_size: int,
    test_size: int,
    gradual_window: int,
    K: int,
    tolerance: int,
    n_users: int,
    n_items: int,
    n_features: int,
    temperature: float,
    n_trials: int = 50,
    n_val_runs: int = 10
) -> dict:
    best_params = {}
    other_models = get_other_models()
    river_models = get_river_models()
    for model_name in model_names:
        def objective(trial):
            if model_name == "Topk-DDM":
                params = {
                    'warning_threshold': trial.suggest_categorical('warning_threshold', [2.0]),
                    'drift_threshold': trial.suggest_categorical('drift_threshold', [3.0]),
                }
            elif model_name == "BDDM":
                params = {
                    'window_size': trial.suggest_categorical('window_size', [100, 200, 300]),
                    'delta': trial.suggest_categorical('delta', [0.01, 0.05, 0.1, 0.2, 0.25]),
                }
            elif model_name == "MWDDM-H":
                params = {
                    'short_window_size': trial.suggest_categorical('short_window_size', [100, 200, 300]),
                    'long_window_size': trial.suggest_categorical('long_window_size', [400, 500, 600]),
                    'delta': trial.suggest_categorical('delta', [0.001, 0.01, 0.1, 0.25]),
                    'mode': 'H'
                }
            elif model_name == "MWDDM-M":
                params = {
                    'short_window_size': trial.suggest_categorical('short_window_size', [100, 200, 300]),
                    'long_window_size': trial.suggest_categorical('long_window_size', [400, 500, 600]),
                    'delta': trial.suggest_categorical('delta', [0.001, 0.01, 0.1, 0.25]),
                    'mode': 'M'
                }
            elif model_name == "VFDDM-H":
                params = {
                    'window_size': trial.suggest_categorical('window_size', [100, 200, 300]),
                    'delta': trial.suggest_categorical('delta', [1e-9, 1e-8, 1e-7, 1e-6]),
                    'test_type': 'H'
                }
            elif model_name == "VFDDM-M":
                params = {
                    'window_size': trial.suggest_categorical('window_size', [100, 200, 300]),
                    'delta': trial.suggest_categorical('delta', [1e-9, 1e-8, 1e-7, 1e-6]),
                    'test_type': 'M'
                }
            elif model_name == "VFDDM-K":
                params = {
                    'window_size': trial.suggest_categorical('window_size', [100, 200, 300]),
                    'delta': trial.suggest_categorical('delta', [1e-9, 1e-8, 1e-7, 1e-6]),
                    'test_type': 'K'
                }
            elif model_name == "DDM":
                params = {
                    'warning_threshold': trial.suggest_categorical('warning_threshold', [1.5, 2.0, 2.5]),
                    'drift_threshold': trial.suggest_categorical('drift_threshold', [2.5, 3.0, 3.5]),
                }
            elif model_name == "EDDM":
                params = {
                    'alpha': trial.suggest_categorical('alpha', [0.9, 0.95, 0.99]),
                    'beta': trial.suggest_categorical('beta', [0.8, 0.85, 0.89]),
                }
            elif model_name == "HDDM-A":
                params = {
                    'warning_confidence': trial.suggest_categorical('warning_confidence', [0.0025, 0.005, 0.01]),
                    'drift_confidence': trial.suggest_categorical('drift_confidence', [0.0005, 0.001, 0.0025]),
                }
            elif model_name == "HDDM-W":
                params = {
                    'warning_confidence': trial.suggest_categorical('warning_confidence', [0.0025, 0.005, 0.01]),
                    'drift_confidence': trial.suggest_categorical('drift_confidence', [0.0005, 0.001, 0.0025]),
                }
            elif model_name == "FHDDM":  # 新增 FHDDM 超参数调优空间
                params = {
                    'sliding_window_size': trial.suggest_categorical('sliding_window_size', [50, 100, 200, 300]),
                    'confidence_level': trial.suggest_categorical('confidence_level', [1e-3, 1e-4, 1e-5, 1e-6]),
                    'short_window_size': trial.suggest_categorical('short_window_size', [None, 20, 50])
                }
            else:
                return 0.0
            tp, fa, md = 0, 0, 0
            delays = []
            for run in range(n_val_runs):
                df, true_drift = Generate_Drift_Data(
                    seed=1000 + run,
                    drift_type=drift_type,
                    train_size=train_size,
                    valid_size=valid_size,
                    test_size=test_size,
                    gradual_window=gradual_window,
                    n_users=n_users,
                    n_items=n_items,
                    n_features=n_features,
                    temperature=temperature
                )
                detector = create_detector(model_name, params, K)
                if model_name == "Topk-DDM":
                    ref_df = df[df['timestep'] < train_size]
                    ref_x = np.stack(ref_df['user_emb'].values)
                    ref_y = np.stack(ref_df['item_emb'].values)
                    ref_rank = ref_df['rank'].values
                    detector.set_reference(ref_x, ref_y, ref_rank)
                monitor_start = train_size + valid_size
                test_df = df[df['timestep'] >= monitor_start]
                alarm_t = None
                for _, row in test_df.iterrows():
                    rank = row['rank']
                    binary_error = 1 if rank > K else 0
                    if model_name == "Topk-DDM":
                        detector.update(row['user_emb'], row['item_emb'], rank)
                        is_drift = detector.drift_detected
                    elif model_name in other_models:
                        is_drift = detector.update(binary_error)
                    elif model_name in river_models:
                        detector.update(binary_error)
                        is_drift = detector.drift_detected
                    else:
                        is_drift = False
                    if is_drift:
                        alarm_t = row['timestep']
                        break
                if alarm_t is None:
                    md += 1
                elif alarm_t < true_drift:
                    fa += 1
                elif true_drift <= alarm_t <= true_drift + tolerance:
                    tp += 1
                    delays.append(alarm_t - true_drift)
                else:
                    md += 1
            precision = tp / (tp + fa) if (tp + fa) > 0 else 0.0
            recall = tp / n_val_runs
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            avg_delay = np.mean(delays) if delays else tolerance
            score = f1 - 1e-4 * avg_delay
            return score
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        best_params[model_name] = study.best_params.copy()
        if model_name == "MWDDM-H":
            best_params[model_name]['mode'] = 'H'
        elif model_name == "MWDDM-M":
            best_params[model_name]['mode'] = 'M'
        elif model_name == "VFDDM-H":
            best_params[model_name]['test_type'] = 'H'
        elif model_name == "VFDDM-M":
            best_params[model_name]['test_type'] = 'M'
        elif model_name == "VFDDM-K":
            best_params[model_name]['test_type'] = 'K'
    return best_params
# %%
def run_experiments(
    n_runs: int = 100,
    drift_type: str = 'gradual',
    model_names: list = None,
    params: dict = None,
    train_size: int = 200,
    valid_size: int = 1000,
    test_size: int = 4000,
    gradual_window: int = 500,
    K: int = 100,
    tolerance: int = 800,
    n_users: int = 100,
    n_items: int = 300,
    n_features: int = 5,
    temperature: float = 0.15,
):
    other_models = get_other_models()
    river_models = get_river_models()
    stats = {name: {'TP': 0, 'FA': 0, 'MD': 0, 'delays': []} for name in model_names}
    alarm_dict = {name: [] for name in model_names}
    true_drift_pos = None
    for run in tqdm(range(n_runs), desc="Experiments Progress"):
        df, true_drift = Generate_Drift_Data(
            seed=run,
            drift_type=drift_type,
            train_size=train_size,
            valid_size=valid_size,
            test_size=test_size,
            gradual_window=gradual_window,
            n_users=n_users,
            n_items=n_items,
            n_features=n_features,
            temperature=temperature
        )
        if true_drift_pos is None:
            true_drift_pos = true_drift
        detectors = {name: create_detector(name, params[name], K) for name in model_names}
        if "Topk-DDM" in model_names:
            ref_df = df[df['timestep'] < train_size]
            ref_x = np.stack(ref_df['user_emb'].values)
            ref_y = np.stack(ref_df['item_emb'].values)
            ref_rank = ref_df['rank'].values
            detectors["Topk-DDM"].set_reference(ref_x, ref_y, ref_rank)
        monitor_start = train_size + valid_size
        test_df = df[df['timestep'] >= monitor_start]
        first_alarms = {name: None for name in model_names}
        active_models = set(model_names)
        for _, row in test_df.iterrows():
            if not active_models:
                break
            t = row['timestep']
            rank = row['rank']
            binary_error = 1 if rank > K else 0
            for name in list(active_models):
                is_drift = False
                if name == "Topk-DDM":
                    detectors[name].update(row['user_emb'], row['item_emb'], rank)
                    is_drift = detectors[name].drift_detected
                elif name in other_models:
                    is_drift = detectors[name].update(binary_error)
                elif name in river_models:
                    detectors[name].update(binary_error)
                    is_drift = detectors[name].drift_detected
                if is_drift:
                    first_alarms[name] = t
                    active_models.remove(name)
        for name in model_names:
            alarm_t = first_alarms[name]
            alarm_dict[name].append(alarm_t)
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
    for name in model_names:
        tp, fa, md = stats[name]['TP'], stats[name]['FA'], stats[name]['MD']
        delays = stats[name]['delays']
        precision = tp / (tp + fa) if (tp + fa) > 0 else 0.0
        recall = tp / n_runs
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        avg_delay = np.mean(delays) if delays else float('nan')
        std_delay = np.std(delays) if delays else float('nan')
        results.append({
            "Model": name,
            "TP Rate": f"{(tp / n_runs) * 100:5.1f}%",
            "FA Rate": f"{(fa / n_runs) * 100:5.1f}%",
            "MD Rate": f"{(md / n_runs) * 100:5.1f}%",
            "F1 Score": f"{f1:.4f}",
            "Avg Delay": f"{avg_delay:6.1f} ± {std_delay:4.1f}" if delays else "N/A"
        })
    results = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print(results.to_string(index=False))
    print("=" * 80)
    return results, alarm_dict, true_drift_pos
# %%
def save_to_excel(results, file_path, sheet_name):
    with pd.ExcelWriter(file_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        results.to_excel(writer, index=False, sheet_name=sheet_name)
# %%
def plot_alarm_histogram(
    alarm_dict: dict,
    true_drift: int,
    tolerance: int = 800,
    save_path: str = "alarm_positions_histogram.pdf",
    figsize: tuple = (20, 15),  # 略微调大画布以适应大字体
):
    model_names = list(alarm_dict.keys())
    n_models = len(model_names)
    n_cols = 3
    n_rows = int(np.ceil(n_models / n_cols))

    all_alarms = []
    for name in model_names:
        all_alarms.extend([a for a in alarm_dict[name] if a is not None])

    if all_alarms:
        global_xmin = min(min(all_alarms), true_drift) - 50
        global_xmax = max(max(all_alarms), true_drift + tolerance) + 50
    else:
        global_xmin = true_drift - 200
        global_xmax = true_drift + tolerance + 200

    n_bins = 30
    global_bins = np.linspace(global_xmin, global_xmax, n_bins + 1)
    cmap = plt.cm.get_cmap('tab20', max(20, n_models))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)

    # 设定字体大小常量，方便统一调整
    TITLE_SIZE = 16
    LABEL_SIZE = 14
    TICK_SIZE = 12

    for idx, name in enumerate(model_names):
        r, c = divmod(idx, n_cols)
        ax = axes[r][c]

        alarms = [a for a in alarm_dict[name] if a is not None]
        if alarms:
            ax.hist(alarms, bins=global_bins, color=cmap(idx % 20),
                    alpha=0.75, edgecolor='black', linewidth=0.5)

        # 绘制真实漂移线和容忍区间
        ax.axvline(x=true_drift, color='red', linestyle='--', linewidth=2.5)
        ax.axvspan(true_drift, true_drift + tolerance, color='red', alpha=0.08)

        # --- 字体修改部分 ---
        ax.set_title(f"{name}", fontsize=TITLE_SIZE, fontweight='bold', pad=10)
        ax.set_xlabel('Timestep', fontsize=LABEL_SIZE)
        ax.set_ylabel('Count', fontsize=LABEL_SIZE)

        # 调整刻度字体大小
        ax.tick_params(axis='both', which='major', labelsize=TICK_SIZE)
        # ------------------
        ax.set_xlim(global_xmin, global_xmax)

        # 如果需要限制 y 轴刻度数量，防止太拥挤
        ax.yaxis.get_major_locator().set_params(integer=True)

    # 隐藏多余的子图
    for idx in range(n_models, n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r][c].set_visible(False)

    # 调整布局，rect 参数给总标题或边缘留出空间
    plt.tight_layout(pad=3.0)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    plt.show()
# %%
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    models_to_test = [
        "Topk-DDM",
        "BDDM",
        "MWDDM-H", "MWDDM-M",
        "VFDDM-H", "VFDDM-M", "VFDDM-K",
        "DDM", "EDDM",
        "HDDM-A", "HDDM-W",
        "FHDDM"
    ]
    default_params = get_all_default_params(models_to_test)
    drift_type = 'gradual'
    train_size = 200
    valid_size = 200
    test_size = 5000
    K = 20
    tolerance = 1000
    gradual_window = 800
    n_runs = 100
    n_users = 10
    n_items = 25
    n_features = 10
    temperature = 0.1
    tuned_params = tune_hyperparameters(
        model_names=models_to_test,
        drift_type=drift_type,
        train_size=train_size,
        valid_size=valid_size,
        test_size=test_size,
        gradual_window=gradual_window,
        K=K,
        tolerance=tolerance,
        n_users=n_users,
        n_items=n_items,
        n_features=n_features,
        temperature=temperature,
        n_trials=5,
        n_val_runs=10
    )
    print("\n>>> 使用调优后参数运行实验:")
    results, alarm_dict, true_drift = run_experiments(
        n_runs=n_runs,
        drift_type=drift_type,
        model_names=models_to_test,
        params=tuned_params,
        train_size=train_size,
        valid_size=valid_size,
        test_size=test_size,
        gradual_window=gradual_window,
        K=K,
        tolerance=tolerance,
        n_users=n_users,
        n_items=n_items,
        n_features=n_features,
        temperature=temperature
    )
    save_to_excel(results, 'results.xlsx', 'synthetic')
    plot_alarm_histogram(
        alarm_dict=alarm_dict,
        true_drift=true_drift,
        tolerance=tolerance,
        save_path='alarm_positions_histogram.pdf'
    )