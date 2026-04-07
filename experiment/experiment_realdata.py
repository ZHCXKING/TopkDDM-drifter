# %%
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from src.rec_models import RecManager
from river.drift.binary import DDM, EDDM, HDDM_A, HDDM_W, FHDDM
from src.Topk_DDM import Topk_DDM
from src.other_drifter import BDDM, MWDDM, VFDDM
import random
import optuna
import json
import warnings
# %%
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# %%
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
# %%
def pre_tune_and_save(
    dataset_name: str,
    model_list: list,
    monitors_to_test: list,
    train_size: int = 20000,
    val_size: int = 1000,
    k_seed_map: dict = None,
    dim: int = 64,
    epochs: int = 20,
    n_trials: int = 20,
    max_retrains: int = 5,
    save_path: str = "best_params.json"
):
    if k_seed_map is None:
        k_seed_map = {50: [42]}
    all_best_params = {}
    for k in k_seed_map.keys():
        for rec_model_name in model_list:
            for monitor_name in monitors_to_test:
                best_params = tune_hyperparameters(
                    model_name=monitor_name,
                    dataset_name=dataset_name,
                    rec_model_type=rec_model_name,
                    train_size=train_size,
                    val_size=val_size,
                    K=k,
                    n_trials=n_trials,
                    dim=dim,
                    epochs=epochs,
                    max_retrains=max_retrains,
                    seed=1000
                )
                key = f"{dataset_name}|{rec_model_name}|{monitor_name}|K={k}"
                all_best_params[key] = best_params
    with open(save_path, "w") as f:
        json.dump(all_best_params, f, indent=4)
# %%
def load_best_params(save_path: str = "best_params.json"):
    if not Path(save_path).exists():
        raise FileNotFoundError(f"{save_path} not found. Please run pre_tune first.")
    with open(save_path, "r") as f:
        return json.load(f)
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
    elif model_name == "HDDM_A":
        return HDDM_A(**params)
    elif model_name == "HDDM_W":
        return HDDM_W(**params)
    elif model_name == "FHDDM":
        return FHDDM(**params)
    else:
        raise ValueError(f"Unknown model: {model_name}")
# %%
def tune_hyperparameters(
    model_name: str,
    dataset_name: str,
    rec_model_type: str,
    train_size: int = 20000,
    val_size: int = 1000,
    K: int = 50,
    n_trials: int = 20,
    dim: int = 16,
    epochs: int = 10,
    max_retrains: int = 5,
    seed: int = 42
):
    train_df, val_df, test_df = load_dataset(dataset_name, train_size=train_size, val_size=val_size)
    def objective(trial):
        if model_name in ["Topk-DDM", "DDM"]:
            params = {
                'warning_threshold': trial.suggest_categorical('warning_threshold', [1.5, 2.0, 2.5]),
                'drift_threshold': trial.suggest_categorical('drift_threshold', [2.5, 3.0, 3.5]),
            }
        elif model_name == "BDDM":
            params = {
                'window_size': trial.suggest_categorical('window_size', [100, 200, 300]),
                'delta': trial.suggest_categorical('delta', [0.01, 0.05, 0.1, 0.2, 0.25]),
            }
        elif "MWDDM" in model_name:
            params = {
                'short_window_size': trial.suggest_categorical('short_window_size', [100, 200, 300]),
                'long_window_size': trial.suggest_categorical('long_window_size', [400, 500, 600]),
                'delta': trial.suggest_categorical('delta', [0.001, 0.01, 0.1, 0.25]),
                'mode': 'H' if "H" in model_name else 'M'
            }
        elif "VFDDM" in model_name:
            params = {
                'window_size': trial.suggest_categorical('window_size', [100, 200, 300]),
                'delta': trial.suggest_categorical('delta', [1e-9, 1e-8, 1e-7, 1e-6]),
                'test_type': model_name.split('-')[-1]
            }
        elif model_name == "EDDM":
            params = {
                'alpha': trial.suggest_categorical('alpha', [0.9, 0.95, 0.99]),
                'beta': trial.suggest_categorical('beta', [0.8, 0.85, 0.89]),
            }
        elif model_name in ["HDDM_A", "HDDM_W"]:
            params = {
                'warning_confidence': trial.suggest_categorical('warning_confidence', [0.0025, 0.005, 0.01]),
                'drift_confidence': trial.suggest_categorical('drift_confidence', [0.0005, 0.001, 0.0025]),
            }
        elif model_name == "FHDDM":
            params = {
                'sliding_window_size': trial.suggest_categorical('sliding_window_size', [50, 100, 200, 300]),
                'confidence_level': trial.suggest_categorical('confidence_level', [1e-3, 1e-4, 1e-5, 1e-6]),
                'short_window_size': trial.suggest_categorical('short_window_size', [None, 20, 50])
            }
        else:
            params = {}
        detector = create_detector(model_name, params, K)
        results = run_drift_experiment(
            model_type=rec_model_type,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            drifter=detector,
            k=K,
            dim=dim,
            epochs=epochs,
            max_retrains=max_retrains,
            seed=seed
        )
        return results['hr']
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study.best_params
# %%
def load_dataset(dataset_name: str, train_size: int, val_size: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    project_dir = Path(__file__).resolve().parent.parent
    dataset_config = {
        "ML100": {
            "path": project_dir / "dataset" / "ml-latest-small" / "ML100.parquet",
            "timestamp_col": "timestamp",
            "user_col": "user_id",
            "item_col": "item_id",
        },
        "Twitch": {
            "path": project_dir / "dataset" / "twitch" / "twitch.parquet",
            "timestamp_col": "first_watch",
            "user_col": "user_id",
            "item_col": "item_id",
        },
    }
    if dataset_name not in dataset_config:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    cfg = dataset_config[dataset_name]
    df = pd.read_parquet(cfg["path"])
    df = df.rename(columns={
        cfg["user_col"]: "user_id",
        cfg["item_col"]: "item_id",
        cfg["timestamp_col"]: "timestamp",
    })
    df = df[["user_id", "item_id", "timestamp"]].copy()
    df = df.sort_values(["user_id", "timestamp"], ascending=[True, True]).reset_index(drop=True)
    total_samples = len(df)
    train_ratio = train_size / total_samples
    val_ratio = val_size / total_samples
    df['user_inter_idx'] = df.groupby('user_id').cumcount()
    df['user_total'] = df.groupby('user_id')['user_id'].transform('count')
    train_cutoff = (df['user_total'] * train_ratio).astype(int)
    train_cutoff = train_cutoff.clip(lower=1, upper=df['user_total'] - 2)
    val_len = (df['user_total'] * val_ratio).astype(int).clip(lower=1)
    val_cutoff = train_cutoff + val_len
    val_cutoff = val_cutoff.clip(upper=df['user_total'] - 1)
    df['split'] = 'test'
    df.loc[df['user_inter_idx'] < train_cutoff, 'split'] = 'train'
    df.loc[(df['user_inter_idx'] >= train_cutoff) & (df['user_inter_idx'] < val_cutoff), 'split'] = 'val'
    train_df = df[df['split'] == 'train'].copy()
    val_df = df[df['split'] == 'val'].copy()
    test_df = df[df['split'] == 'test'].copy()
    cols = ["user_id", "item_id", "timestamp"]
    return train_df[cols], val_df[cols], test_df[cols]
# %%
def calculate_metrics(top_k_items, target_item):
    hit = 0
    ndcg = 0.0
    found_indices = np.where(top_k_items == target_item)[0]
    if len(found_indices) > 0:
        hit = 1
        rank = found_indices[0] + 1
        ndcg = 1.0 / np.log2(rank + 1)
    return hit, ndcg
# %%
def run_drift_experiment(
    model_type: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    drifter,
    k: int = 10,
    dim: int = 64,
    epochs: int = 5,
    batch_size: int = 512,
    max_retrains: int = 5,
    seed: int = 42
):
    set_seed(seed)
    all_data = pd.concat([train_df, val_df, test_df])
    num_users = int(all_data['user_id'].max() + 1)
    num_items = int(all_data['item_id'].max() + 1)
    rec_manager = RecManager(model_type, num_users, num_items, dim, epochs, batch_size)
    rec_manager.train_on_df(train_df)
    is_topk_drifter = isinstance(drifter, Topk_DDM)
    if is_topk_drifter:
        val_x_list, val_y_list, val_rank_list = [], [], []
        for _, row in val_df.iterrows():
            x, y = rec_manager.get_embeddings(row)
            top_k_items = rec_manager.recommend_k(int(row['user_id']), k=k)
            found_indices = np.where(top_k_items == int(row['item_id']))[0]
            rank = int(found_indices[0]) + 1 if len(found_indices) > 0 else None
            val_x_list.append(x)
            val_y_list.append(y)
            val_rank_list.append(rank)
        drifter.set_reference(np.array(val_x_list), np.array(val_y_list), np.array(val_rank_list))
    warning_buffer = val_df.to_dict('records')
    drift_count = 0
    total_retrains = 0
    hr_list = []
    ndcg_list = []
    for i, row in test_df.iterrows():
        user_id = int(row['user_id'])
        item_id = int(row['item_id'])
        top_k_items = rec_manager.recommend_k(user_id, k=k)
        hit, ndcg = calculate_metrics(top_k_items, item_id)
        hr_list.append(hit)
        ndcg_list.append(ndcg)
        if drifter is not None:
            if is_topk_drifter:
                x, y = rec_manager.get_embeddings(row)
                rank = (np.where(top_k_items == item_id)[0][0] + 1) if hit else None
                drifter.update(x, y, rank)
            else:
                error = 0 if hit else 1
                drifter.update(error)
            warning_buffer.append(row.to_dict())
            if drifter.drift_detected:
                if total_retrains < max_retrains:
                    drift_count += 1
                    total_retrains += 1
                    drift_df = pd.DataFrame(warning_buffer)
                    rec_manager.retrain(drift_df)
                    warning_buffer = []
    avg_hr = np.mean(hr_list)
    avg_ndcg = np.mean(ndcg_list)
    return {
        "hr": avg_hr,
        "ndcg": avg_ndcg,
        "drift_count": drift_count,
        "model": rec_manager
    }
# %%
def run_full_benchmark(
    dataset_name: str,
    model_list: list,
    monitors_to_test: list,
    k_seed_map: dict,
    train_size: int = 20000,
    val_size: int = 1000,
    dim: int = 64,
    epochs: int = 20,
    n_trials: int = 10,
    max_retrains: int = 5,
    do_tuning: bool = True
):
    DEFAULT_PARAMS = {
        "Topk-DDM": {'warning_threshold': 2.0, 'drift_threshold': 3.0},
        "BDDM": {'window_size': 200, 'delta': 0.25},
        "MWDDM-H": {'short_window_size': 200, 'long_window_size': 500, 'delta': 0.01, 'mode': 'H'},
        "MWDDM-M": {'short_window_size': 200, 'long_window_size': 500, 'delta': 0.01, 'mode': 'M'},
        "VFDDM-H": {'window_size': 200, 'delta': 1e-7, 'test_type': 'H'},
        "VFDDM-M": {'window_size': 200, 'delta': 1e-7, 'test_type': 'M'},
        "VFDDM-K": {'window_size': 200, 'delta': 1e-7, 'test_type': 'K'},
        "DDM": {'warning_threshold': 2.0, 'drift_threshold': 3.0},
        "EDDM": {'alpha': 0.95, 'beta': 0.9},
        "HDDM_A": {'warning_confidence': 0.005, 'drift_confidence': 0.001},
        "HDDM_W": {'warning_confidence': 0.005, 'drift_confidence': 0.001},
        "FHDDM": {'sliding_window_size': 100, 'confidence_level': 0.000001, 'short_window_size': None}
    }
    train_df, val_df, test_df = load_dataset(dataset_name, train_size, val_size)
    all_results = []
    for k, seed_list in k_seed_map.items():
        for rec_model_name in model_list:
            for monitor_name in monitors_to_test:
                if do_tuning:
                    best_params_dict = load_best_params()
                    key = f"{dataset_name}|{rec_model_name}|{monitor_name}|K={k}"
                    if key not in best_params_dict:
                        raise ValueError(f"Missing tuned params for {key}")
                    best_params = best_params_dict[key]
                else:
                    best_params = DEFAULT_PARAMS.get(monitor_name, {})
                for seed in seed_list:
                    detector = create_detector(monitor_name, best_params, k)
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
                    result_entry = {
                        "Dataset": dataset_name,
                        "RecModel": rec_model_name,
                        "K": k,
                        "Drifter": monitor_name,
                        "Seed": seed,
                        "HR": res["hr"],
                        "NDCG": res["ndcg"],
                        "DriftCount": res["drift_count"],
                        "BestParams": str(best_params)
                    }
                    all_results.append(result_entry)
                    print(f"Model: {rec_model_name} | Monitor: {monitor_name} | K: {k} | Seed: {seed}")
    final_df = pd.DataFrame(all_results)
    with pd.ExcelWriter('results.xlsx', engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        final_df.to_excel(writer, index=False, sheet_name='realdata_ncf')
    print(final_df.to_string())
    return final_df
# %%
if __name__ == "__main__":
    CONFIG = {
        "dataset_name": "Twitch",
        "model_list": ['NCF'],
        "monitors_to_test": [
            "Topk-DDM",
            "BDDM",
            "MWDDM-H", "MWDDM-M",
            "VFDDM-H", "VFDDM-M", "VFDDM-K",
            "DDM",
            "EDDM",
            "HDDM_A", "HDDM_W",
            "FHDDM"
        ],
        "k_seed_map": {
            25: list(range(5)),
            50: list(range(5)),
            100: list(range(5)),
        },
        "train_size": 20000,
        "val_size": 200,
        "dim": 10,
        "epochs": 10,
        "n_trials": 5,
        "max_retrains": 1,
        "do_tuning": True
    }
    # pre_tune_and_save(
    #     dataset_name=CONFIG["dataset_name"],
    #     model_list=CONFIG["model_list"],
    #     monitors_to_test=CONFIG["monitors_to_test"],
    #     train_size=CONFIG["train_size"],
    #     val_size=CONFIG["val_size"],
    #     k_seed_map=CONFIG["k_seed_map"],
    #     dim=CONFIG["dim"],
    #     epochs=CONFIG["epochs"],
    #     n_trials=CONFIG["n_trials"],
    #     max_retrains=CONFIG["max_retrains"]
    # )
    full_results = run_full_benchmark(**CONFIG)