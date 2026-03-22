# %%
import pandas as pd
import numpy as np
import math
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from scipy.stats import norm
# %%
class DDM:
    def __init__(self, warning_threshold: float = 2.0, drift_threshold: float = 3.0, warm_start: int = 30):
        self.warning_threshold = warning_threshold
        self.drift_threshold = drift_threshold
        self.warm_start = warm_start
        self.reset()
    def reset(self):
        self.n = 0
        self.p_t = 0.0
        self.s_t = 0.0
        self.p_min = float('inf')
        self.s_min = float('inf')
        self.ps_min = float('inf')
        self.warning_detected = False
        self.drift_detected = False
    def update(self, error: int):
        self.n += 1
        self.p_t += (error - self.p_t) / self.n
        self.s_t = math.sqrt(max(0.0, self.p_t * (1.0 - self.p_t)) / self.n + 1e-12)
        if self.n > self.warm_start:
            current_ps = self.p_t + self.s_t
            if current_ps <= self.ps_min:
                self.p_min = self.p_t
                self.s_min = self.s_t
                self.ps_min = current_ps
            warning_level = self.p_min + self.warning_threshold * self.s_min
            drift_level = self.p_min + self.drift_threshold * self.s_min
            if current_ps > drift_level:
                self.drift_detected = True
                self.warning_detected = False
            elif current_ps > warning_level:
                self.warning_detected = True
                self.drift_detected = False
            else:
                self.warning_detected = False
                self.drift_detected = False
# %%
class Classifier_Test:
    def __init__(self, alpha: float = 0.05, seed: int = 42):
        self.alpha = alpha
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.reset()
    def reset(self):
        self.P_value = None
        self.statistic = None
        self.detected = False
    def test(self, ref_data: dict, new_data: dict):
        ref_features = np.column_stack([ref_data['x'], ref_data['y'], ref_data['rank']])
        new_features = np.column_stack([new_data['x'], new_data['y'], new_data['rank']])
        n_ref = ref_features.shape[0]
        n_new = new_features.shape[0]
        min_samples = min(n_ref, n_new)
        if n_ref > min_samples:
            idx = self.rng.choice(n_ref, size=min_samples, replace=False)
            ref_features = ref_features[idx]
        elif n_new > min_samples:
            idx = self.rng.choice(n_new, size=min_samples, replace=False)
            new_features = new_features[idx]
        all_features = np.vstack([ref_features, new_features])
        all_labels = np.hstack([np.zeros(min_samples), np.ones(min_samples)])
        x_train, x_test, y_train, y_test = train_test_split(
            all_features, all_labels,
            test_size=0.3,
            random_state=self.seed,
            stratify=all_labels
        )
        classifier = LGBMClassifier(
            random_state=self.seed,
            verbosity=-1,
            n_jobs=-1
        )
        classifier.fit(x_train, y_train)
        y_pred = classifier.predict(x_test)
        self.statistic = accuracy_score(y_test, y_pred)
        m = len(y_test)
        mu = 0.5
        sigma = np.sqrt(0.25 / m)
        z_score = (self.statistic - mu) / sigma
        self.P_value = norm.sf(z_score)
        self.detected = self.P_value < self.alpha
# %%
class Topk_DDM:
    def __init__(self,
                 k: int,
                 warning_threshold: float = 2.0,
                 drift_threshold: float = 3.0,
                 warm_start: int = 30,
                 alpha: float = 0.05,
                 seed: int = 42,
                 replace_bool: bool = True,
                 min_batch_samples: int | None = None,
                 Placeholder: int | None = None,
                 verification_test: str = 'Classifier'):
        self.k = k
        self.DDM = DDM(warning_threshold, drift_threshold, warm_start)
        if verification_test == 'Classifier':
            self.test = Classifier_Test(alpha, seed)
        elif verification_test == 'None':
            self.test = None
        self.rng = np.random.default_rng(seed)
        self.replace_bool = replace_bool
        self.min_batch_samples = min_batch_samples
        self.Placeholder = Placeholder if Placeholder is not None else self.k + 1
        self.reference_data = None
        self.reclean()
    def reclean(self):
        self.new_data = []
        self.drift_batch = None
        self.warning_detected = False
        self.drift_detected = False
    def set_reference(self, x: np.ndarray, y: np.ndarray, rank: np.ndarray | None = None):
        if x.ndim != 2:
            raise ValueError(f"`x` must be 2D array, but got shape {x.shape}")
        if y.ndim != 2:
            raise ValueError(f"`y` must be 2D array, but got shape {y.shape}")
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"`x` and `y` must have the same number of rows")
        if rank is None:
            rank = np.full((x.shape[0], 1), self.Placeholder)
        else:
            rank = np.asarray(rank, dtype=float)
            rank = np.nan_to_num(rank, nan=self.Placeholder)
        rank = rank.reshape(-1, 1) if rank.ndim == 1 else rank
        self.reference_data = {'x': x, 'y': y, 'rank': rank}
        if self.min_batch_samples is None:
            self.min_batch_samples = len(x)
    def update_monitor(self, rank: int | None = None):
        if rank is None:
            error = 1
            self.DDM.update(error)
        else:
            center = self.k / 2.0
            error_prob = 1.0 / (1.0 + np.exp(-(rank - center)))
            error = 1 if self.rng.random() < error_prob else 0
            self.DDM.update(error)
    def update(self, x: np.ndarray, y: np.ndarray, rank: int | None = None):
        if not isinstance(x, np.ndarray) or x.ndim != 1:
            raise ValueError(f"`x` must be a 1D numpy array, but got shape {x.shape}")
        if not isinstance(y, np.ndarray) or y.ndim != 1:
            raise ValueError(f"`y` must be a 1D numpy array, but got shape {y.shape}")
        if rank is not None and not isinstance(rank, (int, np.integer)):
            raise ValueError(f"`rank` must be an integer or None, but got {type(rank)}")
        if self.drift_detected:
            if self.replace_bool:
                self.reference_data = self.drift_batch
            self.DDM.reset()
            if self.test is not None:
                self.test.reset()
            self.reclean()
        actual_rank = self.Placeholder if rank is None else rank
        self.update_monitor(actual_rank)
        self.warning_detected = self.DDM.warning_detected or self.DDM.drift_detected
        if self.warning_detected:
            self.new_data.append({'x': x, 'y': y, 'rank': actual_rank})
        if len(self.new_data) >= self.min_batch_samples and self.DDM.drift_detected:
            df = pd.DataFrame(self.new_data)
            new_data_batch = {
                'x': np.array(df['x'].to_list()),
                'y': np.array(df['y'].to_list()),
                'rank': df['rank'].to_numpy().reshape(-1, 1)
            }
            if self.test is None:
                self.drift_detected = True
                self.drift_batch = new_data_batch
            else:
                self.test.test(self.reference_data, new_data_batch)
                if self.test.detected:
                    self.drift_detected = True
                    self.drift_batch = new_data_batch
                else:
                    self.DDM.reset()
                    self.reclean()