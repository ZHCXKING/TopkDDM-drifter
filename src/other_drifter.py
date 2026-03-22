# %%
import math
from collections import deque
import numpy as np
# %%
class BDDM:
    def __init__(self,
                 window_size: int = 30,
                 d_weight: float = 0.01,
                 delta: float = 0.25,
                 alpha: float | None = None):
        self.w = window_size
        self.d = d_weight
        self.delta = delta
        self.weights = np.array([1 + i * self.d for i in range(self.w)])
        self.sum_weights = np.sum(self.weights)
        if alpha is None:
            self.alpha = -math.log((1 + self.d) / 2.0) * self.w / self.sum_weights
        else:
            self.alpha = alpha
        self.window = deque(maxlen=self.w)
        self._reset()
    def _reset(self):
        self.instance_count = 0
        self.window.clear()
        self.p = 0.0
        self.s = 0.0
        self.p_max = 0.0
        self.s_max = 0.0
        self.drift_detected = False
    def update(self, error: int) -> bool:
        if self.drift_detected:
            self._reset()
        self.instance_count += 1
        self.window.append(error)
        if self.instance_count < self.w:
            return False
        window_array = np.array(self.window)
        self.p = np.sum(self.weights * window_array) / self.sum_weights
        variance = np.sum(self.weights * (window_array - self.p) ** 2) / self.sum_weights
        self.s = math.sqrt(variance)
        if self.p >= self.p_max:
            self.p_max = self.p
            self.s_max = self.s
            return False
        if self.p_max - self.p >= self.p_max * self.delta:
            epsilon = 1e-9
            s_sq = self.s ** 2 + epsilon
            s_max_sq = self.s_max ** 2 + epsilon

            term1_inner = (s_max_sq / s_sq) + (s_sq / s_max_sq) + 2
            term1 = 0.25 * math.log(0.25 * term1_inner)

            term2_numerator = (self.p_max - self.p) ** 2
            term2_denominator = s_max_sq + s_sq
            term2 = 0.25 * (term2_numerator / term2_denominator)
            b_distance = term1 + term2
            if b_distance >= self.alpha:
                self.drift_detected = True
                return True
        return False
# %%
class MWDDM:
    def __init__(self,
                 long_window_size: int = 500,
                 short_window_size: int = 100,
                 delta: float = 0.01,
                 theta_s: float = 0.78,
                 theta_l: float = 0.85,
                 diff_stable: float = 0.01,
                 diff_warning: float = 5.0,
                 mode: str = 'H'):
        if short_window_size >= long_window_size:
            raise ValueError(
                "short_window_size must be smaller than long_window_size.")
        self.n_l = long_window_size
        self.n_s = short_window_size
        self.delta = delta
        self.theta_s = theta_s
        self.theta_l = theta_l
        self.diff_stable = diff_stable
        self.diff_warning = diff_warning
        if mode.upper() not in ['H', 'M']:
            raise ValueError(
                "Mode must be 'H' (Hoeffding) or 'M' (McDiarmid).")
        self.mode = mode.upper()
        self.long_window = deque(maxlen=self.n_l)
        self.short_window = deque(maxlen=self.n_s)
        # Pre-calculate weights to optimize performance
        self.weights_stable_s = self._calculate_weights(
            self.n_s, self.diff_stable)
        self.weights_stable_l = self._calculate_weights(
            self.n_l, self.diff_stable)
        self.weights_warning_s = self._calculate_weights(
            self.n_s, self.diff_warning)
        self.weights_warning_l = self._calculate_weights(
            self.n_l, self.diff_warning)
        self._reset()
    def _reset(self):
        self.level = 'stable'
        self.long_window.clear()
        self.short_window.clear()
        self.u_max_s = 0.0
        self.u_max_l = 0.0
        self.u_max_s_prime = 0.0
        self.u_max_l_prime = 0.0
        self.drift_detected = False
    def _calculate_weights(self, size: int, diff: float) -> np.ndarray:
        return 1 + np.arange(size) * diff
    def _calculate_weighted_accuracy(self, window: deque, weights: np.ndarray) -> float:
        if not window:
            return 0.0
        window_arr = np.array(list(window))
        weighted_sum = np.sum(window_arr * weights)
        total_weight = np.sum(weights)
        return weighted_sum / total_weight if total_weight > 0 else 0.0
    def _calculate_hoeffding_bound(self, window_size: int) -> float:
        return math.sqrt(math.log(1 / self.delta) / (2 * window_size))
    def _calculate_mcdiarmid_bound(self, weights: np.ndarray) -> float:
        total_weight = np.sum(weights)
        if total_weight == 0:
            return float('inf')
        v = weights / total_weight
        sum_v_sq = np.sum(v ** 2)
        return math.sqrt((sum_v_sq * math.log(1 / self.delta)) / 2)
    def update(self, error: int) -> bool:
        if self.drift_detected:
            self._reset()
        val = 1 - error
        self.long_window.append(val)
        self.short_window.append(val)
        if len(self.long_window) < self.n_l:
            return False
        if self.level == 'stable':
            u_s_omega = self._calculate_weighted_accuracy(
                self.short_window, self.weights_stable_s)
            u_l_omega = self._calculate_weighted_accuracy(
                self.long_window, self.weights_stable_l)
            if u_s_omega > self.u_max_s:
                self.u_max_s = u_s_omega
            if u_l_omega > self.u_max_l:
                self.u_max_l = u_l_omega
            lambda_s = u_s_omega / self.u_max_s if self.u_max_s > 0 else 1.0
            lambda_l = u_l_omega / self.u_max_l if self.u_max_l > 0 else 1.0
            if lambda_s < self.theta_s or lambda_l < self.theta_l:
                self.level = 'warning'
                self.u_max_s_prime = u_s_omega
                self.u_max_l_prime = u_l_omega
        if self.level == 'warning':
            u_s_omega_prime = self._calculate_weighted_accuracy(
                self.short_window, self.weights_warning_s)
            u_l_omega_prime = self._calculate_weighted_accuracy(
                self.long_window, self.weights_warning_l)
            if u_s_omega_prime > self.u_max_s_prime:
                self.u_max_s_prime = u_s_omega_prime
            if u_l_omega_prime > self.u_max_l_prime:
                self.u_max_l_prime = u_l_omega_prime
            delta_s = self.u_max_s_prime - u_s_omega_prime
            delta_l = self.u_max_l_prime - u_l_omega_prime
            if self.mode == 'H':
                epsilon_s = self._calculate_hoeffding_bound(self.n_s)
                epsilon_l = self._calculate_hoeffding_bound(self.n_l)
            else:
                epsilon_s = self._calculate_mcdiarmid_bound(self.weights_warning_s)
                epsilon_l = self._calculate_mcdiarmid_bound(self.weights_warning_l)
            if delta_s > epsilon_s or delta_l > epsilon_l:
                self.drift_detected = True
                return True
        return False
# %%
class VFDDM:
    def __init__(self, window_size: int = 50, delta: float = 10e-7, test_type: str = 'H',
                 vp_min_size: int = 30, beta: float = 1.0, diff_0: float = 0.01):
        if test_type not in ['H', 'M', 'K']:
            raise ValueError("test_type must be one of 'H', 'M', or 'K'")
        self.n = window_size
        self.delta = delta
        self.test_type = test_type
        self.vp_min_size = vp_min_size
        self.beta = beta
        self.diff_0 = diff_0
        self.win = deque(maxlen=self.n)
        self.p = 0.0
        self.p_max = 0.0
        self.drift_detected = False
        self.vp_N1 = 0
        self.vp_m = 0
        self.sigma_sq = 0.0
        self.sigma_sq_c = self._calculate_critical_variance()
    def reset(self):
        self.win.clear()
        self.p = 0.0
        self.p_max = 0.0
        self.sigma_sq = self.sigma_sq_c
        self.vp_N1 = 0
        self.vp_m = 0
    def _calculate_critical_variance(self):
        epsilon_h = self._calculate_hoeffding_bound()
        if epsilon_h == 0:
            return 0.25
        return 0.25 - (1 / (3 * epsilon_h))
    def _calculate_bernstein_bound(self):
        t = (1 / self.n) * np.log(1 / self.delta)
        if t == 0:
            return np.inf
        return (1 / t) + np.sqrt((1 / t) ** 2 + (2 * self.sigma_sq) / t)
    def _calculate_hoeffding_bound(self):
        return np.sqrt(np.log(1 / self.delta) / (2 * self.n))
    def _calculate_mcdiarmid_bound(self):
        weights = np.array([self.diff_0 * i for i in range(1, self.n + 1)])
        sum_weights = np.sum(weights)
        if sum_weights == 0:
            return np.inf
        c_i = weights / sum_weights
        sum_c_sq = np.sum(c_i ** 2)
        return np.sqrt((sum_c_sq * np.log(1 / self.delta)) / 2)
    def _calculate_kolmogorov_bound(self):
        target = np.log(1 / self.delta)
        low, high = 0.0, 1.0
        for _ in range(100):
            mid = (low + high) / 2
            if mid == 0:
                low = 1e-9
                continue
            try:
                val = self.n * (2 * mid ** 2 + (4 / 3) * mid ** 3)
            except OverflowError:
                val = float('inf')
            if val < target:
                low = mid
            else:
                high = mid
        return high
    def update(self, error: int) -> bool:
        if self.drift_detected:
            self.drift_detected = False
            self.reset()
        prediction = 1 - error
        self.win.append(prediction)
        if len(self.win) < self.n:
            return False
        p_unweighted = sum(self.win) / self.n
        epsilon_b_min = (2 * np.log(1 / self.delta)) / (3 * self.n)
        if p_unweighted > self.p_max - epsilon_b_min:
            self.vp_m += 1
            if self.win[-1] == 1:
                self.vp_N1 += 1
            if self.vp_m > 1:
                N1, m = self.vp_N1, self.vp_m
                term1 = N1 * (1 - N1 / m) ** 2
                term2 = (m - N1) * (N1 / m) ** 2
                self.sigma_sq = (1 / (m + 1)) * (term1 + term2)
        if self.test_type == 'M':
            weights = np.array([self.diff_0 * i for i in range(1, self.n + 1)])
            p_weighted = np.sum(np.array(self.win) * weights) / np.sum(weights)
            self.p = p_weighted
        else:
            p_adjusted = p_unweighted / \
                         (1 - self.beta / (1 + np.exp(self.sigma_sq)))
            self.p = p_adjusted
        self.p_max = max(self.p_max, self.p)
        if self.sigma_sq <= self.sigma_sq_c and self.vp_m >= self.vp_min_size:
            epsilon = self._calculate_bernstein_bound()
        else:
            if self.test_type == 'H':
                epsilon = self._calculate_hoeffding_bound()
            elif self.test_type == 'M':
                epsilon = self._calculate_mcdiarmid_bound()
            else:
                epsilon = self._calculate_kolmogorov_bound()
        if self.p_max - self.p > epsilon:
            self.drift_detected = True
            return True
        return False