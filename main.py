import numpy as np
from src.Topk_DDM import Topk_DDM


def run_demo(seed: int = 42):
    rng = np.random.default_rng(seed)
    k = 20
    dim = 8
    ref_size = 200
    stream_size = 500

    ref_x = rng.normal(0.0, 1.0, size=(ref_size, dim))
    ref_y = rng.normal(0.0, 1.0, size=(ref_size, dim))
    ref_rank = rng.integers(1, k * 2 + 1, size=ref_size)

    drifter = Topk_DDM(
        k=k,
        warning_threshold=2.0,
        drift_threshold=3.0,
        warm_start=30,
        verification_test="None",
        min_batch_samples=60,
        replace_bool=True,
        seed=seed
    )
    drifter.set_reference(ref_x, ref_y, ref_rank)

    print("Streaming begins. Drift will be injected halfway.")
    for t in range(stream_size):
        if t < stream_size // 2:
            x = rng.normal(0.0, 1.0, size=dim)
            y = rng.normal(0.0, 1.0, size=dim)
            rank = int(rng.integers(1, k + 1))
        else:
            x = rng.normal(1.0, 1.2, size=dim)
            y = rng.normal(1.0, 1.2, size=dim)
            rank = int(rng.integers(k + 1, k * 2 + 1))

        drifter.update(x, y, rank)

        if drifter.warning_detected and t % 20 == 0:
            print(f"[t={t}] warning detected")
        if drifter.drift_detected:
            print(f"[t={t}] drift detected")
            break

    if not drifter.drift_detected:
        print("No drift detected in this run.")


if __name__ == "__main__":
    run_demo()
