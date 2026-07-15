# AGENTS.md — Top-k DDM

## Quick start

```bash
# Python 3.12 + GPU torch (cu126)
python main.py
```

The single entrypoint is `main.py`. All experiments run through the `Framework` class in `utils/framework.py`.

## Architecture

- `utils/framework.py` — central orchestrator (`Framework` class). Three experiment modes:
  - `start_synth()` — synthetic classification drift (LED/RBF streams via river)
  - `start_recdata()` — synthetic recommendation drift (RecData generator)
  - `start_realdata()` — real-world data (pre-processed `.pkl` files from `dataset/Dataset/`)
- `utils/Topk_DDM.py` — the novel two-stage Top-k DDM algorithm
- `utils/other_drifter.py` — baseline drifters: BDDM, MWDDM, VFDDM
- `utils/db_ddm.py` — DB-DDM variant (DDM + MMD or classifier verification)
- `utils/evaluate_metrics.py` — HR@k and NDCG@k
- `utils/synth_data.py` — LED, RBF, RecData synthetic data generators
- `dataset/data_process.py` — preprocessing scripts for Twitch, Amazon, MovieLens (many commented out)
- `result/` — experiment runner scripts and figure/table output

`src/` and `experiment/` are empty (only `__pycache__/`).

## Key conventions

- **Two drifter update paths**: The `Framework.renew` flag (set `True` for Topk-DDM) controls how drifters are updated:
  - `renew=True`: drifters get `update(x, y, rank)` with user/item embeddings
  - `renew=False`: classic drifters get `update(error)` with a scalar error
- **BPR/SVD/MF bias column**: These cornac models append a bias to embeddings. The `del_offset` flag in `creat_recmodel()` controls whether `[:, :-1]` slicing is applied. BPR, MF, SVD need it; BiVAECF and HPF do not.
- **Topk_DDM.update() shape rules**: `x` must be 1D, `y` must be 2D (top-k item embeddings), `rank` must be 1D or `None`.
- **`set_reference()` shape rules**: `x` must be 2D, `y` must be 2D.
- **Modules use `# %%` cell separators** (VS Code interactive window style), but all are normal `.py` files.
- **Real data preprocessing**: `data_process.py` writes `.pkl` files to `dataset/Dataset/`. `start_realdata()` loads from there. The Amazon/ML sections are commented out; only Twitch is active. The datasets directories (`Dataset/`, `Original Dataset/`) are gitignored.

## Drifter names (for `control['drifter']`)

`Topk-DDM`, `DDM`, `EDDM`, `ADWIN`, `HDDM-A`, `HDDM-W`, `BDDM`, `MWDDM-H`, `MWDDM-M`, `VFDDM-H`, `VFDDM-M`, `VFDDM-K`, `Static Baseline`

## Model names

- Synthetic: `LGBM`, `RF`, `NB`, `KNN`, `MLP`
- Recommendation: `BPR`, `BiVAECF`, `HPF`, `MF`, `SVD`

## Result scripts

Run from the project root (they import `utils.framework`):
- `result/get_table.py` — detection accuracy table (multi-seed, synthetic streams)
- `result/get_ReclData.py` — HR/NDCG plots for synthetic RecData
- `result/get_twitch.py` — HR/NDCG plots for Twitch data
- `result/RealData_table.py` — real data results table
- `result/Sigmoid.py` — sigmoid function analysis

## Dependencies

Python 3.12, GPU-required torch (`torch~=2.9.0+cu126`). See `requirements.txt`.
