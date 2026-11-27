"""
Root-cause / anomaly-detection layer on top of CUTS+ (vendor/cuts_plus.py), reproducing the same
pipeline as ../aerca.py's main() - train, fit residual thresholds, root-cause analysis, causal
discovery evaluation - but using CUTS+'s predictor + learned causal graph instead of AERCA's
encoder/decoder.

CUTS+ itself only does causal discovery (vendor/cuts_plus.py's MultiCAD.train returns a graph). It
has no anomaly scoring or root-cause ranking. This module adds that layer on top, reusing the same
residual/EVT-threshold/top-k machinery aerca.py already implements (pot, topk, topk_at_step,
eval_causal_structure*) so the two pipelines are directly comparable.

Run:
    python3 cuts_plus_prototype/cuts_plus_rca.py --total-epoch 5 --synthetic-num-vars 20 \
        --synthetic-series-len 600
"""
import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, fields

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vendor'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cuts_plus import MultiCAD  # noqa: E402  (vendor/cuts_plus.py)
from utils.logger import MyLogger  # noqa: E402  (vendor/utils/logger.py)

import flood_labels  # noqa: E402
import mask_flood_events  # noqa: E402

from aerca import (  # noqa: E402
    eval_causal_structure,
    eval_causal_structure_binary,
    load_series_dict,
    pot,
    set_seed,
    topk,
    topk_at_step,
)


@dataclass
class CUTSPlusRCAConfig:
    # CUTS+ predictor architecture
    mlp_hid: int = 32
    gru_layers: int = 1
    shared_weights_decoder: bool = False
    concat_h: bool = True
    # How many past timesteps the GRU predictor actually recurs over before predicting the next value
    # (self.h0 resets fresh at the start of every window, so this - not wall-clock session length - is
    # the only history the model can ever use). 1 (upstream CUTS+'s own only published example config
    # also uses 1) means the model only ever sees the immediately preceding timestep. 6 is ~90 minutes
    # of lookback on the Zeeland flood-eval dataset's auto-detected 15-minute grid (see
    # cuts_plus_prototype/scratch/zeeland_flood_eval_dataset/*.parquet) - enough to let the GRU's
    # recurrence actually do something, at 6x the O(n_nodes^2) message-passing cost per window. A
    # dataset resampled onto a different grid (e.g. the *_5min eval variants, where 6 steps is only 30
    # minutes) should pass --input-step explicitly to get the same real-world lookback.
    input_step: int = 6
    batch_size: int = 256

    # Optimization
    total_epoch: int = 30
    lr_data_start: float = 1e-2
    lr_data_end: float = 1e-3
    weight_decay: float = 1e-4  # L2 regularization on the predictor (fitting_model), via Adam's weight_decay
    lr_graph_start: float = 1e-3
    lr_graph_end: float = 1e-4
    lambda_s_start: float = 1e-1
    lambda_s_end: float = 1e-2
    start_tau: float = 1.0
    end_tau: float = 0.1

    # Coarse-to-fine graph discovery
    n_groups: int = 32
    group_policy: str = 'multiply_2_every_5'
    show_graph_every: int = 1000  # effectively never - keep runs cheap
    graph_plot_every: int = 10  # log a labeled adjacency-matrix figure to TensorBoard every N epochs

    # Real-data pipeline only (ignored for synthetic data, which has no val_ids): every this many
    # epochs, scores the current (mid-training) model against the validation sessions and logs
    # held_out/val_mse to TensorBoard - the genuinely held-out counterpart to latent_data_pred/
    # pred_loss and graph_discov/data_loss, which are both measured on training data and can keep
    # moving (even diverging, as seen on the fill_policy sweep's Limburg runs) well past the point
    # where the model stops actually generalizing better. 0 (default) disables this entirely - no
    # extra forward passes, so every existing run/script is unaffected unless this is set.
    held_out_eval_every: int = 0

    # Root-cause / EVT thresholds (same semantics as aerca.AERCAConfig)
    causal_quantile: float = 0.80
    risk: float = 1e-2
    initial_level: float = 0.98
    num_candidates: int = 100

    # Data split: one continuous series, temporal split (CUTS+'s native data model)
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    # set_seed(seed) sets cudnn.deterministic=True/benchmark=False, but both run_pipeline and
    # run_real_data_pipeline then unconditionally set cudnn.benchmark=True for speed ("fixed batch
    # shapes throughout training") right after - silently undoing that. cuDNN's autotuned kernel choice
    # under benchmark=True isn't guaranteed to repeat run-to-run even with the same seed/code/hardware,
    # and over many epochs of CUTS+'s nonconvex Gumbel-softmax graph search that was found to be enough
    # to produce a ~10x swing in root-cause AC@k between two otherwise-identical runs, with the one-step
    # prediction MSE barely moving - see the two call sites below. True skips that override, trading
    # cuDNN's autotuning speed for actually getting set_seed()'s determinism.
    deterministic: bool = False

    # Synthetic data generation
    synthetic_num_vars: int = 174
    synthetic_series_len: int = 3000
    synthetic_edge_prob: float = 0.1
    synthetic_num_anomalies: int = 10
    synthetic_var_order: int = 4

    # Runtime / paths
    data_dir: str = ''  # directory of .parquet sessions (aerca.load_series_dict format); empty = synthetic
    save_dir: str = 'saved_models'
    log_dir: str = 'runs'
    device: str = ''
    predict_chunk_size: int = 512  # windows per forward pass in predict_residuals; lower this if
    # scoring/validation OOMs at high channel counts (message passing is O(n_nodes^2) per window)
    min_channel_availability: float = 0.0  # drop any channel observed in less than this fraction of
    # training rows (0.1 = 10%); always requires at least 1 real observation regardless of this value
    # (fill_missing has no mean to fall back on otherwise). Shrinks n_channels, which MultiCAD.train()
    # multiplies by total training timesteps several times over for its GPU-resident copies of the
    # whole dataset, so this is the main lever for fitting a wide, long-history dataset into limited
    # GPU memory
    checkpoint_every: int = 1  # save a resumable checkpoint to save_dir/checkpoint.pt every this many
    # epochs (real-data pipeline only) - rerunning the same command (same --save-dir) after an
    # interruption resumes from it automatically, with no separate --resume flag needed

    # K-fold cross-validation over the training-eligible session pool (val/score sessions are
    # completely unaffected). Used to assess how consistently the same causal edges get (re)discovered
    # when trained on different, overlapping subsets of sessions - an empirical confidence signal in
    # place of a ground-truth graph. n_folds=1 (default) disables k-fold entirely: byte-for-byte
    # identical to the single-training-set behavior. Combine with sweep.py (--sweep fold=0,1,...,K-1
    # --n-folds K --resume) to orchestrate all K folds sequentially with automatic resume, then
    # aggregate_kfold_graphs.py to combine the resulting graphs.
    n_folds: int = 1
    fold: int = 0  # which of the n_folds stripes to EXCLUDE from training this run (0-indexed);
    # must satisfy 0 <= fold < n_folds

    # Flood-event root-cause analysis (real-data pipeline only; ignored for synthetic data). Empty
    # (default) disables this entirely - behavior is then unchanged from before this was added.
    # flood_events_csv points at flood_events.py's events.csv; station_events.csv (used for the
    # per-channel root-cause labels) is expected alongside it in the same directory. Flood windows at
    # or above flood_min_alert are masked to NaN (same convention as mask_flood_events.py) in the
    # training and validation sessions only, so the causal graph is learned from normal conditions;
    # score (held-out) sessions are left untouched so their real flood-period values are available to
    # evaluate root-cause ranking (AC@k) against the station(s) that actually triggered each event.
    flood_events_csv: str = ''
    flood_min_alert: str = 'medium'

    # Opt-in alternative to the chronological val_ratio/test_ratio split above (default False: that
    # existing behavior, used by every run so far, is unaffected). When True, every session that
    # touches a flood_min_alert+ window goes to score (test) outright, instead of being NaN-masked
    # mid-session and kept in train/val - so flood samples are never partially diluted into training,
    # and score naturally also keeps the surrounding normal timesteps of those same sessions (most of
    # a session isn't inside the flood window), giving a test set with both flood and normal samples to
    # evaluate flood detection against (root_cause_analysis's AC@k, already computed when
    # flood_events_csv is set). val_ratio/test_ratio are still honored as targets (fractions of all
    # sessions, e.g. 0.8/0.1/0.1 train/val/test): score is padded with the most recent flood-free
    # sessions up to the test_ratio target (or just kept larger than requested if there are more flood
    # sessions than that target - a flood session is never dropped out of score to hit the ratio), and
    # the remaining flood-free sessions split train/val by val_ratio. Requires flood_events_csv.
    flood_aware_split: bool = False

    # CUTS+'s own iterative imputation (vendor/cuts_plus.py's MultiCAD.train): every epoch it predicts
    # a value for every masked/missing position from its own learned dynamics (data_pred). Whether
    # that prediction ever replaces the static mean-fill used as the working data is controlled here -
    # 'none' never updates it, so missing positions stay at the training mean for the whole run (this
    # pipeline's behavior before this option existed). Two policies turn the update on:
    #   'rate_X_after_Y'  after epoch Y, each epoch blends working data toward data_pred at rate X
    #                     (e.g. 'rate_0.1_after_5') - the observation mask is untouched, so these
    #                     positions still never contribute to the training loss as targets, only as
    #                     context for predicting other (real) timesteps.
    #   'every_N'         every N epochs, working data is replaced outright by data_pred AND the
    #                     observation mask is set to all-observed from then on - so previously-missing
    #                     positions start counting as real targets in the loss, trusting the model's
    #                     own predictions as ground truth. Stronger, more self-reinforcing; prefer
    #                     'rate_X_after_Y' unless this is specifically what's wanted.
    # Default 'rate_0.1_after_10': cuts_plus_prototype/sweep_fill_policy.sh's fill_policy sweep (see its
    # scratch/fill_policy_sweep results) found this was consistently among the best-generalizing
    # policies on held-out score sessions (mean z^2 of prediction residuals) across both a tide- and a
    # river-dominated region, while aggressive every_N bootstrapping (especially every_1) overfit to
    # its own self-reinforced training labels and generalized the worst of all policies tried.
    fill_policy: str = 'rate_0.1_after_10'


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Train CUTS+ + root-cause-analysis on synthetic data.')
    defaults = CUTSPlusRCAConfig()
    for f in fields(defaults):
        value = getattr(defaults, f.name)
        arg_type = (lambda s: s.lower() in ('1', 'true', 'yes')) if f.type is bool else f.type
        parser.add_argument(f'--{f.name.replace("_", "-")}', type=arg_type, default=value)
    return parser


def make_synthetic_series(config: CUTSPlusRCAConfig):
    """Single (T, N) VAR-driven series + (N, N) ground-truth adjacency (causal_struct_value[i, j] == 1
    means j causes i, matching aerca.make_synthetic_dataset's convention) + (T, N) binary anomaly
    labels. Everything before the final test_ratio segment is anomaly-free."""
    rng = np.random.default_rng(config.seed)
    p = config.synthetic_num_vars
    order = config.synthetic_var_order
    T = config.synthetic_series_len

    causal_struct_value = (rng.random((p, p)) < config.synthetic_edge_prob).astype(float)
    np.fill_diagonal(causal_struct_value, 1.0)
    coeffs = [causal_struct_value * rng.uniform(-0.3, 0.3, size=(p, p)) / order for _ in range(order)]

    test_len = int(config.test_ratio * T)
    clean_len = T - test_len
    shock_times = rng.choice(range(order * 2, test_len), size=config.synthetic_num_anomalies, replace=False)
    shock_vars = rng.integers(0, p, size=config.synthetic_num_anomalies)
    shocks = {clean_len + int(t): int(v) for t, v in zip(shock_times, shock_vars)}

    x = np.zeros((T, p))
    x[:order] = rng.normal(scale=0.1, size=(order, p))
    labels = np.zeros((T, p))
    for t in range(order, T):
        value = sum(coeffs[k] @ x[t - k - 1] for k in range(order))
        value += rng.normal(scale=0.1, size=p)
        if t in shocks:
            value[shocks[t]] += 5.0
        x[t] = value
    for t, var in shocks.items():
        affected = np.where(causal_struct_value[:, var] > 0)[0]
        labels[t:t + order, affected] = 1.0

    return x.astype(np.float32), causal_struct_value, labels, clean_len


def load_real_sessions(data_dir: str):
    """Loads a directory of .parquet sessions via aerca.load_series_dict. Returns
    (series_dict, means, stds) - means/stds are None unless a normalization_stats.json is present
    alongside the parquet files."""
    series_dict, means, stds = load_series_dict(data_dir)
    if len(series_dict) < 3:
        raise ValueError(
            f'load_real_sessions found {len(series_dict)} session(s) in {data_dir}, need at least 3 '
            f'(at least one each for training, threshold-fitting, and scoring).'
        )
    return series_dict, means, stds


def split_sessions_for_fold(pool_ids: list, n_folds: int, fold: int) -> list:
    """Returns pool_ids with fold's interleaved stripe (pool_ids[fold::n_folds]) excluded - i.e. this
    fold's training set. Striping (not contiguous blocks) is deliberate: pool_ids is chronologically
    sorted, and a contiguous slice would systematically remove one whole calendar span (a season, a
    weather regime) from that fold's training set - confounding cross-fold disagreement with regime
    differences rather than measuring genuine causal-discovery instability. n_folds=1 returns pool_ids
    unchanged (no stripe held out)."""
    if n_folds == 1:
        return list(pool_ids)
    held_out = set(pool_ids[fold::n_folds])
    return [sid for sid in pool_ids if sid not in held_out]


def compute_sparse_mask(mask_for_sparsity: np.ndarray, min_channel_availability: float):
    """Returns (sparse: bool array, min_count: int) - which channels are observed in fewer than
    min_channel_availability of mask_for_sparsity's rows (always at least 1 real observation required,
    regardless of how low min_channel_availability is set - see run_real_data_pipeline)."""
    min_count = max(1, round(min_channel_availability * mask_for_sparsity.shape[0]))
    return mask_for_sparsity.sum(axis=0) < min_count, min_count


def build_rain_exogeneity_mask(channel_names: list) -> np.ndarray:
    """(n_nodes, n_nodes) {0,1} matrix for MultiCAD.train()'s allowed_mask: forbids any non-rain
    channel ('RH_' prefix) from being discovered as a cause of a rain channel, since nothing in a
    water-level/discharge dataset can physically cause rainfall. Rain-to-rain and rain-to-WL/Q edges
    are left free to be discovered. Row = cause, column = effect, matching MultiCAD's internal Graph
    convention (see run_real_data_pipeline's `graph = graph.T` comment)."""
    is_rain = np.array([c.startswith('RH_') for c in channel_names])
    mask = np.ones((len(channel_names), len(channel_names)), dtype=np.float32)
    mask[~is_rain[:, None] & is_rain[None, :]] = 0.0
    return mask


def build_discharge_exogeneity_mask(channel_names: list) -> np.ndarray:
    """(n_nodes, n_nodes) {0,1} matrix for MultiCAD.train()'s allowed_mask: forbids any non-discharge
    channel ('Q_' prefix) from being discovered as a cause of a discharge channel - same exogeneity
    rule as build_rain_exogeneity_mask, applied to discharge instead of rain: a river's discharge is
    set by upstream hydrology (rainfall-runoff, dam/lock operation), not by the downstream water level
    it's used to help predict, so water level can't be discovered as a cause of discharge. Discharge-
    to-discharge, rain-to-discharge, and discharge-to-WL edges are left free to be discovered. Row =
    cause, column = effect, matching MultiCAD's internal Graph convention (see
    run_real_data_pipeline's `graph = graph.T` comment). Combine with build_rain_exogeneity_mask via
    elementwise multiplication when both rain and discharge channels are present."""
    is_discharge = np.array([c.startswith('Q_') for c in channel_names])
    mask = np.ones((len(channel_names), len(channel_names)), dtype=np.float32)
    mask[~is_discharge[:, None] & is_discharge[None, :]] = 0.0
    return mask


def concat_sessions(series_dict: dict, session_ids: list, boundary_gap: int):
    """Concatenates session DataFrames (in session_ids order) into one (T, N) array + an observ_mask
    that is 0 wherever the source data was NaN (real missing readings) and additionally 0 for the
    first `boundary_gap` timesteps of every session after the first, so CUTS+ (which natively
    supports missing/masked data) never trains on a window whose input reaches back into a different,
    unrelated session.

    Missing values are forward-filled (zero-order hold, matching CUTS+'s own recommended imputation
    strategy) independently per session, before concatenation - so a fill never bleeds from one
    session into the next. A session's leading NaN (before its first real observation) can't be
    forward-filled and is left as NaN - callers should still run fill_missing (e.g. with the training
    mean) as a fallback for that case, since the mask only excludes points from the loss, it doesn't
    stop NaN propagating through the forward pass."""
    raw_arrays = [series_dict[sid].values.astype(np.float32) for sid in session_ids]
    filled_arrays = [series_dict[sid].ffill().values.astype(np.float32) for sid in session_ids]
    data = np.concatenate(filled_arrays, axis=0)
    mask = (~np.isnan(np.concatenate(raw_arrays, axis=0))).astype(np.float32)
    offset = 0
    for arr in raw_arrays[:-1]:
        offset += arr.shape[0]
        mask[offset:offset + boundary_gap] = 0.0
    return data, mask


def build_opt(config: CUTSPlusRCAConfig, n_nodes: int):
    return OmegaConf.create({
        'n_nodes': n_nodes,
        'input_step': config.input_step,
        'batch_size': config.batch_size,
        'data_dim': 1,
        'total_epoch': config.total_epoch,
        'n_groups': min(config.n_groups, n_nodes),
        'group_policy': config.group_policy,
        'supervision_policy': 'full',
        'fill_policy': config.fill_policy,
        'show_graph_every': config.show_graph_every,
        'data_pred': {
            'pred_step': 1,
            'mlp_hid': config.mlp_hid,
            'gru_layers': config.gru_layers,
            'shared_weights_decoder': config.shared_weights_decoder,
            'concat_h': config.concat_h,
            'lr_data_start': config.lr_data_start,
            'lr_data_end': config.lr_data_end,
            'weight_decay': config.weight_decay,
        },
        'graph_discov': {
            'lambda_s_start': config.lambda_s_start,
            'lambda_s_end': config.lambda_s_end,
            'lr_graph_start': config.lr_graph_start,
            'lr_graph_end': config.lr_graph_end,
            'start_tau': config.start_tau,
            'end_tau': config.end_tau,
        },
    })


def predict_residuals(multicad: MultiCAD, data: np.ndarray, device, mask: np.ndarray = None,
                       chunk_size: int = 512):
    """One-step-ahead prediction residuals (actual - predicted) for every valid window in `data`,
    using the trained fitting_model and its current learned graph, in time order. `data` is 2D
    (T, N), already normalized the same way the training data was. `mask` (T, N), 1=observed,
    0=missing/imputed - defaults to all-observed. Returns (residuals, observed), where `observed`
    is the target-side mask aligned the same way as `residuals`, so callers can exclude residuals
    computed against imputed (never actually observed) values.

    Windows are processed `chunk_size` at a time rather than all at once: the network's internal
    message passing is O(n_nodes^2) per window, so a session with thousands of windows at a high
    channel count can exhaust memory in a single forward pass (this OOM'd at 633 channels with the
    whole-session batch this function used to build). Each window only depends on its own
    input_step-length slice - there's no recurrent state carried across windows - so chunking is
    purely a memory/batch-size choice and changes no result, only computed and reassembled in
    smaller pieces before being sorted back into time order."""
    n_nodes = data.shape[1]
    input_step = multicad.args.input_step
    if mask is None:
        mask = np.ones_like(data)
    data_t = torch.from_numpy(data[:, :, None]).float().to(device)
    mask_t = torch.from_numpy(mask[:, :, None]).float().to(device)

    t_length = data.shape[0]
    n_windows = t_length - input_step  # every valid window, none dropped
    t_idx_all = torch.arange(input_step, t_length, device=device, dtype=torch.long)
    x_offsets = torch.arange(-input_step, 0, device=device, dtype=torch.long)
    y_offsets = torch.zeros(1, device=device, dtype=torch.long)

    # Recompute the (untransposed, source->target) edge-weight matrix the network was actually
    # trained with - NOT the value returned by MultiCAD.train(), which gets transposed once for
    # comparison against true_cm and is not the convention the forward pass expects.
    graph = torch.einsum('nm,ml->nl', multicad.G, torch.sigmoid(multicad.GT))

    multicad.fitting_model.eval()
    residual_chunks, observed_chunks, t_idx_chunks = [], [], []
    with torch.no_grad():
        for start in range(0, n_windows, chunk_size):
            t_idx = t_idx_all[start:start + chunk_size]
            x_idx = t_idx.unsqueeze(1) + x_offsets.unsqueeze(0)
            y_idx = t_idx.unsqueeze(1) + y_offsets.unsqueeze(0)
            x = data_t[x_idx].permute(0, 2, 1, 3)
            y = data_t[y_idx].permute(0, 2, 1, 3)
            mask_x = mask_t[x_idx].permute(0, 2, 1, 3)
            mask_y = mask_t[y_idx].permute(0, 2, 1, 3)
            graph_expanded = graph[None].expand(x.shape[0], -1, -1)

            y_pred = multicad.fitting_model(x, mask_x, graph_expanded)
            residual_chunks.append((y - y_pred).squeeze(-1).squeeze(-1).cpu())
            observed_chunks.append(mask_y.squeeze(-1).squeeze(-1).cpu())
            t_idx_chunks.append(t_idx.cpu())

    residual = torch.cat(residual_chunks).numpy()
    observed = torch.cat(observed_chunks).numpy()
    order = np.argsort(torch.cat(t_idx_chunks).numpy())
    return residual[order], observed[order]


def session_data_and_mask(df):
    """Forward-fills one session's DataFrame (zero-order hold) and returns (filled_values, mask),
    where mask is 1 wherever the *original* (pre-fill) value was real - mirrors concat_sessions'
    per-session handling, for the single-session case (validation/scoring)."""
    raw = df.values.astype(np.float32)
    filled = df.ffill().values.astype(np.float32)
    mask = (~np.isnan(raw)).astype(np.float32)
    return filled, mask


def fill_missing(data: np.ndarray, fill_values: np.ndarray) -> np.ndarray:
    """Fallback fill for whatever NaN survives forward-filling (a session's leading gap, before its
    first real observation, can't be forward-filled). Replaces NaN in `data` (T, N) with the
    per-column `fill_values` (N,) - e.g. the training mean, so a masked position becomes exactly 0
    once normalized against that same mean."""
    return np.where(np.isnan(data), fill_values[None, :], data)


def fit_residual_thresholds(residuals: np.ndarray, observed: np.ndarray = None):
    """Per-column median/std of residuals. If `observed` (same shape, 1=observed) is given, only
    residuals computed against genuinely-observed values are used. Non-finite residuals (the network
    can output NaN/Inf for a window where some other channel's value is a numerically extreme
    outlier, since message passing mixes all channels together) are dropped before the statistics
    are computed, rather than poisoning median/std into NaN for the whole channel."""
    if observed is None:
        return np.median(residuals, axis=0), np.std(residuals, axis=0)
    median = np.full(residuals.shape[1], np.nan)
    std = np.full(residuals.shape[1], np.nan)
    for c in range(residuals.shape[1]):
        col = residuals[observed[:, c] > 0, c]
        col = col[np.isfinite(col)]
        if len(col) == 0:
            continue
        median[c] = np.median(col)
        std[c] = np.std(col)
    return median, std


def root_cause_analysis(residuals_test, labels_test, median, std, risk, initial_level, num_candidates,
                         input_step, observed=None, min_observed=50, min_std=1e-6):
    """Mirrors aerca.AERCA._testing_root_cause: z-score residuals against validation statistics, fit
    a per-variable POT threshold, and rank root causes with topk / topk_at_step. Per-channel POT
    fitting uses the same defensive guards as fit_pot_thresholds (too few genuinely-observed points,
    a near-constant z-score distribution, or pot() itself raising on a low-cardinality/discretized
    tail - real station data hits these, unlike the synthetic benchmark this was ported from) - a
    channel that fails any of them gets threshold=NaN instead of crashing the whole run. topk's
    `np.where(z_scores > threshold, ...)` already treats a NaN threshold as "never above," so that
    channel is simply excluded from the root-cause ranking rather than aborting it."""
    std_safe = np.where(std == 0, 1e-8, std)
    z_scores = (residuals_test - median) / std_safe

    pot_thresholds = np.full(z_scores.shape[1], np.nan)
    skipped_pot_error = []
    for i in range(z_scores.shape[1]):
        raw_col = z_scores[observed[:, i] > 0, i] if observed is not None else z_scores[:, i]
        col = raw_col[np.isfinite(raw_col)]
        if len(col) < min_observed or np.std(col) < min_std:
            continue
        try:
            pot_thresholds[i] = pot(col, risk, initial_level, num_candidates)[0]
        except Exception:
            skipped_pot_error.append(i)
    if skipped_pot_error:
        print(f'{len(skipped_pot_error)} channel(s) made pot() raise during root-cause analysis '
              f'(column index: {skipped_pot_error}) - skipped (threshold=NaN, never flagged) rather '
              f'than crashing.')

    # residuals_test[k] predicts labels_test[k + input_step] (batch_generater's windowing).
    labels_aligned = labels_test[input_step:]
    k_all = topk(z_scores, labels_aligned, pot_thresholds)
    k_at_step_all = topk_at_step(z_scores, labels_aligned)

    return {
        'ac@1': k_at_step_all[0], 'ac@3': k_at_step_all[2], 'ac@5': k_at_step_all[4],
        'ac@10': k_at_step_all[9], 'avg@10': np.mean(k_at_step_all),
        'ac*@1': k_all[0], 'ac*@10': k_all[9], 'ac*@100': k_all[99],
        'ac*@500': k_all[min(499, len(k_all) - 1)], 'avg*@500': np.mean(k_all),
    }


def fit_pot_thresholds(z_scores_val: np.ndarray, risk, initial_level, num_candidates,
                        observed: np.ndarray = None, min_observed: int = 50, min_std: float = 1e-6):
    """Unsupervised: fits a per-variable POT/EVT threshold from a validation (known-normal) z-score
    distribution. Unlike root_cause_analysis (which mirrors AERCA's benchmark convention of fitting
    POT on the evaluation window itself), this fits on held-out normal data and is meant to be
    applied to new data afterwards - the right shape for real deployment with no labels. If
    `observed` is given, only genuinely-observed z-scores are used per column. A column gets
    threshold=NaN (score_session/flags treats that as "never flags") instead of a value from pot(),
    for any of these reasons:
      - fewer than `min_observed` genuinely-observed entries (not enough for a meaningful tail fit)
      - median/std came out NaN (see fit_residual_thresholds) making every z-score non-finite
      - std below `min_std` - an exactly-constant channel's z-scores are exactly 0 everywhere, which
        pot() can't compute a threshold for at all (empty "peaks over threshold" array)
      - pot() raises anyway - a near-constant or discretized/low-cardinality channel (e.g. a
        real-world sensor that only reports a couple of distinct readings) can pass both guards
        above yet still make its top ~2% tail collapse to (near-)identical values, which is exactly
        what grimshaw()'s Grimshaw's-trick bounds divide by; this is caught generically here rather
        than trying to characterize every pathological input shape a real channel might produce.
    """
    thresholds = np.full(z_scores_val.shape[1], np.nan)
    skipped_nonfinite, skipped_degenerate, skipped_pot_error = [], [], []
    for i in range(z_scores_val.shape[1]):
        raw_col = z_scores_val[observed[:, i] > 0, i] if observed is not None else z_scores_val[:, i]
        col = raw_col[np.isfinite(raw_col)]
        if len(col) < min_observed:
            if len(col) < len(raw_col):
                skipped_nonfinite.append(i)
            continue
        if np.std(col) < min_std:
            skipped_degenerate.append(i)
            continue
        try:
            thresholds[i] = pot(col, risk, initial_level, num_candidates)[0]
        except Exception:
            skipped_pot_error.append(i)
    if skipped_nonfinite:
        print(f'{len(skipped_nonfinite)} channel(s) had non-finite (NaN/Inf) validation z-scores '
              f'(column index: {skipped_nonfinite}) - skipped rather than crashing pot().')
    if skipped_degenerate:
        print(f'{len(skipped_degenerate)} channel(s) have near-constant (std < {min_std}) validation '
              f'z-scores (column index: {skipped_degenerate}) - POT/EVT has no tail to fit on a '
              f'degenerate distribution, so these were skipped rather than crashing pot().')
    if skipped_pot_error:
        print(f'{len(skipped_pot_error)} channel(s) made pot() raise (likely a low-cardinality/'
              f'discretized tail - column index: {skipped_pot_error}) - skipped rather than crashing.')
    return thresholds


def score_session(multicad: MultiCAD, data_2d: np.ndarray, median, std, pot_thresholds, device,
                   mask: np.ndarray = None, chunk_size: int = 512):
    """Scores one (already-normalized) session against thresholds fit on validation data. Returns
    (residuals, z_scores, flags, observed) with flags[t, i] True where variable i's residual at time t
    exceeds its POT threshold - i.e. a candidate anomaly, with no label to check it against.
    `observed[t, i]` is 1 where that position was a real (not imputed) reading - callers should ignore
    flags/z_scores where observed is 0. `residuals` is returned (rather than just z_scores) so a
    caller with real anomaly labels for this session (see root_cause_analysis) can evaluate against
    them without a second forward pass through the model."""
    residuals, observed = predict_residuals(multicad, data_2d, device, mask=mask, chunk_size=chunk_size)
    std_safe = np.where(std == 0, 1e-8, std)
    z_scores = (residuals - median) / std_safe
    flags = z_scores > pot_thresholds[None, :]
    return residuals, z_scores, flags, observed


def causal_discovery_eval(graph: np.ndarray, causal_struct_value: np.ndarray, causal_quantile: float):
    auroc, auprc = eval_causal_structure(a_true=causal_struct_value, a_pred=graph)
    q = np.quantile(graph, q=causal_quantile)
    binary = (graph >= q).astype(float)
    _, _, _, _, hamming = eval_causal_structure_binary(a_true=causal_struct_value, a_pred=binary)
    f1 = f1_score(causal_struct_value.flatten(), binary.flatten())
    return {'auroc': auroc, 'auprc': auprc, 'f1': f1, 'hamming': hamming}


def plot_labeled_adjacency(graph: np.ndarray, channel_names: list, dpi: int = 300):
    """Heatmap of the discovered causal adjacency matrix (rows=effect, cols=cause) with channel
    names as axis tick labels, for logging to TensorBoard. Sized and rendered so labels stay
    legible even at ~100+ channels: figure size scales with channel count (not capped small),
    font size has a readable floor rather than shrinking to near-illegibility, and dpi is bumped
    well above matplotlib's 100dpi default."""
    n = graph.shape[0]
    side = max(8.0, n * 0.18)  # inches - grows with channel count instead of capping out
    fig, ax = plt.subplots(figsize=(side, side), dpi=dpi, layout='constrained')
    im = ax.imshow(graph, cmap='magma', vmin=float(np.min(graph)), vmax=float(np.max(graph)))
    tick_fontsize = max(7, min(11, 1400 / max(n, 1)))  # floor of 7pt - readable, not the old 4pt floor
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(channel_names, rotation=90, fontsize=tick_fontsize)
    ax.set_yticklabels(channel_names, fontsize=tick_fontsize)
    ax.set_xlabel('cause')
    ax.set_ylabel('effect')
    ax.set_title('Discovered causal adjacency (effect <- cause)')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return fig


def run_pipeline(config: CUTSPlusRCAConfig, log_dir_name: str = 'cuts_plus_rca'):
    """Runs the full train -> causal-discovery-eval -> root-cause-analysis pipeline and returns
    (multicad, graph, causal_metrics, rc_metrics). Separated from main() so tests can call it
    directly without going through argparse."""
    set_seed(config.seed)
    device = config.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda' and not config.deterministic:
        torch.backends.cudnn.benchmark = True  # fixed batch shapes throughout training - trades
        # set_seed()'s determinism for cuDNN's autotuned speed; config.deterministic=True keeps
        # set_seed()'s own cudnn.deterministic=True/benchmark=False instead (see the field's docstring)

    x, causal_struct_value, labels, clean_len = make_synthetic_series(config)
    val_len = int(config.val_ratio * len(x))
    train_len = clean_len - val_len

    train_data, val_data, test_data = x[:train_len], x[train_len:clean_len], x[clean_len:]
    test_labels = labels[clean_len:]

    train_mean, train_std = train_data.mean(axis=0), train_data.std(axis=0)
    train_std_safe = np.where(train_std == 0, 1.0, train_std)

    def normalize(d):
        return (d - train_mean) / train_std_safe

    n_nodes = x.shape[1]
    opt = build_opt(config, n_nodes)
    log = MyLogger(log_dir=os.path.join(os.getcwd(), config.log_dir, log_dir_name),
                    stdout=False, stderr=False, tensorboard=True)
    log.log_opt(opt)  # opt.yaml + TensorBoard hparams - the run's own input_step/lambda_s/tau/n_groups

    print(f'Training CUTS+ on {train_len} timesteps ({n_nodes} variables) using device={device}')
    channel_names = [f'var_{i}' for i in range(n_nodes)]

    def plot_epoch_graph(epoch_i, raw_graph):
        # raw_graph is untransposed (row=cause, col=effect) - transpose to match this pipeline's
        # display convention (row=effect, col=cause), same as the final graph below.
        if (epoch_i + 1) % config.graph_plot_every == 0:
            log.log_figures(plot_labeled_adjacency(raw_graph.T, channel_names), name='causal_graph',
                             iters=epoch_i + 1)

    multicad = MultiCAD(opt, log, device=device)
    train_norm = normalize(train_data)
    train_mask = np.ones_like(train_norm)
    graph = multicad.train(train_norm[:, :, None], train_mask[:, :, None], train_norm[:, :, None],
                            true_cm=causal_struct_value, epoch_callback=plot_epoch_graph)

    log.log_figures(plot_labeled_adjacency(graph, channel_names), name='causal_graph',
                     iters=config.total_epoch)

    print('=' * 50)
    causal_metrics = causal_discovery_eval(graph, causal_struct_value, config.causal_quantile)
    print(f"Causal discovery F1: {causal_metrics['f1']:.5f}")
    print(f"Causal discovery AUROC: {causal_metrics['auroc']:.5f}")
    print(f"Causal discovery AUPRC: {causal_metrics['auprc']:.5f}")
    print(f"Causal discovery Hamming Distance: {causal_metrics['hamming']:.5f}")
    for k, v in causal_metrics.items():
        log.log_metrics({f'test/causal_{k}': float(v)}, config.total_epoch)

    val_residuals, _ = predict_residuals(multicad, normalize(val_data), device,
                                          chunk_size=config.predict_chunk_size)
    median, std = fit_residual_thresholds(val_residuals)

    test_residuals, _ = predict_residuals(multicad, normalize(test_data), device,
                                           chunk_size=config.predict_chunk_size)
    rc_metrics = root_cause_analysis(test_residuals, test_labels, median, std,
                                      config.risk, config.initial_level, config.num_candidates,
                                      config.input_step)
    print('=' * 50)
    print(f"Root cause analysis AC@1: {rc_metrics['ac@1']:.5f}")
    print(f"Root cause analysis AC@3: {rc_metrics['ac@3']:.5f}")
    print(f"Root cause analysis AC@5: {rc_metrics['ac@5']:.5f}")
    print(f"Root cause analysis AC@10: {rc_metrics['ac@10']:.5f}")
    print(f"Root cause analysis Avg@10: {rc_metrics['avg@10']:.5f}")
    print(f"Root cause analysis AC*@1: {rc_metrics['ac*@1']:.5f}")
    print(f"Root cause analysis AC*@10: {rc_metrics['ac*@10']:.5f}")
    print(f"Root cause analysis AC*@100: {rc_metrics['ac*@100']:.5f}")
    print(f"Root cause analysis AC*@500: {rc_metrics['ac*@500']:.5f}")
    print(f"Root cause analysis Avg*@500: {rc_metrics['avg*@500']:.5f}")
    for k, v in rc_metrics.items():
        log.log_metrics({f'test/root_cause_{k}': float(v)}, config.total_epoch)

    save_dir = os.path.join(os.getcwd(), config.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(multicad.fitting_model.state_dict(), os.path.join(save_dir, 'cuts_plus_fitting_model.pt'))
    np.save(os.path.join(save_dir, 'cuts_plus_graph.npy'), graph)
    np.save(os.path.join(save_dir, 'cuts_plus_residual_median.npy'), median)
    np.save(os.path.join(save_dir, 'cuts_plus_residual_std.npy'), std)
    # Full config (not just opt - e.g. synthetic_num_vars/seed/deterministic aren't in opt), so a run's
    # actual settings are always on disk rather than needing to be re-derived after the fact.
    with open(os.path.join(save_dir, 'config.json'), 'w') as fh:
        json.dump(asdict(config), fh, indent=2)

    log.close()
    return multicad, graph, causal_metrics, rc_metrics


def run_real_data_pipeline(config: CUTSPlusRCAConfig, log_dir_name: str = 'cuts_plus_rca_real'):
    """Real-data counterpart to run_pipeline: no ground truth, so instead of computing AUROC/AC@k
    against labels that don't exist, it trains on all sessions but a held-out val/score fraction (whole
    sessions, never sliced, so nothing straddles a train/val/score boundary) - by default the most
    recent val_ratio/test_ratio fraction of sessions chronologically, or (config.flood_aware_split) every
    flood-touching session routed to score and the remaining flood-free sessions split train/val by
    val_ratio - fits residual + POT thresholds on the validation sessions, and scores the held-out
    sessions - saving flagged anomalies and the learned causal graph to save_dir."""
    set_seed(config.seed)
    device = config.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda' and not config.deterministic:
        torch.backends.cudnn.benchmark = True  # fixed batch shapes throughout training - trades
        # set_seed()'s determinism for cuDNN's autotuned speed; config.deterministic=True keeps
        # set_seed()'s own cudnn.deterministic=True/benchmark=False instead (see the field's docstring)

    series_dict, means, stds = load_real_sessions(config.data_dir)
    session_ids = sorted(series_dict.keys())

    station_events_csv = None
    flood_windows = []
    if config.flood_events_csv:
        station_events_csv = os.path.join(os.path.dirname(config.flood_events_csv), 'station_events.csv')
        flood_windows = mask_flood_events.load_windows(config.flood_events_csv, config.flood_min_alert)

    if config.n_folds < 1:
        raise ValueError(f'--n-folds must be >= 1 (got {config.n_folds}).')
    if not (0 <= config.fold < config.n_folds):
        raise ValueError(
            f'--fold ({config.fold}) must satisfy 0 <= fold < --n-folds ({config.n_folds}).'
        )

    if config.flood_aware_split:
        if not config.flood_events_csv:
            raise ValueError('--flood-aware-split requires --flood-events-csv, to know which sessions '
                              'touch a flood window.')
        flood_ids, normal_ids = [], []
        for sid in session_ids:
            idx = series_dict[sid].index
            overlaps = any(start < idx.max() and end > idx.min() for start, end in flood_windows)
            (flood_ids if overlaps else normal_ids).append(sid)
        if not flood_ids:
            raise ValueError(f'--flood-aware-split requested but no session touches a '
                              f'{config.flood_min_alert}+ alert window - lower --flood-min-alert or '
                              f'check --flood-events-csv.')

        # val_ratio/test_ratio are targets, as fractions of ALL sessions (same convention as the
        # chronological branch below) - but every flood session must land in score regardless of that
        # target, so score is padded with the most recent flood-free sessions up to n_score_target,
        # or (if there are more flood sessions than the target itself) just kept larger than requested
        # rather than ever dropping a flood session out of score.
        n_score_target = max(1, round(config.test_ratio * len(session_ids)))
        n_val = max(1, round(config.val_ratio * len(session_ids)))
        if len(flood_ids) > n_score_target:
            print(f'Flood-aware split: {len(flood_ids)} flood session(s) exceed the --test-ratio '
                  f'target of {n_score_target} - keeping all of them in score anyway (score will be '
                  f'larger than requested rather than dropping a flood session).')
        n_pad = max(0, n_score_target - len(flood_ids))
        test_pad_ids = normal_ids[-n_pad:] if n_pad else []
        remaining_normal_ids = normal_ids[:-n_pad] if n_pad else normal_ids
        if len(remaining_normal_ids) <= n_val:
            raise ValueError(f'Only {len(remaining_normal_ids)} flood-free session(s) left after '
                              f'padding score to {n_score_target}; need more than val ({n_val}) so at '
                              f'least one is left for training.')
        val_ids = remaining_normal_ids[-n_val:]
        pool_ids = remaining_normal_ids[:-n_val]
        score_ids = sorted(flood_ids + test_pad_ids)
        print(f'Flood-aware split: {len(flood_ids)} session(s) touch a {config.flood_min_alert}+ alert '
              f'window, padded with {len(test_pad_ids)} flood-free session(s) -> {len(score_ids)} score '
              f'(target {n_score_target}); remaining {len(remaining_normal_ids)} flood-free session(s) '
              f'split into {len(pool_ids)} train / {len(val_ids)} val.')
    else:
        n_score = max(1, round(config.test_ratio * len(session_ids)))
        n_val = max(1, round(config.val_ratio * len(session_ids)))
        if len(session_ids) <= n_val + n_score:
            raise ValueError(
                f'Only {len(session_ids)} sessions found in {config.data_dir}; need more than '
                f'val+score ({n_val}+{n_score}) so at least one whole session is left for training.'
            )
        pool_ids = session_ids[:-(n_val + n_score)]
        val_ids = session_ids[-(n_val + n_score):-n_score]
        score_ids = session_ids[-n_score:]

    train_ids = split_sessions_for_fold(pool_ids, config.n_folds, config.fold)
    if config.n_folds > 1:
        print(f'K-fold: {config.n_folds} folds, fold {config.fold} withholds '
              f'{len(pool_ids) - len(train_ids)} of {len(pool_ids)} training-eligible sessions.')
    print(f'Sessions: {len(train_ids)} train, {len(val_ids)} val, {len(score_ids)} score '
          f'(out of {len(session_ids)} total)')

    if config.flood_events_csv:
        masked_sessions = 0
        for sid in pool_ids + val_ids:
            series_dict[sid], hit = mask_flood_events.mask_dataframe(series_dict[sid], flood_windows)
            masked_sessions += int(hit.any())
        print(f'Flood RCA: masked {config.flood_min_alert}+ alert windows out of {masked_sessions} of '
              f'{len(pool_ids) + len(val_ids)} train/val session(s); score sessions left untouched so '
              f'real flood-period values are available to evaluate root-cause ranking against.')

    channel_names = list(series_dict[session_ids[0]].columns)

    # A channel observed in less than min_channel_availability of training rows has too little (or
    # no) signal to learn from - and with zero real observations, no train_mean at all, so
    # fill_missing can't fill it (NaN stays NaN), which poisons the whole network's gradients within
    # a step or two. Drop any such channel entirely - always at least the zero-observation case
    # (min_count floored at 1) regardless of how low min_channel_availability is set. Raising it above
    # 0 also trades away sparsely-observed channels to shrink n_channels - the main lever for fitting
    # a wide dataset into limited GPU memory, since MultiCAD.train() multiplies it by total training
    # timesteps several times over for its GPU-resident copies of the whole dataset.
    #
    # For k-fold (n_folds > 1), which channels survive must be decided once from the full training-
    # eligible pool, not from this fold's own (smaller) train_ids - otherwise folds could disagree
    # about which channels are sparse, and cuts_plus_graph.npy's row/column i wouldn't mean the same
    # channel across folds, silently breaking any cross-fold aggregation.
    if config.n_folds > 1:
        pool_data, pool_mask = concat_sessions(series_dict, pool_ids, boundary_gap=config.input_step)
        sparse, min_count = compute_sparse_mask(pool_mask, config.min_channel_availability)
        sparsity_rows = pool_mask.shape[0]
        del pool_data, pool_mask
        train_data, train_mask = concat_sessions(series_dict, train_ids, boundary_gap=config.input_step)
        scope = f'{sparsity_rows} pool rows shared by all {config.n_folds} folds'
    else:
        train_data, train_mask = concat_sessions(series_dict, train_ids, boundary_gap=config.input_step)
        sparse, min_count = compute_sparse_mask(train_mask, config.min_channel_availability)
        scope = f'{train_mask.shape[0]} training rows'

    if sparse.any():
        dropped = [c for c, drop in zip(channel_names, sparse) if drop]
        print(f'Dropping {len(dropped)} channel(s) with fewer than {min_count} observation(s) '
              f'({config.min_channel_availability:.1%} of {scope}) across all training sessions: '
              f'{dropped}')
        channel_names = [c for c, drop in zip(channel_names, sparse) if not drop]
        train_data = train_data[:, ~sparse]
        train_mask = train_mask[:, ~sparse]

    n_nodes = len(channel_names)
    boundary_cells = config.input_step * n_nodes * (len(train_ids) - 1)
    n_missing = (train_mask == 0).sum() - boundary_cells  # exclude boundary gaps, count only real NaN
    if n_missing > 0:
        print(f'{n_missing} / {train_data.size} training values are missing (NaN) - masked out of '
              f'training and filled with each channel\'s mean.')

    if means is not None and stds is not None:
        train_mean = means.reindex(channel_names).values.astype(np.float32)
        train_std = stds.reindex(channel_names).values.astype(np.float32)
    else:
        # nanmean/nanstd: train_data still has real NaN in it here, not yet filled.
        train_mean, train_std = np.nanmean(train_data, axis=0), np.nanstd(train_data, axis=0)
    train_std_safe = np.where(train_std == 0, 1.0, train_std)

    def normalize(d):
        return (fill_missing(d, train_mean) - train_mean) / train_std_safe

    opt = build_opt(config, n_nodes)
    log = MyLogger(log_dir=os.path.join(os.getcwd(), config.log_dir, log_dir_name),
                    stdout=False, stderr=False, tensorboard=True)
    log.log_opt(opt)  # opt.yaml + TensorBoard hparams - the run's own input_step/lambda_s/tau/n_groups
    log.log_metrics({'data/n_channels_dropped': int(sparse.sum()),
                      'data/n_channels_used': n_nodes,
                      'data/train_missing_fraction': float(n_missing / train_data.size)}, 0)

    print(f'Training CUTS+ on {train_data.shape[0]} timesteps across {len(train_ids)} sessions '
          f'({n_nodes} variables) using device={device}')

    def plot_epoch_graph(epoch_i, raw_graph):
        if (epoch_i + 1) % config.graph_plot_every == 0:
            log.log_figures(plot_labeled_adjacency(raw_graph.T, channel_names), name='causal_graph',
                             iters=epoch_i + 1)

    # Precomputed once (model-independent) so held_out_eval below only has to redo the actual forward
    # pass each time it fires, not session_data_and_mask/normalize too; also reused by the post-training
    # val_pairs computation right after multicad.train() returns, which used to recompute this itself.
    val_prepared = [(normalize(filled), mask) for vid in val_ids
                     for filled, mask in [session_data_and_mask(series_dict[vid][channel_names])]]

    def held_out_eval(epoch_i):
        # latent_data_pred/pred_loss and graph_discov/data_loss are both measured on training data and
        # can keep moving (even diverging - see the fill_policy sweep's Limburg runs) well past the
        # point the model stops actually generalizing better; this is the genuinely held-out
        # counterpart, scored against the current (mid-training) model exactly like the post-training
        # val/score loops below do, so it's directly comparable to the final numbers they report.
        if config.held_out_eval_every and (epoch_i + 1) % config.held_out_eval_every == 0:
            residual_chunks, observed_chunks = [], []
            for norm_filled, mask in val_prepared:
                r, o = predict_residuals(multicad, norm_filled, device, mask=mask,
                                          chunk_size=config.predict_chunk_size)
                residual_chunks.append(r)
                observed_chunks.append(o)
            residual = np.concatenate(residual_chunks)
            observed = np.concatenate(observed_chunks)
            mse = float(np.mean(residual[observed > 0] ** 2)) if observed.sum() > 0 else float('nan')
            log.log_metrics({'held_out/val_mse': mse}, epoch_i + 1)

    def epoch_callback(epoch_i, raw_graph):
        plot_epoch_graph(epoch_i, raw_graph)
        held_out_eval(epoch_i)

    save_dir = os.path.join(os.getcwd(), config.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, 'checkpoint.pt')

    multicad = MultiCAD(opt, log, device=device)
    train_norm = normalize(train_data)
    allowed_mask = build_rain_exogeneity_mask(channel_names) * build_discharge_exogeneity_mask(channel_names)
    # true_cm=None (no ground truth) - so, unlike run_pipeline, the graph MultiCAD.train() returns is
    # NOT auto-transposed into "row=effect, col=cause" convention. Transpose it ourselves below.
    # checkpoint_path lives in save_dir, so rerunning the exact same command (same --save-dir) after an
    # interruption resumes automatically - train() loads it if present, and skips loading (a fresh
    # start) if this is the first run.
    graph = multicad.train(train_norm[:, :, None], train_mask[:, :, None], train_norm[:, :, None],
                            true_cm=None, epoch_callback=epoch_callback,
                            checkpoint_path=checkpoint_path, checkpoint_every=config.checkpoint_every,
                            allowed_mask=allowed_mask)
    graph = graph.T

    log.log_figures(plot_labeled_adjacency(graph, channel_names), name='causal_graph',
                     iters=config.total_epoch)

    val_pairs = [predict_residuals(multicad, norm_filled, device, mask=mask,
                                    chunk_size=config.predict_chunk_size)
                 for norm_filled, mask in val_prepared]
    val_residuals = np.concatenate([r for r, _ in val_pairs], axis=0)
    val_observed = np.concatenate([o for _, o in val_pairs], axis=0)
    median, std = fit_residual_thresholds(val_residuals, observed=val_observed)
    val_z = (val_residuals - median) / np.where(std == 0, 1e-8, std)
    pot_thresholds = fit_pot_thresholds(val_z, config.risk, config.initial_level, config.num_candidates,
                                         observed=val_observed)
    unscoreable = [c for c, t in zip(channel_names, pot_thresholds) if np.isnan(t)]
    if unscoreable:
        print(f'{len(unscoreable)} channel(s) have too little validation data to set an anomaly '
              f'threshold, so they will never be flagged: {unscoreable}')

    station_windows = (flood_labels.load_station_windows(station_events_csv, config.flood_min_alert)
                        if station_events_csv else [])

    print('=' * 50)
    print('Scoring held-out sessions (no ground truth - reporting flagged fractions, not accuracy):')
    for sid in score_ids:
        filled, mask = session_data_and_mask(series_dict[sid][channel_names])
        residuals, z_scores, flags, observed = score_session(
            multicad, normalize(filled), median, std, pot_thresholds, device, mask=mask,
            chunk_size=config.predict_chunk_size)
        flagged_fraction = flags[observed > 0].mean() if observed.sum() > 0 else float('nan')
        per_var_fraction = np.array([
            flags[observed[:, c] > 0, c].mean() if observed[:, c].sum() > 0 else np.nan
            for c in range(flags.shape[1])
        ])
        top_vars = np.argsort(np.nan_to_num(per_var_fraction, nan=-1))[::-1][:5]
        top_str = ', '.join(f'{channel_names[i]} ({per_var_fraction[i] * 100:.1f}%)' for i in top_vars)
        print(f'  {sid}: {flagged_fraction * 100:.2f}% of observed (timestep, variable) pairs flagged; '
              f'most-flagged: {top_str}')
        log.log_metrics({f'test/score_{sid}_flagged_fraction': float(flagged_fraction)}, config.total_epoch)
        np.save(os.path.join(save_dir, f'cuts_plus_score_{sid}_z.npy'), z_scores)
        np.save(os.path.join(save_dir, f'cuts_plus_score_{sid}_flags.npy'), flags)
        np.save(os.path.join(save_dir, f'cuts_plus_score_{sid}_observed.npy'), observed)

        if station_windows:
            labels = flood_labels.build_channel_labels(channel_names, series_dict[sid].index, station_windows)
            # root_cause_analysis aligns labels[input_step:] against residuals (predict_residuals'
            # windowing) - check positives survive that slice, not just presence anywhere in the session.
            if labels[config.input_step:].sum() > 0:
                rc_metrics = root_cause_analysis(residuals, labels, median, std, config.risk,
                                                  config.initial_level, config.num_candidates,
                                                  config.input_step, observed=observed)
                print(f'  {sid}: flood root-cause AC@1={rc_metrics["ac@1"]:.3f} '
                      f'AC@5={rc_metrics["ac@5"]:.3f} Avg@10={rc_metrics["avg@10"]:.3f} '
                      f'({int(labels.sum())} labeled (timestep, station) flood exceedance(s))')
                log.log_metrics({f'test/root_cause_{sid}_{k}': float(v) for k, v in rc_metrics.items()},
                                 config.total_epoch)
                np.save(os.path.join(save_dir, f'cuts_plus_rca_{sid}_labels.npy'), labels)
            else:
                print(f'  {sid}: no flood exceedance overlaps this session - skipping labeled root-cause eval')

    edge_strength = graph.copy()
    np.fill_diagonal(edge_strength, 0.0)
    flat_idx = np.argsort(edge_strength.ravel())[::-1][:15]
    rows, cols = np.unravel_index(flat_idx, edge_strength.shape)
    print('=' * 50)
    print('Strongest discovered causal edges (effect <- cause):')
    for i, j in zip(rows, cols):
        print(f'  {channel_names[i]} <- {channel_names[j]}: {edge_strength[i, j]:.4f}')

    torch.save(multicad.fitting_model.state_dict(), os.path.join(save_dir, 'cuts_plus_fitting_model.pt'))
    np.save(os.path.join(save_dir, 'cuts_plus_graph.npy'), graph)
    np.save(os.path.join(save_dir, 'cuts_plus_residual_median.npy'), median)
    np.save(os.path.join(save_dir, 'cuts_plus_residual_std.npy'), std)
    np.save(os.path.join(save_dir, 'cuts_plus_pot_thresholds.npy'), pot_thresholds)
    # channel_names may differ from the dataset's raw column list (see the sparse-channel drop above),
    # so the graph's row/column order can't always be recovered from the dataset alone.
    with open(os.path.join(save_dir, 'channel_names.json'), 'w') as fh:
        json.dump(channel_names, fh, indent=2)
    # Full config (not just opt - e.g. data_dir/flood_events_csv/val_ratio/deterministic aren't in opt),
    # so a run's actual settings are always on disk rather than needing to be re-derived after the fact.
    with open(os.path.join(save_dir, 'config.json'), 'w') as fh:
        json.dump(asdict(config), fh, indent=2)

    log.close()
    return multicad, graph


def main():
    config = CUTSPlusRCAConfig(**vars(build_arg_parser().parse_args()))
    if config.data_dir:
        run_real_data_pipeline(config)
    else:
        run_pipeline(config)


if __name__ == '__main__':
    main()
