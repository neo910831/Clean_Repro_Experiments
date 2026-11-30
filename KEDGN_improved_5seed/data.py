"""Data pipeline for Improved KEDGN:
- Uses team-cleaned observations (0 <= minute <= 2880, valid physiological values).
- Preserves explicit binary observation mask (value == 0 such as Urine == 0 or MechVent == 0 is KEPT!).
- Fixes author's broken mask_normalize_static (which wiped out all z <= 0 static values!).
- Aggregates onto a 48-hour hourly median grid (T=48) to eliminate 97.7% eICU length extrapolation.
- Computes KEDGN's exact avg_interval density feature in normalized hours.
"""
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import DEMO, HOURS, ORIGINAL, P12, TEAM, UPSTREAM

sys.path.insert(0, str(TEAM / 'ML/src'))
from prepare import extract_record
from eicu_demo_features import (
    build_features, STAY, windowed, normalize as text_normalize,
    numeric_events, chart_events, merge_minutes,
)

STATIC_CONT = ('static_Age', 'static_Height', 'static_Weight')


def load_upstream_knowledge():
    """Load pinned KEDGN 36 variable order and official BERT-GPT 768-dim variable embeddings."""
    ts_params = np.load(UPSTREAM / 'ts_params.npy', allow_pickle=True).tolist()
    assert len(ts_params) == 36
    raw_emb = torch.load(UPSTREAM / 'physionet_bert_var_rep_gpt_source.pt', map_location='cpu', weights_only=False)
    emb = raw_emb.detach().clone().float()
    assert emb.shape == (36, 768) and torch.isfinite(emb).all()
    return ts_params, emb


def build_hourly_cube(events, ids, variables):
    """Build (N, 48, 36) hourly-median values, explicit binary mask (preserving value==0),
    and KEDGN avg_interval (in hours, 0 when unobserved)."""
    id_pos = {int(v): i for i, v in enumerate(ids)}
    var_pos = {name: j for j, name in enumerate(variables)}
    n, v = len(ids), len(variables)

    sub = events.loc[
        events['variable'].isin(var_pos)
        & events['elapsed_minute'].between(0, 2880)
        & events['clean_value'].notna(),
        ['RecordID', 'elapsed_minute', 'variable', 'clean_value'],
    ].copy()
    sub['row'] = sub['RecordID'].map(id_pos)
    sub = sub.loc[sub['row'].notna()]
    sub['row'] = sub['row'].astype(np.int64)
    sub['col'] = sub['variable'].map(var_pos).astype(np.int64)
    sub['hour'] = (sub['elapsed_minute'].to_numpy(dtype=np.float64) // 60).astype(np.int64).clip(0, HOURS - 1)

    agg = sub.groupby(['row', 'hour', 'col'], sort=False)['clean_value'].median().reset_index()

    values = np.zeros((n, HOURS, v), dtype=np.float32)
    mask = np.zeros((n, HOURS, v), dtype=np.float32)
    rows = agg['row'].to_numpy()
    hrs = agg['hour'].to_numpy()
    cols = agg['col'].to_numpy()
    values[rows, hrs, cols] = agg['clean_value'].to_numpy(dtype=np.float32)
    mask[rows, hrs, cols] = 1.0

    avg_interval = compute_avg_interval(mask)
    return values, mask, avg_interval


def compute_avg_interval(mask):
    """Exact KEDGN avg_interval on the 48-hour grid (in hours)."""
    n, t, v = mask.shape
    out = np.zeros((n, t, v), dtype=np.float32)
    # Vectorized per-stay/channel only over observed pairs
    obs_pairs = np.argwhere(mask.sum(axis=1) > 0)
    for i, c in obs_pairs:
        idx = np.flatnonzero(mask[i, :, c])
        if len(idx) == 1:
            out[i, idx[0], c] = t / 2.0
        else:
            diffs = np.diff(idx)
            right = np.append(diffs, t - idx[-1])
            left = np.insert(diffs, 0, idx[0])
            out[i, idx, c] = 0.5 * (left + right)
    return out


def mask_cube_channels(values, mask, variables, channels_to_mask):
    """Zero out specified channels in value, mask, and recompute avg_interval."""
    v_new = values.copy()
    m_new = mask.copy()
    var_pos = {name: j for j, name in enumerate(variables)}
    for ch in channels_to_mask:
        if ch in var_pos:
            j = var_pos[ch]
            v_new[:, :, j] = 0.0
            m_new[:, :, j] = 0.0
    return v_new, m_new, compute_avg_interval(m_new)


def extract_raw_static(frame):
    """Extract raw static arrays (N, 5): Age, Height, Weight, Gender, ICUType."""
    cols = ['static_Age', 'static_Height', 'static_Weight', 'static_Gender', 'static_ICUType']
    return frame.loc[:, cols].to_numpy(dtype=np.float32)


def fit_dynamic_stats(values, mask):
    """Compute per-channel robust stats (median/mean & std) over EXPLICITLY observed entries only."""
    v = values.shape[2]
    means = np.zeros(v, dtype=np.float32)
    stds = np.ones(v, dtype=np.float32)
    for c in range(v):
        obs = values[:, :, c][mask[:, :, c] > 0.5]
        if len(obs) > 0:
            lo, hi = np.percentile(obs, [1, 99])
            clipped = np.clip(obs, lo, hi)
            means[c] = float(np.mean(clipped))
            s = float(np.std(clipped))
            stds[c] = s if s > 1e-6 else 1.0
    return {'means': means, 'stds': stds}


def apply_dynamic_stats(values, mask, stats):
    """Standardize observed entries, clip to [-8, 8], zero out unobserved entries."""
    norm = (values - stats['means'][None, None, :]) / stats['stds'][None, None, :]
    norm = np.clip(norm, -8.0, 8.0) * mask
    return norm.astype(np.float32)


def fit_static_stats(raw_static):
    """Fit robust standardization for Age, Height, Weight on training set ONLY."""
    means = np.zeros(3, dtype=np.float32)
    stds = np.ones(3, dtype=np.float32)
    for j in range(3):
        obs = raw_static[:, j]
        obs = obs[np.isfinite(obs)]
        if len(obs) > 0:
            lo, hi = np.percentile(obs, [1, 99])
            clipped = np.clip(obs, lo, hi)
            means[j] = float(np.median(clipped))
            s = float(np.std(clipped))
            stds[j] = s if s > 1e-6 else 1.0
    return {'means': means, 'stds': stds}


def apply_static_stats(raw_static, stats):
    """Encode 12-dim static vector WITHOUT author's broken <=0 truncation bug:
    [3 standardized cont, 3 cont obs masks, 2 Gender one-hot, 4 ICUType one-hot]."""
    n = raw_static.shape[0]
    cont = raw_static[:, :3]
    obs_mask = np.isfinite(cont).astype(np.float32)
    cont_filled = np.where(np.isfinite(cont), cont, stats['means'][None, :])
    cont_norm = np.clip((cont_filled - stats['means'][None, :]) / stats['stds'][None, :], -8.0, 8.0) * obs_mask

    gender = raw_static[:, 3]
    g_oh = np.column_stack([
        (np.isfinite(gender) & (gender == 0)).astype(np.float32),
        (np.isfinite(gender) & (gender == 1)).astype(np.float32),
    ])

    icu = raw_static[:, 4]
    icu_oh = np.column_stack([
        (np.isfinite(icu) & (icu == code)).astype(np.float32) for code in (1, 2, 3, 4)
    ])

    out = np.concatenate([cont_norm, obs_mask, g_oh, icu_oh], axis=1).astype(np.float32)
    assert out.shape == (n, 12) and np.isfinite(out).all()
    return out


def load_ab_data(variables):
    x_ab = pd.read_parquet(ORIGINAL / 'features_AB.parquet')
    y_df = pd.read_csv(ORIGINAL / 'labels_AB.csv').set_index('RecordID').loc[x_ab.index]
    folds_df = pd.read_csv(ORIGINAL / 'folds3.csv').set_index('RecordID').loc[x_ab.index]
    ids = x_ab.index.to_numpy(dtype=np.int64)
    y = y_df['In_hospital_death'].to_numpy(dtype=np.int64)
    folds = folds_df['fold3'].to_numpy(dtype=np.int64)
    raw_static = extract_raw_static(x_ab)

    obs = pd.read_parquet(
        ORIGINAL / 'observations_AB.parquet',
        columns=['RecordID', 'elapsed_minute', 'variable', 'clean_value', 'quality_flag'],
    )
    obs = obs.loc[obs['quality_flag'].eq('valid')]
    values, mask, avg_interval = build_hourly_cube(obs, ids, variables)
    assert len(ids) == 8000 and int(y.sum()) == 1122
    return {
        'ids': ids, 'y': y, 'folds': folds,
        'values': values, 'mask': mask, 'avg_interval': avg_interval,
        'raw_static': raw_static,
    }


def load_set_c_data(variables):
    x_c = pd.read_parquet(ORIGINAL / 'C_evaluation/features_C.parquet')
    y_c = pd.read_csv(ORIGINAL / 'C_evaluation/labels_C.csv').set_index('RecordID').loc[x_c.index, 'In_hospital_death'].to_numpy(dtype=np.int64)
    ids = x_c.index.to_numpy(dtype=np.int64)
    raw_static = extract_raw_static(x_c)
    var_set = set(variables)

    accepted = []
    seen = set()
    with tarfile.open(P12 / 'set-c.tar.gz', 'r:gz') as archive:
        for member in archive:
            stem = Path(member.name).stem
            if not member.isfile() or not stem.isdigit():
                continue
            rid = int(stem)
            seen.add(rid)
            _, records, _ = extract_record(archive.extractfile(member).read(), rid)
            accepted.extend(
                (r_id, minute, var, val) for r_id, minute, var, _, val, flag, _ in records
                if var in var_set and flag == 'valid'
            )
    assert seen == set(ids) and len(ids) == 4000 and int(y_c.sum()) == 585
    obs = pd.DataFrame(accepted, columns=['RecordID', 'elapsed_minute', 'variable', 'clean_value'])
    values, mask, avg_interval = build_hourly_cube(obs, ids, variables)
    return {
        'ids': ids, 'y': y_c,
        'values': values, 'mask': mask, 'avg_interval': avg_interval,
        'raw_static': raw_static,
    }


def load_demo_data(variables):
    """Load eICU Demo (782 stays / 719 patients / 91 deaths) with P23 explicit urine mL alignment."""
    captured = {}

    def capture_ext(events, index):
        mode = 'hourly' if 'hourly' not in captured else 'native'
        captured[mode] = events.copy()
        return pd.DataFrame(index=index)

    cohort, frames, _, _ = build_features(DEMO, feature_extension=capture_ext)
    assert len(cohort) == 782 and int(cohort.y.sum()) == 91 and cohort.uniquepid.nunique() == 719

    # P23 explicit urine mL alignment (545 stays)
    frame_io, _ = windowed(
        DEMO, 'intakeOutput', cohort.index, 'intakeoutputoffset',
        ('cellpath', 'celllabel', 'cellvaluenumeric'), 'intakeoutputentryoffset',
    )
    select = (
        text_normalize(frame_io.cellpath).eq('flowsheet|flowsheet cell labels|i&o|output (ml)|urine')
        & text_normalize(frame_io.celllabel).eq('urine')
    )
    u_events = merge_minutes(numeric_events(chart_events(frame_io, select, 'Urine', 'cellvaluenumeric')))
    assert u_events[STAY].nunique() == 545
    u_df = u_events.rename(columns={STAY: 'RecordID', 'minute': 'elapsed_minute', 'value': 'clean_value'})
    u_df = u_df[['RecordID', 'elapsed_minute', 'variable', 'clean_value']]

    ids = cohort.index.to_numpy(dtype=np.int64)
    y = cohort.y.to_numpy(dtype=np.int64)
    groups = cohort.uniquepid.to_numpy()
    out = {}
    for mode in ('hourly', 'native'):
        ev = captured[mode].rename(columns={STAY: 'RecordID', 'minute': 'elapsed_minute', 'value': 'clean_value'})
        ev = ev.loc[ev['variable'] != 'Urine', ['RecordID', 'elapsed_minute', 'variable', 'clean_value']]
        ev = pd.concat([ev, u_df], ignore_index=True)
        values, mask, avg_interval = build_hourly_cube(ev, ids, variables)
        raw_static = extract_raw_static(frames[mode])
        out[mode] = {
            'ids': ids, 'y': y, 'groups': groups,
            'values': values, 'mask': mask, 'avg_interval': avg_interval,
            'raw_static': raw_static,
        }
    return out
