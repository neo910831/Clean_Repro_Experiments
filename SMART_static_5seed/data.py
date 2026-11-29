"""Data loading and leak-free dynamic + static preprocessing for SMART+Static."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from common import ORIGINAL, P12, DEMO, SMART_BASE, TEAM, MASK_SEED, read_json, sha

sys.path.append(str(TEAM / 'ML/src'))
from prepare import UNITS
CHANNELS = tuple(UNITS)
EVENTS = ['RecordID', 'elapsed_minute', 'variable', 'clean_value']
STATIC_CONT = ('static_Age', 'static_Height', 'static_Weight')
STATIC_GENDER = (0.0, 1.0)
STATIC_ICU = (1.0, 2.0, 3.0, 4.0)


def build_cube(events, ids):
    if not ids.is_unique:
        raise ValueError('Duplicate encounter IDs')
    frame = events.loc[:, EVENTS].copy()
    frame['hour'] = np.minimum(frame.elapsed_minute.to_numpy() // 60, 47).astype(int)
    hourly = frame.groupby(['RecordID', 'hour', 'variable'], sort=False, observed=True).clean_value.median().reset_index()
    values = np.zeros((len(ids), 48, 37), dtype=np.float32)
    observed = np.zeros_like(values, dtype=bool)
    row = ids.get_indexer(hourly.RecordID)
    channel = pd.Index(CHANNELS).get_indexer(hourly.variable)
    values[row, hourly.hour, channel] = hourly.clean_value.to_numpy(dtype=np.float32)
    observed[row, hourly.hour, channel] = True
    return values, observed


def hour_masks(n, design, length, repeat):
    if design == 'clean':
        return np.zeros((n, 48), dtype=bool)
    if design == 'full':
        return np.ones((n, 48), dtype=bool)
    rng = np.random.default_rng(MASK_SEED + repeat)
    if design == 'random':
        rank = np.argsort(rng.random((n, 48)), axis=1, kind='stable')
        result = np.zeros((n, 48), dtype=bool)
        np.put_along_axis(result, rank[:, :length], True, axis=1)
        return result
    if design != 'block':
        raise ValueError(design)
    start = np.floor(rng.random(n) * (49 - length)).astype(int)
    hours = np.arange(48)[None, :]
    return (hours >= start[:, None]) & (hours < start[:, None] + length)


def masked_events(events, ids, channels, hours):
    row = ids.get_indexer(events.RecordID)
    if (row < 0).any():
        raise ValueError('Unknown event ID')
    hour = np.minimum(events.elapsed_minute.to_numpy() // 60, 47).astype(int)
    target = events.variable.isin(channels).to_numpy()
    removed = target & hours[row, hour]
    return events.loc[~removed], {
        'target_events': int(target.sum()),
        'removed_events': int(removed.sum()),
        'actual_removed_event_fraction': float(removed.sum() / target.sum()) if target.any() else 0.0,
        'removed_clock_fraction': float(hours.mean()),
    }


def extract_raw_static(df):
    """Return raw [N, 3] continuous float64 and [N, 6] categorical one-hot float32."""
    cont = df.loc[:, list(STATIC_CONT)].to_numpy(dtype=np.float64)
    g = df['static_Gender'].to_numpy(dtype=np.float64)[:, None]
    icu = df['static_ICUType'].to_numpy(dtype=np.float64)[:, None]
    g_oh = np.where(np.isnan(g), 0.0, (g == np.array(STATIC_GENDER)).astype(np.float64))
    icu_oh = np.where(np.isnan(icu), 0.0, (icu == np.array(STATIC_ICU)).astype(np.float64))
    cat = np.concatenate([g_oh, icu_oh], axis=1).astype(np.float32)
    return cont, cat


def fit_dynamic_scaler(values, mask, indices):
    x = values[indices].astype(np.float64)
    valid = mask[indices]
    count = valid.sum(axis=(0, 1))
    mean = np.divide(np.where(valid, x, 0.0).sum(axis=(0, 1)), count, out=np.zeros(37), where=count > 0)
    var = np.divide(np.where(valid, (x - mean) ** 2, 0.0).sum(axis=(0, 1)), count, out=np.zeros(37), where=count > 0)
    scale = np.sqrt(var)
    fallback = (count == 0) | (scale == 0)
    scale[fallback] = 1.0
    return {'mean': mean.tolist(), 'scale': scale.tolist()}


def normalize_dynamic(values, mask, scaler):
    mean = np.array(scaler['mean'], dtype=np.float64)
    scale = np.array(scaler['scale'], dtype=np.float64)
    out = np.where(mask, (values.astype(np.float64) - mean) / scale, 0.0).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite standardized dynamic values')
    return out


def fit_static_scaler(cont_raw, indices):
    """Robust train-only scaler (median + 1%-99% clipped std, matching P33 CNN)."""
    sub = cont_raw[indices]
    medians, scales = [], []
    for j in range(sub.shape[1]):
        col = sub[:, j]
        valid = col[np.isfinite(col)]
        if len(valid) == 0:
            medians.append(0.0)
            scales.append(1.0)
        else:
            med = float(np.median(valid))
            lo, hi = np.quantile(valid, (0.01, 0.99))
            sd = float(np.std(np.clip(valid, lo, hi)))
            medians.append(med)
            scales.append(sd if (np.isfinite(sd) and sd > 1e-6) else 1.0)
    return {'median': medians, 'scale': scales}


def normalize_static(cont_raw, cat_oh, scaler):
    """Return [N, 12] float32: 3 scaled cont (clamped [-8,8]) + 3 cont masks + 6 cat one-hot."""
    med = np.array(scaler['median'], dtype=np.float64)[None, :]
    scale = np.array(scaler['scale'], dtype=np.float64)[None, :]
    present = np.isfinite(cont_raw)
    scaled = np.where(present, np.clip((cont_raw - med) / scale, -8.0, 8.0), 0.0).astype(np.float32)
    mask = present.astype(np.float32)
    out = np.concatenate([scaled, mask, cat_oh.astype(np.float32)], axis=1)
    if not np.isfinite(out).all() or out.shape[1] != 12:
        raise ValueError('Invalid static tensor')
    return out


def load_ab_with_static():
    """Load verified A/B 37-channel hourly cube + 5 static variables (no test access)."""
    in_dir = SMART_BASE / 'artifacts/inputs_ab_v2'
    manifest = read_json(in_dir / 'inputs.json')
    if sha(in_dir / 'ab.npz') != manifest['bundle_sha256']:
        raise ValueError('SMART inputs_ab_v2 bundle hash mismatch')
    with np.load(in_dir / 'ab.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    ids = pd.Index(arrays['ids'], name='RecordID')
    feat_path = ORIGINAL / 'features_AB.parquet'
    if sha(feat_path) != manifest['sources']['features_reference']['sha256']:
        raise ValueError('features_AB.parquet hash mismatch')
    feat_ab = pd.read_parquet(feat_path, columns=list(STATIC_CONT) + ['static_Gender', 'static_ICUType'])
    feat_ab = feat_ab.loc[ids]
    assert feat_ab.index.equals(ids)
    cont_raw, cat_oh = extract_raw_static(feat_ab)
    arrays['static_cont_raw'] = cont_raw
    arrays['static_cat_oh'] = cat_oh
    provenance = {
        'inputs_ab_v2_sha256': manifest['bundle_sha256'],
        'features_ab_sha256': sha(feat_path),
        'n': int(len(ids)),
        'deaths': int(arrays['y'].sum()),
    }
    return arrays, provenance


def load_c_with_static():
    """Evaluation-only: load Set C events, labels, and verified static features."""
    sys.path.insert(0, str(TEAM / 'R1_baseline'))
    from r1_features import p12_c_events
    y = pd.read_csv(ORIGINAL / 'C_evaluation/labels_C.csv').set_index('RecordID').In_hospital_death
    feat_c = pd.read_parquet(
        ORIGINAL / 'C_evaluation/features_C.parquet',
        columns=list(STATIC_CONT) + ['static_Gender', 'static_ICUType'],
    )
    if not feat_c.index.equals(y.index):
        raise ValueError('Set C feature and label order mismatch')
    p7 = read_json(ORIGINAL / 'C_evaluation/evaluation_manifest.json')
    if sha(P12 / 'set-c.tar.gz') != p7['C_archive_sha256'] or sha(P12 / 'Outcomes-c.txt') != p7['labels_sha256']:
        raise ValueError('Set C raw files changed from P7')
    ab_ids = pd.read_csv(ORIGINAL / 'labels_AB.csv').RecordID
    if len(y) != 4000 or y.sum() != 585 or y.index.isin(ab_ids).any():
        raise ValueError('Set C cohort mismatch or A/B overlap')
    events = p12_c_events(P12 / 'set-c.tar.gz', y.index)
    cont_raw, cat_oh = extract_raw_static(feat_c)
    return y, events, cont_raw, cat_oh


def load_demo_with_static():
    """Evaluation-only: load eICU Demo hourly/native events, labels, groups, and static features."""
    from eicu_demo_features import (
        build_features, STAY, windowed, normalize as text_normalize,
        numeric_events, chart_events, merge_minutes, INPUT_TABLES,
    )
    expected_source = read_json(TEAM / 'ML/reports/資料來源核對.json')
    expected = {item['file']: item['actual_sha256'] for item in expected_source['verified_files']}
    for table in INPUT_TABLES:
        name = table + '.csv.gz'
        if sha(DEMO / name) != expected[name]:
            raise ValueError(f'Demo table hash mismatch: {name}')

    EVENTS = ['RecordID', 'elapsed_minute', 'variable', 'clean_value']
    gathered = []
    def collect(events, index):
        gathered.append(events.rename(columns={STAY: 'RecordID', 'minute': 'elapsed_minute', 'value': 'clean_value'}).loc[:, EVENTS])
        return pd.DataFrame(index=index)

    cohort, frames, funnel, late = build_features(DEMO, collect)
    if len(cohort) != 782 or int(cohort.y.sum()) != 91 or cohort.uniquepid.nunique() != 719:
        raise ValueError('Demo cohort differs from R1/P62')
    frame, _ = windowed(
        DEMO, 'intakeOutput', cohort.index, 'intakeoutputoffset',
        ('cellpath', 'celllabel', 'cellvaluenumeric'), 'intakeoutputentryoffset',
    )
    select = (
        text_normalize(frame.cellpath).eq('flowsheet|flowsheet cell labels|i&o|output (ml)|urine')
        & text_normalize(frame.celllabel).eq('urine')
    )
    urine = merge_minutes(numeric_events(chart_events(frame, select, 'Urine', 'cellvaluenumeric')))
    if urine[STAY].nunique() != 545:
        raise ValueError('Demo urine coverage mismatch')
    urine = urine.rename(columns={STAY: 'RecordID', 'minute': 'elapsed_minute', 'value': 'clean_value'}).loc[:, EVENTS]

    outputs = []
    for (mode, features), events in zip(frames.items(), gathered, strict=True):
        weights = (
            features.static_Weight.dropna()
            .rename('clean_value').rename_axis('RecordID').reset_index()
            .assign(elapsed_minute=0, variable='Weight')
        )
        all_events = pd.concat([events, urine, weights.loc[:, EVENTS]], ignore_index=True)
        cont_raw, cat_oh = extract_raw_static(features.loc[cohort.index])
        outputs.append((mode, cohort, all_events, cont_raw, cat_oh))
    return outputs
