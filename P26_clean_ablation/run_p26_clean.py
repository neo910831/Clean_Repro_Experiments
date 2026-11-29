"""Clean P26 Ablation: Remove ALL eICU SHIFT / mapped_shift contamination from
GCS-routed specialists, compare blind_xgb vs blind_lgb symmetrically (both aug=none),
and evaluate both original (435 cols) and temporal (575 cols) tracks across 5 seeds.

Strict protocol:
- ZERO eICU Demo missingness statistics (no shift(), no mapped_shift()) anywhere in
  training augmentation or A/B validation selection.
- Symmetric GCS-blind specialists: both blind_xgb (xgb3) and blind_lgb (lgb15) are
  trained with ONLY full GCS masking (aug='none') on P12 A/B.
- Pure A/B 3-fold CV selection (seed 42):
  * Primary model rounds (300 vs 650) selected strictly by A/B 3-fold clean AP.
  * Fallback specialist (blind_xgb vs blind_lgb, 300 vs 650) and routing weight
    (0.5 vs 1.0 when GCS__count == 0) selected strictly on pure A/B (clean AP guard
    >= primary - 0.005, maximize pure A/B gcs_full AP, tie-break by clean AP).
    Also checks 0.5*clean + 0.5*gcs_full for transparency.
- Final models frozen on full A+B (8,000 stays) across 5 seeds (42..46), evaluating
  both original (A/B-selected 300 and matched-capacity 650) and temporal (A/B-selected 650)
  with their A/B-selected clean specialists (plus explicit blind_xgb vs blind_lgb rows).
- Frozen evaluation on Set C (clean, gcs_full, six_full) and eICU Demo
  (hourly/native, P23 urine-mapped) with paired bootstrap 95% CIs.
- Completely isolated under P26_clean_ablation/; never modifies ML/, R1/, SMART/, or P22/.
"""
import json
import sys
import tarfile
import time
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import xgboost
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve, auc

HERE = Path(__file__).resolve().parent
TEAM = next(p for p in HERE.parents if (p / 'ML').is_dir())
WORKSPACE = TEAM.parent
ORIGINAL = WORKSPACE / 'ML/artifacts'
P12 = WORKSPACE / 'data/predicting-mortality-of-icu-patients-the-physionet-computing-in-cardiology-challenge-2012-1.0.0'
DEMO = WORKSPACE / 'data/eicu-crd-demo-2.0.1'
R1_ART = TEAM / 'R1_baseline/artifacts'
RESULTS = HERE / 'results'

sys.path.insert(0, str(TEAM / 'ML/src'))
from prepare import extract_record
from eicu_demo_features import (
    build_features, STAY, windowed, normalize as text_normalize,
    numeric_events, chart_events, merge_minutes,
)
from evaluate_eicu_urine_mapping import urine_values

GROUPS = (
    'GCS', 'Urine', 'BUN', 'Creatinine', 'Lactate', 'Bilirubin', 'HCO3', 'pH',
    'HR', 'RespRate', 'Temp', 'SysABP', 'NISysABP', 'MAP', 'NIMAP',
    'FiO2', 'SaO2', 'PaO2', 'WBC', 'Platelets',
)
STATS = ('early_mean', 'late_mean', 'late_min', 'late_max', 'late_minus_early', 'hours_since_last', 'covered_hours')
CATEGORIES = {'static_Gender': (0, 1), 'static_ICUType': (1, 2, 3, 4)}
ROUNDS = (300, 650)
SEEDS = (42, 43, 44, 45, 46)
SIX = ('GCS', 'Lactate', 'MAP', 'Mg', 'Urine', 'MechVent')
ID, MINUTE, VALUE = 'RecordID', 'elapsed_minute', 'clean_value'
TOLERANCE = 0.005


def time_summary(records, index, *, end_minute=2880):
    end_hour = end_minute // 60
    rows = records.loc[
        records['variable'].isin(GROUPS) & records[MINUTE].between(0, end_minute) & records[VALUE].notna(),
        [ID, 'variable', MINUTE, VALUE],
    ]
    hours = rows.assign(hour=(rows[MINUTE] // 60).clip(upper=end_hour - 1)).groupby(
        [ID, 'variable', 'hour'], sort=False, observed=True,
    )[VALUE].median().rename('value').reset_index()
    early = hours.loc[hours.hour.lt(end_hour // 4)].groupby([ID, 'variable'], sort=False, observed=True).value.mean()
    late = hours.loc[hours.hour.ge(3 * end_hour // 4)].groupby([ID, 'variable'], sort=False, observed=True).value
    full = hours.groupby([ID, 'variable'], sort=False, observed=True)
    age = (end_minute - rows.groupby([ID, 'variable'], sort=False, observed=True)[MINUTE].max()) / 60
    measures = {
        'early_mean': early, 'late_mean': late.mean(), 'late_min': late.min(), 'late_max': late.max(),
        'hours_since_last': age, 'covered_hours': full.size(),
    }
    matrices = {name: s.unstack('variable').reindex(index=index, columns=GROUPS) for name, s in measures.items()}
    matrices['late_minus_early'] = matrices['late_mean'] - matrices['early_mean']
    matrices['covered_hours'] = matrices['covered_hours'].fillna(0)
    return pd.DataFrame(
        {f'temporal_{group}__{stat}': matrices[stat][group] for group in GROUPS for stat in STATS},
        index=index,
    )


def native_inputs(frame):
    columns = [k for k in frame.columns if k not in CATEGORIES]
    values = frame.loc[:, columns].to_numpy(dtype=np.float32)
    pieces = [values]
    for key, codes in CATEGORIES.items():
        raw = frame[key].to_numpy(dtype=np.float32)
        pieces.append(np.where(np.isnan(raw[:, None]), np.nan, raw[:, None] == codes).astype(np.float32))
    mat = np.ascontiguousarray(np.column_stack(pieces), dtype=np.float32)
    if np.isinf(mat).any():
        raise ValueError('Infinite value in native_inputs')
    return mat


def make_estimator(alg, rounds, seed):
    """Exact P21/P26 xgb3 and lgb15 estimators (symmetric, CPU, deterministic seed)."""
    if alg == 'xgb3':
        return xgboost.XGBClassifier(
            n_estimators=rounds, learning_rate=0.035, subsample=0.9, colsample_bytree=0.8,
            max_depth=3, min_child_weight=1, reg_lambda=3,
            tree_method='hist', device='cpu', n_jobs=4, random_state=seed,
        )
    if alg == 'lgb15':
        return lightgbm.LGBMClassifier(
            n_estimators=rounds, learning_rate=0.035, subsample=0.9, subsample_freq=1,
            colsample_bytree=0.8, num_leaves=15, min_child_samples=35, reg_lambda=2,
            verbosity=-1, deterministic=True, force_col_wise=True,
            device_type='cpu', n_jobs=4, random_state=seed,
        )
    raise ValueError(f'Unknown algorithm: {alg}')


def predict_rounds(alg, model, mat, rounds):
    if alg == 'xgb3':
        return np.asarray(model.predict_proba(mat, iteration_range=(0, rounds))[:, 1], dtype=np.float64)
    if alg == 'lgb15':
        return np.asarray(model.predict_proba(mat, num_iteration=rounds)[:, 1], dtype=np.float64)
    raise ValueError(f'Unknown algorithm: {alg}')


def mask_full_channels(frame, temporal, channels):
    f = frame.copy()
    t = temporal.copy() if temporal is not None else None
    for ch in channels:
        for col in [c for c in f.columns if c.startswith(f'{ch}__')]:
            stat = col.split('__', 1)[1]
            if stat == 'count':
                f[col] = 0
            elif stat == 'missing':
                f[col] = 1
            elif stat in ('std_defined', 'slope_defined'):
                f[col] = 0
            else:
                f[col] = np.nan
        if t is not None and ch in GROUPS:
            for stat in STATS:
                col = f'temporal_{ch}__{stat}'
                t[col] = 0.0 if stat == 'covered_hours' else np.nan
    return f, t


def route_scores(primary_p, fallback_p, is_gcs_absent, weight):
    if weight == 0.0:
        return primary_p.copy()
    return np.where(is_gcs_absent, (1.0 - weight) * primary_p + weight * fallback_p, primary_p)


def score_metrics(y, p):
    prec, rec, _ = precision_recall_curve(y, p)
    return {
        'ap': float(average_precision_score(y, p)),
        'auroc': float(roc_auc_score(y, p)),
        'brier': float(brier_score_loss(y, p)),
        'auprc_trapezoid': float(auc(rec, prec)),
    }


def fast_ap(y, p):
    order = np.argsort(-p, kind='stable')
    truth, score = y[order], p[order]
    end = np.r_[score[:-1] != score[1:], True]
    tp = truth.cumsum()[end]
    return float(np.dot(np.diff(np.r_[0, tp]), tp / (np.flatnonzero(end) + 1)) / truth.sum())


def paired_bootstrap(y, a, b, clean_a, clean_b, groups=None, count=2000, seed=2026112926):
    units = (
        list(pd.Series(np.arange(len(y))).groupby(np.asarray(groups), sort=False).apply(np.array))
        if groups is not None else None
    )
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(count):
        rows = (
            np.concatenate([units[i] for i in rng.integers(len(units), size=len(units))])
            if units is not None else rng.integers(len(y), size=len(y))
        )
        truth = y[rows]
        if len(np.unique(truth)) != 2:
            continue
        d = fast_ap(truth, a[rows]) - fast_ap(truth, b[rows])
        cd = fast_ap(truth, clean_a[rows]) - fast_ap(truth, clean_b[rows])
        draws.append([d, d - cd])
    draws = np.asarray(draws)
    point = fast_ap(y, a) - fast_ap(y, b)
    cpoint = fast_ap(y, clean_a) - fast_ap(y, clean_b)
    return {
        'delta_ap': point,
        'delta_ap_low': float(np.quantile(draws[:, 0], 0.025)),
        'delta_ap_high': float(np.quantile(draws[:, 0], 0.975)),
        'delta_change_from_clean': point - cpoint,
        'delta_change_low': float(np.quantile(draws[:, 1], 0.025)),
        'delta_change_high': float(np.quantile(draws[:, 1], 0.975)),
        'bootstrap_n': len(draws),
        'sampling_unit': 'uniquepid' if groups is not None else 'stay',
    }


def load_set_c_temporal(stays):
    archive_path = P12 / 'set-c.tar.gz'
    accepted = []
    seen = set()
    with tarfile.open(archive_path, 'r:gz') as archive:
        for member in archive:
            stem = Path(member.name).stem
            if not member.isfile() or not stem.isdigit():
                continue
            rid = int(stem)
            seen.add(rid)
            _, records, _ = extract_record(archive.extractfile(member).read(), rid)
            accepted.extend(
                (r_id, minute, var, val) for r_id, minute, var, _, val, flag, _ in records
                if var in GROUPS and flag == 'valid'
            )
    if seen != set(stays):
        raise ValueError('Set C archive IDs differ from labels')
    return time_summary(pd.DataFrame(accepted, columns=[ID, MINUTE, 'variable', VALUE]), stays)


def load_demo_with_urine_and_temporal(raw_cols, temp_cols):
    def ext(events, index):
        return time_summary(events.rename(columns={STAY: ID, 'minute': MINUTE, 'value': VALUE}), index)

    cohort, frames, _, _ = build_features(DEMO, feature_extension=ext)
    if len(cohort) != 782 or int(cohort.y.sum()) != 91 or cohort.uniquepid.nunique() != 719:
        raise ValueError('Demo cohort mismatch')
    frame_io, _ = windowed(
        DEMO, 'intakeOutput', cohort.index, 'intakeoutputoffset',
        ('cellpath', 'celllabel', 'cellvaluenumeric'), 'intakeoutputentryoffset',
    )
    select = (
        text_normalize(frame_io.cellpath).eq('flowsheet|flowsheet cell labels|i&o|output (ml)|urine')
        & text_normalize(frame_io.celllabel).eq('urine')
    )
    u_events = merge_minutes(numeric_events(chart_events(frame_io, select, 'Urine', 'cellvaluenumeric')))
    if u_events[STAY].nunique() != 545:
        raise ValueError('Demo urine coverage mismatch')
    u_vals = urine_values(cohort.index, u_events)
    u_temp = time_summary(u_events.rename(columns={STAY: ID, 'minute': MINUTE, 'value': VALUE}), cohort.index)
    u_temp = u_temp.filter(like='temporal_Urine__')

    out = {}
    for mode in ('hourly', 'native'):
        f = frames[mode].copy()
        f.loc[:, u_vals.columns] = u_vals
        f.loc[:, u_temp.columns] = u_temp
        out[mode] = (f.loc[:, raw_cols], f.loc[:, temp_cols])
    return cohort, out


def fold_mean_ap(y, folds, p):
    return float(np.mean([average_precision_score(y[folds == f], p[folds == f]) for f in (0, 1, 2)]))


def fold_sd_ap(y, folds, p):
    return float(np.std([average_precision_score(y[folds == f], p[folds == f]) for f in (0, 1, 2)], ddof=1))


def fold_mean_auroc(y, folds, p):
    return float(np.mean([roc_auc_score(y[folds == f], p[folds == f]) for f in (0, 1, 2)]))


def main():
    t0 = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)

    # 1. Load A/B ONLY for development & selection (ZERO Set C / eICU access)
    x_ab = pd.read_parquet(ORIGINAL / 'features_AB.parquet')
    y_ab_df = pd.read_csv(ORIGINAL / 'labels_AB.csv').set_index('RecordID').loc[x_ab.index]
    folds_df = pd.read_csv(ORIGINAL / 'folds3.csv').set_index('RecordID').loc[x_ab.index]
    y_ab = y_ab_df['In_hospital_death'].to_numpy(dtype=int)
    folds = folds_df['fold3'].to_numpy(dtype=int)
    raw_cols = x_ab.columns.tolist()

    obs_ab = pd.read_parquet(ORIGINAL / 'observations_AB.parquet', columns=[ID, MINUTE, VALUE, 'variable', 'quality_flag'])
    temp_ab = time_summary(obs_ab.loc[obs_ab.quality_flag.eq('valid')], x_ab.index)
    temp_cols = temp_ab.columns.tolist()
    assert temp_ab.shape == (8000, 140) and temp_ab.index.equals(x_ab.index)
    ab_gcs_absent = x_ab['GCS__count'].eq(0).to_numpy()
    print(f'Loaded A/B: {len(y_ab)} stays, {y_ab.sum()} deaths, GCS==0: {ab_gcs_absent.sum()} ({ab_gcs_absent.mean()*100:.2f}%)', flush=True)

    # 2. Pure A/B 3-fold CV (ZERO eICU SHIFT / mapped_shift!)
    # Fit primary (xgb3) and symmetric GCS-blind specialists (blind_xgb, blind_lgb; BOTH aug='none')
    x_ab_blind, temp_ab_blind = mask_full_channels(x_ab, temp_ab, ('GCS',))

    oof = {}
    for track in ('original', 'temporal'):
        for role in ('primary_xgb', 'blind_xgb', 'blind_lgb'):
            for r in ROUNDS:
                for view in ('clean', 'gcs_full'):
                    oof[(track, role, r, view)] = np.full(len(y_ab), np.nan)

    for fold in (0, 1, 2):
        tr = (folds != fold)
        va = ~tr
        for track in ('original', 'temporal'):
            tr_clean = x_ab.loc[tr] if track == 'original' else x_ab.loc[tr].join(temp_ab.loc[tr])
            va_clean = x_ab.loc[va] if track == 'original' else x_ab.loc[va].join(temp_ab.loc[va])
            tr_blind = x_ab_blind.loc[tr] if track == 'original' else x_ab_blind.loc[tr].join(temp_ab_blind.loc[tr])
            va_blind = x_ab_blind.loc[va] if track == 'original' else x_ab_blind.loc[va].join(temp_ab_blind.loc[va])

            tr_clean_m = native_inputs(tr_clean)
            va_clean_m = native_inputs(va_clean)
            tr_blind_m = native_inputs(tr_blind)
            va_blind_m = native_inputs(va_blind)

            specs = [
                ('primary_xgb', 'xgb3', tr_clean_m),
                ('blind_xgb', 'xgb3', tr_blind_m),
                ('blind_lgb', 'lgb15', tr_blind_m),
            ]
            for role, alg, tr_m in specs:
                m = make_estimator(alg, ROUNDS[-1], seed=42)
                m.fit(tr_m, y_ab[tr])
                for r in ROUNDS:
                    oof[(track, role, r, 'clean')][va] = predict_rounds(alg, m, va_clean_m, r)
                    oof[(track, role, r, 'gcs_full')][va] = predict_rounds(alg, m, va_blind_m, r)
        print(f'Finished A/B fold {fold} ({time.perf_counter() - t0:.1f}s)', flush=True)

    # Summarize individual A/B 3-fold components
    comp_rows = []
    selected_primary_rounds = {}
    for track in ('original', 'temporal'):
        best_r, best_ap = None, -1.0
        for role in ('primary_xgb', 'blind_xgb', 'blind_lgb'):
            for r in ROUNDS:
                p_cln = oof[(track, role, r, 'clean')]
                p_gcs = oof[(track, role, r, 'gcs_full')]
                cln_ap = fold_mean_ap(y_ab, folds, p_cln)
                gcs_ap = fold_mean_ap(y_ab, folds, p_gcs)
                comp_rows.append({
                    'track': track, 'role': role, 'rounds': r,
                    'ab_clean_ap': cln_ap, 'ab_clean_sd': fold_sd_ap(y_ab, folds, p_cln),
                    'ab_clean_oof_ap': float(average_precision_score(y_ab, p_cln)),
                    'ab_clean_auroc': fold_mean_auroc(y_ab, folds, p_cln),
                    'ab_gcs_full_ap': gcs_ap, 'ab_gcs_full_sd': fold_sd_ap(y_ab, folds, p_gcs),
                    'ab_gcs_full_oof_ap': float(average_precision_score(y_ab, p_gcs)),
                    'ab_gcs_full_auroc': fold_mean_auroc(y_ab, folds, p_gcs),
                })
                if role == 'primary_xgb' and cln_ap > best_ap:
                    best_ap, best_r = cln_ap, r
        selected_primary_rounds[track] = best_r

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(RESULTS / 'ab_components_cv.csv', index=False)
    print('\n=== Pure A/B 3-Fold CV: Individual Components (ZERO eICU SHIFT) ===')
    print(comp_df[['track', 'role', 'rounds', 'ab_clean_ap', 'ab_clean_auroc', 'ab_gcs_full_ap', 'ab_gcs_full_auroc']].to_string(index=False))

    # Evaluate routing candidates strictly on pure A/B (clean + gcs_full ONLY!)
    route_rows = []
    selected_routes = {}
    # Check routing for primary tracks: original_selected (300), original_650 (matched), temporal_selected (650)
    primary_specs = [
        ('original_selected', 'original', selected_primary_rounds['original']),
        ('original_650', 'original', 650),
        ('temporal_selected', 'temporal', selected_primary_rounds['temporal']),
    ]
    all_absent = np.ones(len(y_ab), dtype=bool)
    for p_label, track, p_rounds in primary_specs:
        p_cln = oof[(track, 'primary_xgb', p_rounds, 'clean')]
        p_gcs = oof[(track, 'primary_xgb', p_rounds, 'gcs_full')]
        base_cln_ap = fold_mean_ap(y_ab, folds, p_cln)
        base_gcs_ap = fold_mean_ap(y_ab, folds, p_gcs)
        candidates = []
        # Include unrouted baseline
        row0 = {
            'primary_label': p_label, 'track': track, 'primary_rounds': p_rounds,
            'specialist': 'none', 'specialist_rounds': 0, 'weight': 0.0,
            'ab_clean_ap': base_cln_ap, 'ab_gcs_full_ap': base_gcs_ap,
            'ab_avg_50_50': 0.5 * base_cln_ap + 0.5 * base_gcs_ap,
            'passes_clean_guard': True,
        }
        route_rows.append(row0)
        candidates.append(row0)

        for spec_role in ('blind_xgb', 'blind_lgb'):
            for spec_r in ROUNDS:
                s_cln = oof[(track, spec_role, spec_r, 'clean')]
                s_gcs = oof[(track, spec_role, spec_r, 'gcs_full')]
                for w in (0.5, 1.0):
                    r_cln = route_scores(p_cln, s_cln, ab_gcs_absent, w)
                    r_gcs = route_scores(p_gcs, s_gcs, all_absent, w)
                    c_ap = fold_mean_ap(y_ab, folds, r_cln)
                    g_ap = fold_mean_ap(y_ab, folds, r_gcs)
                    row = {
                        'primary_label': p_label, 'track': track, 'primary_rounds': p_rounds,
                        'specialist': spec_role, 'specialist_rounds': spec_r, 'weight': w,
                        'ab_clean_ap': c_ap, 'ab_gcs_full_ap': g_ap,
                        'ab_avg_50_50': 0.5 * c_ap + 0.5 * g_ap,
                        'passes_clean_guard': bool(c_ap >= base_cln_ap - TOLERANCE),
                    }
                    route_rows.append(row)
                    candidates.append(row)

        elig = [c for c in candidates if c['passes_clean_guard']]
        best_by_gcs = max(elig, key=lambda c: (c['ab_gcs_full_ap'], c['ab_clean_ap']))
        best_by_5050 = max(elig, key=lambda c: (c['ab_avg_50_50'], c['ab_clean_ap']))
        selected_routes[p_label] = {
            'by_gcs_full': best_by_gcs,
            'by_50_50': best_by_5050,
            'same_winner': (
                best_by_gcs['specialist'] == best_by_5050['specialist']
                and best_by_gcs['specialist_rounds'] == best_by_5050['specialist_rounds']
                and best_by_gcs['weight'] == best_by_5050['weight']
            ),
        }

    route_df = pd.DataFrame(route_rows)
    route_df.to_csv(RESULTS / 'ab_routing_candidates_cv.csv', index=False)
    print('\n=== Pure A/B Routing Selection Summary (ZERO eICU SHIFT) ===')
    for p_label, info in selected_routes.items():
        w = info['by_gcs_full']
        print(
            f"{p_label}: winner={w['specialist']}@{w['specialist_rounds']} (w={w['weight']}), "
            f"clean={w['ab_clean_ap']:.5f}, gcs_full={w['ab_gcs_full_ap']:.5f}, same_under_50_50={info['same_winner']}"
        )

    # 3. Freeze final models on full A+B across 5 seeds (42..46)
    ab_mats = {
        ('original', False): native_inputs(x_ab),
        ('original', True): native_inputs(x_ab_blind),
        ('temporal', False): native_inputs(x_ab.join(temp_ab)),
        ('temporal', True): native_inputs(x_ab_blind.join(temp_ab_blind)),
    }
    models = {}  # (track, role, seed) -> fitted estimator (650 rounds)
    for track in ('original', 'temporal'):
        for role, alg, blind in [('primary_xgb', 'xgb3', False), ('blind_xgb', 'xgb3', True), ('blind_lgb', 'lgb15', True)]:
            for seed in SEEDS:
                m = make_estimator(alg, ROUNDS[-1], seed=seed)
                m.fit(ab_mats[(track, blind)], y_ab)
                models[(track, role, seed)] = m
    print(f'Trained all 30 full-A/B models across 5 seeds ({time.perf_counter() - t0:.1f}s). Freezing before test.', flush=True)

    # 4. Frozen evaluation on Set C and eICU Demo
    x_c = pd.read_parquet(ORIGINAL / 'C_evaluation/features_C.parquet').loc[:, raw_cols]
    y_c = pd.read_csv(ORIGINAL / 'C_evaluation/labels_C.csv').set_index('RecordID').loc[x_c.index, 'In_hospital_death'].to_numpy(dtype=int)
    assert set(x_c.index).isdisjoint(set(x_ab.index)) and len(y_c) == 4000 and y_c.sum() == 585
    temp_c = load_set_c_temporal(x_c.index)

    c_cases = {
        'clean': (x_c, temp_c),
        'gcs_full': mask_full_channels(x_c, temp_c, ('GCS',)),
        'six_full': mask_full_channels(x_c, temp_c, SIX),
    }

    demo_cohort, demo_cases = load_demo_with_urine_and_temporal(raw_cols, temp_cols)
    y_demo = demo_cohort.y.to_numpy(dtype=int)
    demo_groups = demo_cohort.uniquepid.to_numpy()

    all_cases = {
        **{k: (y_c, None, v[0], v[1]) for k, v in c_cases.items()},
        'eicu_hourly': (y_demo, demo_groups, demo_cases['hourly'][0], demo_cases['hourly'][1]),
        'eicu_native': (y_demo, demo_groups, demo_cases['native'][0], demo_cases['native'][1]),
    }

    # Precompute raw component predictions per cohort & seed
    # Build final evaluation configs:
    # - Unrouted baselines: original_300, original_650, temporal_650
    # - A/B-selected clean routed models for each primary track
    # - Symmetric comparison: both blind_xgb and blind_lgb at 650 (w=1.0) on original_650 and temporal_650
    eval_configs = [
        # Unrouted baselines
        ('unrouted_original_300', 'original', 300, 'none', 0, 0.0),
        ('unrouted_original_650', 'original', 650, 'none', 0, 0.0),
        ('unrouted_temporal_650', 'temporal', 650, 'none', 0, 0.0),
    ]
    # Add A/B-selected clean routed configs
    for p_label, track, p_rounds in primary_specs:
        w = selected_routes[p_label]['by_gcs_full']
        eval_configs.append((
            f'clean_p26_{p_label}', track, p_rounds,
            w['specialist'], w['specialist_rounds'], w['weight'],
        ))
    # Add explicit symmetric blind_xgb vs blind_lgb @ 650 (w=1.0) for full transparency
    for track, p_r in [('original', 300), ('original', 650), ('temporal', 650)]:
        for spec_role in ('blind_xgb', 'blind_lgb'):
            eval_configs.append((
                f'route_{track}_{p_r}_to_{spec_role}_650', track, p_r, spec_role, 650, 1.0
            ))

    per_seed_rows = []
    summary_rows = []
    preds_store = {}

    for cname, (y_arr, grp, f_raw, f_temp) in all_cases.items():
        gcs_absent = f_raw['GCS__count'].eq(0).to_numpy()
        mats = {
            'original': native_inputs(f_raw),
            'temporal': native_inputs(f_raw.join(f_temp)),
        }
        # Cache component predictions: (track, role, r, seed) -> array
        comp_cache = {}
        def get_comp(track, role, r, seed):
            key = (track, role, r, seed)
            if key not in comp_cache:
                alg = 'lgb15' if role == 'blind_lgb' else 'xgb3'
                comp_cache[key] = predict_rounds(alg, models[(track, role, seed)], mats[track], r)
            return comp_cache[key]

        for label, track, p_r, spec_role, spec_r, weight in eval_configs:
            seed_ps = []
            for seed in SEEDS:
                p_main = get_comp(track, 'primary_xgb', p_r, seed)
                if spec_role == 'none' or weight == 0.0:
                    p = p_main
                else:
                    p_spec = get_comp(track, spec_role, spec_r, seed)
                    p = route_scores(p_main, p_spec, gcs_absent, weight)
                seed_ps.append(p)
                m = score_metrics(y_arr, p)
                per_seed_rows.append({
                    'label': label, 'track': track, 'primary_rounds': p_r,
                    'specialist': spec_role, 'specialist_rounds': spec_r, 'weight': weight,
                    'seed': seed, 'cohort': cname, 'gcs_absent_n': int(gcs_absent.sum()), **m,
                })
            seed_ps = np.stack(seed_ps, axis=0)
            ens_p = seed_ps.mean(axis=0)
            m42 = score_metrics(y_arr, seed_ps[0])
            mens = score_metrics(y_arr, ens_p)
            aps = [score_metrics(y_arr, seed_ps[i])['ap'] for i in range(len(SEEDS))]
            aurocs = [score_metrics(y_arr, seed_ps[i])['auroc'] for i in range(len(SEEDS))]
            summary_rows.append({
                'label': label, 'track': track, 'primary_rounds': p_r,
                'specialist': spec_role, 'specialist_rounds': spec_r, 'weight': weight,
                'cohort': cname, 'gcs_absent_n': int(gcs_absent.sum()),
                'seed42_ap': m42['ap'], 'seed42_auroc': m42['auroc'], 'seed42_brier': m42['brier'],
                'seed5_mean_ap': float(np.mean(aps)), 'seed5_sd_ap': float(np.std(aps, ddof=1)),
                'seed5_mean_auroc': float(np.mean(aurocs)), 'seed5_sd_auroc': float(np.std(aurocs, ddof=1)),
                'ens5_ap': mens['ap'], 'ens5_auroc': mens['auroc'], 'ens5_brier': mens['brier'],
            })
            preds_store[(cname, label)] = {'seed42': seed_ps[0], 'ens': ens_p}

    # 5. Paired bootstrap 95% CIs
    ref_preds = {}
    for cname in all_cases:
        df = pd.read_csv(R1_ART / f'predictions_{cname}.csv', float_precision='round_trip')
        if 'patientunitstayid' in df.columns and 'RecordID' not in df.columns:
            df = df.rename(columns={'patientunitstayid': 'RecordID'})
        expected_ids = demo_cohort.index.to_numpy() if cname.startswith('eicu_') else x_c.index.to_numpy()
        np.testing.assert_array_equal(df.RecordID.to_numpy(), expected_ids)
        ref_preds[cname] = df['XGB_Full'].to_numpy(dtype=np.float64)

    boot_rows = []
    for cname, (y_arr, grp, _, _) in all_cases.items():
        external = cname.startswith('eicu_')
        n_boot = 1000 if external else 2000
        ref_cur = ref_preds[cname]
        ref_cln = ref_cur if external else ref_preds['clean']

        pairs = [
            # Routing net gain (routed minus unrouted, same track & capacity)
            ('routing_net_seed42', 'clean_p26_original_selected', 'seed42', 'unrouted_original_300', 'seed42'),
            ('routing_net_seed42', 'clean_p26_original_650', 'seed42', 'unrouted_original_650', 'seed42'),
            ('routing_net_seed42', 'clean_p26_temporal_selected', 'seed42', 'unrouted_temporal_650', 'seed42'),
            ('routing_net_ens5', 'clean_p26_original_selected', 'ens', 'unrouted_original_300', 'ens'),
            ('routing_net_ens5', 'clean_p26_original_650', 'ens', 'unrouted_original_650', 'ens'),
            ('routing_net_ens5', 'clean_p26_temporal_selected', 'ens', 'unrouted_temporal_650', 'ens'),
            # Temporal vs original AFTER clean routing
            ('track_diff_seed42', 'clean_p26_temporal_selected', 'seed42', 'clean_p26_original_650', 'seed42'),
            ('track_diff_seed42', 'clean_p26_temporal_selected', 'seed42', 'clean_p26_original_selected', 'seed42'),
            ('track_diff_ens5', 'clean_p26_temporal_selected', 'ens', 'clean_p26_original_650', 'ens'),
            ('track_diff_ens5', 'clean_p26_temporal_selected', 'ens', 'clean_p26_original_selected', 'ens'),
            # Total gain vs XGB_Full
            ('vs_xgb_full_seed42', 'clean_p26_original_selected', 'seed42', 'XGB_Full', None),
            ('vs_xgb_full_seed42', 'clean_p26_original_650', 'seed42', 'XGB_Full', None),
            ('vs_xgb_full_seed42', 'clean_p26_temporal_selected', 'seed42', 'XGB_Full', None),
            ('vs_xgb_full_ens5', 'clean_p26_original_650', 'ens', 'XGB_Full', None),
            ('vs_xgb_full_ens5', 'clean_p26_temporal_selected', 'ens', 'XGB_Full', None),
            # Specialist algorithm diff (blind_lgb minus blind_xgb on temporal_650 & original_650)
            ('spec_alg_seed42', 'route_temporal_650_to_blind_lgb_650', 'seed42', 'route_temporal_650_to_blind_xgb_650', 'seed42'),
            ('spec_alg_seed42', 'route_original_650_to_blind_lgb_650', 'seed42', 'route_original_650_to_blind_xgb_650', 'seed42'),
        ]
        for group_tag, cand_lbl, cand_mode, ctrl_lbl, ctrl_mode in pairs:
            a = preds_store[(cname, cand_lbl)][cand_mode]
            ca = a if external else preds_store[('clean', cand_lbl)][cand_mode]
            if ctrl_lbl == 'XGB_Full':
                b, cb = ref_cur, ref_cln
            else:
                b = preds_store[(cname, ctrl_lbl)][ctrl_mode]
                cb = b if external else preds_store[('clean', ctrl_lbl)][ctrl_mode]
            boot_rows.append({
                'cohort': cname, 'group': group_tag,
                'comparison': f'{cand_lbl}({cand_mode})_minus_{ctrl_lbl}' + (f'({ctrl_mode})' if ctrl_mode else ''),
                **paired_bootstrap(y_arr, a, b, ca, cb, groups=grp, count=n_boot),
            })

    sum_df = pd.DataFrame(summary_rows)
    boot_df = pd.DataFrame(boot_rows)
    pd.DataFrame(per_seed_rows).to_csv(RESULTS / 'test_metrics_per_seed.csv', index=False)
    sum_df.to_csv(RESULTS / 'test_metrics_summary.csv', index=False)
    boot_df.to_csv(RESULTS / 'paired_intervals.csv', index=False)
    (RESULTS / 'selection.json').write_text(json.dumps({
        'protocol': 'Clean P26 Ablation: ZERO eICU SHIFT / mapped_shift; symmetric aug=none GCS-blind specialists',
        'selected_primary_rounds': selected_primary_rounds,
        'selected_routes': selected_routes,
        'versions': {'xgboost': xgboost.__version__, 'lightgbm': lightgbm.__version__},
        'seeds': list(SEEDS),
        'elapsed_seconds': time.perf_counter() - t0,
    }, indent=2) + '\n', encoding='utf-8')

    print('\n=== Key Test Summary (Primary Clean P26 vs Unrouted Baselines) ===')
    key_labels = [
        'unrouted_original_300', 'clean_p26_original_selected',
        'unrouted_original_650', 'clean_p26_original_650',
        'unrouted_temporal_650', 'clean_p26_temporal_selected',
        'route_original_650_to_blind_xgb_650', 'route_original_650_to_blind_lgb_650',
        'route_temporal_650_to_blind_xgb_650', 'route_temporal_650_to_blind_lgb_650',
    ]
    sub = sum_df[sum_df.label.isin(key_labels)]
    print(sub[['label', 'cohort', 'seed42_ap', 'seed42_auroc', 'seed5_mean_ap', 'seed5_sd_ap', 'ens5_ap']].to_string(index=False))

    print('\n=== Key Paired Bootstrap 95% CIs ===')
    show = boot_df[boot_df.group.isin(['routing_net_seed42', 'track_diff_seed42', 'vs_xgb_full_seed42', 'spec_alg_seed42'])]
    print(show[['cohort', 'comparison', 'delta_ap', 'delta_ap_low', 'delta_ap_high']].to_string(index=False))
    print(f'\nDone in {time.perf_counter() - t0:.1f}s.')


if __name__ == '__main__':
    main()
