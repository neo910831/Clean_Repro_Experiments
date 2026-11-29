"""Clean P22 Ablation: Remove eICU Demo SHIFT from selection and compare
identical native-NaN xgb3 with original 435 features vs +140 temporal features.

Strict protocol:
- Zero eICU Demo missingness rates used in A/B validation or model selection.
- Rounds (300 vs 650) selected strictly by A/B 3-fold clean mean AP (seed 42).
- Final models trained on full A+B (8,000 stays) across 5 seeds (42..46),
  reporting both seed 42 (matching historical P22), 5-seed mean +/- SD, and
  5-seed probability ensemble.
- Frozen evaluation on Set C (clean, gcs_full, six_full) and eICU Demo
  (hourly/native, urine-mapped) with paired bootstrap 95% CIs.
- Completely isolated under P22_clean_ablation/; never modifies ML/ or R1/.
"""
import json
import sys
import tarfile
import time
from pathlib import Path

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
ARTIFACTS = HERE / 'artifacts'
RESULTS = HERE / 'results'

sys.path.insert(0, str(TEAM / 'ML/src'))
from prepare import UNITS, extract_record, sha
from eicu_demo_features import (
    build_features, STAY, windowed, normalize as text_normalize,
    numeric_events, chart_events, merge_minutes, INPUT_TABLES,
)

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


def time_summary(records, index, *, end_minute=2880):
    """Exact P22 hourly-median time-window summary (20 channels x 7 stats = 140 cols)."""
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
    """Exact P21/P22 native-NaN matrix with fixed Gender/ICUType one-hot preserving NaN."""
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


def make_xgb3(rounds, seed):
    """Exact P21/P22 xgb3 estimator."""
    return xgboost.XGBClassifier(
        n_estimators=rounds, learning_rate=0.035, subsample=0.9, colsample_bytree=0.8,
        max_depth=3, min_child_weight=1, reg_lambda=3,
        tree_method='hist', device='cpu', n_jobs=4, random_state=seed,
    )


def predict_rounds(model, mat, rounds):
    return np.asarray(model.predict_proba(mat, iteration_range=(0, rounds))[:, 1], dtype=np.float64)


def mask_full_channels(frame, temporal, channels):
    """Full-channel masking matching team P9/P22 rules (summary + temporal synchronized)."""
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


def paired_bootstrap(y, a, b, clean_a, clean_b, groups=None, count=2000, seed=2026112922):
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
    # Apply P23 explicit urine mL alignment (545 stays) + synchronized urine temporal features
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
    # Recompute Urine summary stats exactly as in evaluate_eicu_urine_mapping
    from evaluate_eicu_urine_mapping import urine_values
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


def main():
    t0 = time.perf_counter()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    # 1. Load A/B ONLY for development & round selection (zero Set C / eICU access)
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
    print(f'Loaded A/B: {x_ab.shape[0]} stays, {y_ab.sum()} deaths, raw={len(raw_cols)}, temporal={len(temp_cols)}', flush=True)

    # 2. Pure A/B 3-fold CV (clean AP ONLY — ZERO eICU SHIFT!)
    cv_rows = []
    ab_oof = {f'{tag}_{r}': np.full(len(y_ab), np.nan) for tag in ('original', 'temporal') for r in ROUNDS}
    ab_gcs_oof = {f'{tag}_{r}': np.full(len(y_ab), np.nan) for tag in ('original', 'temporal') for r in ROUNDS}

    for fold in (0, 1, 2):
        tr = (folds != fold)
        va = ~tr
        va_orig_gcs, va_temp_gcs = mask_full_channels(x_ab.loc[va], temp_ab.loc[va], ('GCS',))
        for tag in ('original', 'temporal'):
            tr_df = x_ab.loc[tr] if tag == 'original' else x_ab.loc[tr].join(temp_ab.loc[tr])
            va_df = x_ab.loc[va] if tag == 'original' else x_ab.loc[va].join(temp_ab.loc[va])
            va_gcs_df = va_orig_gcs if tag == 'original' else va_orig_gcs.join(va_temp_gcs)
            model = make_xgb3(ROUNDS[-1], seed=42)
            model.fit(native_inputs(tr_df), y_ab[tr])
            va_mat = native_inputs(va_df)
            va_gcs_mat = native_inputs(va_gcs_df)
            for r in ROUNDS:
                p_clean = predict_rounds(model, va_mat, r)
                p_gcs = predict_rounds(model, va_gcs_mat, r)
                ab_oof[f'{tag}_{r}'][va] = p_clean
                ab_gcs_oof[f'{tag}_{r}'][va] = p_gcs
                m_clean = score_metrics(y_ab[va], p_clean)
                m_gcs = score_metrics(y_ab[va], p_gcs)
                cv_rows.append({
                    'feature_set': tag, 'rounds': r, 'fold': fold,
                    'clean_ap': m_clean['ap'], 'clean_auroc': m_clean['auroc'], 'clean_brier': m_clean['brier'],
                    'gcs_full_ap': m_gcs['ap'], 'gcs_full_auroc': m_gcs['auroc'],
                })

    cv_df = pd.DataFrame(cv_rows)
    cv_summary = []
    selected_rounds = {}
    for tag in ('original', 'temporal'):
        best_r, best_ap = None, -1.0
        for r in ROUNDS:
            sub = cv_df[(cv_df.feature_set == tag) & (cv_df.rounds == r)]
            mean_ap = float(sub.clean_ap.mean())
            pooled_ap = float(average_precision_score(y_ab, ab_oof[f'{tag}_{r}']))
            mean_gcs_ap = float(sub.gcs_full_ap.mean())
            cv_summary.append({
                'feature_set': tag, 'rounds': r,
                'mean_fold_clean_ap': mean_ap, 'sd_fold_clean_ap': float(sub.clean_ap.std(ddof=1)),
                'pooled_oof_clean_ap': pooled_ap,
                'mean_fold_clean_auroc': float(sub.clean_auroc.mean()),
                'mean_fold_clean_brier': float(sub.clean_brier.mean()),
                'mean_fold_gcs_full_ap': mean_gcs_ap,
            })
            if mean_ap > best_ap:
                best_ap = mean_ap
                best_r = r
        selected_rounds[tag] = best_r

    cv_sum_df = pd.DataFrame(cv_summary)
    cv_df.to_csv(RESULTS / 'ab_cv_folds.csv', index=False)
    cv_sum_df.to_csv(RESULTS / 'ab_cv_summary.csv', index=False)
    print('\n=== Pure A/B 3-Fold CV (ZERO eICU SHIFT) ===')
    print(cv_sum_df.to_string(index=False))
    print('Selected rounds strictly by A/B clean 3-fold AP:', selected_rounds, flush=True)

    # 3. Freeze final models on full A+B across 5 seeds (42..46) for BOTH selected_rounds AND matched 650/300
    # Primary frozen models use strictly A/B clean-selected rounds; also store both 300 & 650 transparently.
    mat_ab = {
        'original': native_inputs(x_ab),
        'temporal': native_inputs(x_ab.join(temp_ab)),
    }
    models = {tag: {} for tag in ('original', 'temporal')}
    for tag in ('original', 'temporal'):
        for seed in SEEDS:
            m = make_xgb3(ROUNDS[-1], seed=seed)
            m.fit(mat_ab[tag], y_ab)
            models[tag][seed] = m
    print(f'Trained 5 seeds x 2 feature sets on full A+B (done in {time.perf_counter() - t0:.1f}s). Freezing before test.', flush=True)

    # 4. Frozen evaluation on Set C and eICU Demo
    x_c = pd.read_parquet(ORIGINAL / 'C_evaluation/features_C.parquet').loc[:, raw_cols]
    y_c_s = pd.read_csv(ORIGINAL / 'C_evaluation/labels_C.csv').set_index('RecordID').loc[x_c.index, 'In_hospital_death']
    y_c = y_c_s.to_numpy(dtype=int)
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

    # Evaluate primary (A/B clean-selected rounds) AND explicit fixed-650 / fixed-300 rows for full clarity
    configs = [
        ('original_selected', 'original', selected_rounds['original']),
        ('temporal_selected', 'temporal', selected_rounds['temporal']),
        ('original_300', 'original', 300),
        ('temporal_300', 'temporal', 300),
        ('original_650', 'original', 650),
        ('temporal_650', 'temporal', 650),
    ]
    # Deduplicate predictions by (tag, rounds)
    per_seed_rows = []
    summary_rows = []
    preds_store = {}  # (cohort, label) -> {'seed42': arr, 'ens': arr, 'seeds': [5, N]}

    for cname, (y_arr, grp, f_raw, f_temp) in all_cases.items():
        mats = {
            'original': native_inputs(f_raw),
            'temporal': native_inputs(f_raw.join(f_temp)),
        }
        seen_tr = set()
        for label, tag, r in configs:
            seed_ps = []
            for seed in SEEDS:
                p = predict_rounds(models[tag][seed], mats[tag], r)
                seed_ps.append(p)
                if (tag, r) not in seen_tr:
                    m = score_metrics(y_arr, p)
                    per_seed_rows.append({'feature_set': tag, 'rounds': r, 'seed': seed, 'cohort': cname, **m})
            seen_tr.add((tag, r))
            seed_ps = np.stack(seed_ps, axis=0)
            ens_p = seed_ps.mean(axis=0)
            m42 = score_metrics(y_arr, seed_ps[0])
            mens = score_metrics(y_arr, ens_p)
            aps = [score_metrics(y_arr, seed_ps[i])['ap'] for i in range(len(SEEDS))]
            aurocs = [score_metrics(y_arr, seed_ps[i])['auroc'] for i in range(len(SEEDS))]
            summary_rows.append({
                'label': label, 'feature_set': tag, 'rounds': r, 'cohort': cname,
                'seed42_ap': m42['ap'], 'seed42_auroc': m42['auroc'], 'seed42_brier': m42['brier'],
                'seed5_mean_ap': float(np.mean(aps)), 'seed5_sd_ap': float(np.std(aps, ddof=1)),
                'seed5_mean_auroc': float(np.mean(aurocs)), 'seed5_sd_auroc': float(np.std(aurocs, ddof=1)),
                'ens5_ap': mens['ap'], 'ens5_auroc': mens['auroc'], 'ens5_brier': mens['brier'],
            })
            preds_store[(cname, label)] = {'seed42': seed_ps[0], 'ens': ens_p}

    # 5. Paired bootstrap comparisons against XGB_Full (from R1_baseline/artifacts) & between temporal vs original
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
            ('selected_seed42', 'original_selected', 'seed42', 'XGB_Full', None),
            ('selected_seed42', 'temporal_selected', 'seed42', 'original_selected', 'seed42'),
            ('selected_seed42', 'temporal_selected', 'seed42', 'XGB_Full', None),
            ('selected_ens5', 'original_selected', 'ens', 'XGB_Full', None),
            ('selected_ens5', 'temporal_selected', 'ens', 'original_selected', 'ens'),
            ('selected_ens5', 'temporal_selected', 'ens', 'XGB_Full', None),
            ('matched650_seed42', 'original_650', 'seed42', 'XGB_Full', None),
            ('matched650_seed42', 'temporal_650', 'seed42', 'original_650', 'seed42'),
            ('matched650_seed42', 'temporal_650', 'seed42', 'XGB_Full', None),
            ('matched300_seed42', 'original_300', 'seed42', 'XGB_Full', None),
            ('matched300_seed42', 'temporal_300', 'seed42', 'original_300', 'seed42'),
            ('matched300_seed42', 'temporal_300', 'seed42', 'XGB_Full', None),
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
        'selection_rule': 'Maximum A/B 3-fold clean mean AP (ZERO eICU SHIFT)',
        'selected_rounds': selected_rounds,
        'xgboost_version': xgboost.__version__,
        'seeds': list(SEEDS),
        'elapsed_seconds': time.perf_counter() - t0,
    }, indent=2) + '\n', encoding='utf-8')

    print('\n=== Set C & eICU Demo Test Summary (Primary A/B-Selected + Matched 300/650) ===')
    print(sum_df[['label', 'rounds', 'cohort', 'seed42_ap', 'seed42_auroc', 'seed5_mean_ap', 'seed5_sd_ap', 'ens5_ap']].to_string(index=False))
    print('\n=== Key Paired Bootstrap 95% CIs (selected_seed42 & matched650_seed42) ===')
    show = boot_df[boot_df.group.isin(['selected_seed42', 'selected_ens5', 'matched650_seed42'])]
    print(show[['cohort', 'comparison', 'delta_ap', 'delta_ap_low', 'delta_ap_high']].to_string(index=False))
    print(f'\nDone in {time.perf_counter() - t0:.1f}s.')


if __name__ == '__main__':
    main()
