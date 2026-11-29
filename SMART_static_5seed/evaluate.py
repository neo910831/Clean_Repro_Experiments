"""Frozen 5-seed evaluation of SMART+Static on Set C (15 cases) and eICU Demo (2 cases).

Zero model fitting. Verifies every frozen checkpoint SHA-256 before and after inference.
Reports both 5-seed metric mean +/- sample SD AND 5-seed probability ensemble, plus
paired bootstrap 95% CIs against SMART_baseline (no-static), XGB_Full, and R1_XGBoost.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from common import ARTIFACTS, RESULTS, TEAM, SMART_BASE, SIX, SEEDS, sha, read_json, write_json
from data import (
    load_c_with_static, load_demo_with_static,
    normalize_dynamic, normalize_static,
    build_cube, masked_events, hour_masks,
)
from model import build_modules, load_checkpoint, predict_logits, compute_scores


def fast_ap(y, p):
    order = np.argsort(-p, kind='stable')
    truth, score = y[order], p[order]
    end = np.r_[score[:-1] != score[1:], True]
    tp = truth.cumsum()[end]
    return float(np.dot(np.diff(np.r_[0, tp]), tp / (np.flatnonzero(end) + 1)) / truth.sum())


def paired_bootstrap(y, candidate, control, clean_cand, clean_ctrl, groups=None, count=2000, seed=2026112862):
    candidate, control = np.atleast_2d(candidate), np.atleast_2d(control)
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
        delta = np.mean([fast_ap(truth, a[rows]) - fast_ap(truth, b[rows]) for a, b in zip(candidate, control, strict=True)])
        clean_delta = fast_ap(truth, clean_cand[rows]) - fast_ap(truth, clean_ctrl[rows])
        draws.append([delta, delta - clean_delta])
    draws = np.asarray(draws)
    point = float(np.mean([fast_ap(y, a) - fast_ap(y, b) for a, b in zip(candidate, control, strict=True)]))
    clean_point = fast_ap(y, clean_cand) - fast_ap(y, clean_ctrl)
    return {
        'delta_ap': point,
        'delta_ap_low': float(np.quantile(draws[:, 0], 0.025)),
        'delta_ap_high': float(np.quantile(draws[:, 0], 0.975)),
        'delta_change_from_clean': point - clean_point,
        'delta_change_low': float(np.quantile(draws[:, 1], 0.025)),
        'delta_change_high': float(np.quantile(draws[:, 1], 0.975)),
        'bootstrap_n': len(draws),
        'sampling_unit': 'uniquepid' if groups is not None else 'stay',
    }


def evaluate(device):
    frozen_path = ARTIFACTS / 'frozen_5seed.json'
    frozen = read_json(frozen_path)
    if frozen.get('test_data_access_for_training') is not False:
        raise ValueError('Invalid training freeze')
    config = frozen['config']

    # Verify all 10 checkpoints (5 seeds x full/scratch) before loading
    before_hashes = {}
    loaded = {}
    for seed in SEEDS:
        srec = frozen['seeds'][str(seed)]
        loaded[seed] = {'dyn_scaler': srec['dynamic_scaler'], 'st_scaler': srec['static_scaler']}
        for kind in ('full', 'scratch'):
            path = ARTIFACTS / srec[kind]['checkpoint']
            h = sha(path)
            if h != srec[kind]['checkpoint_sha256']:
                raise ValueError(f'Checkpoint hash mismatch for seed {seed} {kind}')
            before_hashes[f'{seed}_{kind}'] = h
            enc, head = build_modules(config, False, device)
            ckpt = load_checkpoint(path, device)
            enc.load_state_dict(ckpt['encoder'])
            head.load_state_dict(ckpt['head'])
            enc.eval()
            head.eval()
            loaded[seed][kind] = (enc, head)

    y_c, c_events, c_cont, c_cat = load_c_with_static()
    per_seed_rows = []
    ens_rows = []
    all_preds = {}  # cohort -> {'full_seeds': [5, N], 'scratch_seeds': [5, N], 'full_ens': [N], 'scratch_ens': [N]}
    clean_ap_seed = {}  # (kind, seed) -> ap
    clean_ap_ens = {}   # kind -> ap

    pred_dir = ARTIFACTS / 'predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)

    def eval_case(name, labels, events, cont_raw, cat_oh, is_c=True, groups=None, audit=None):
        values, mask = build_cube(events, labels.index)
        y_np = labels.to_numpy()
        mask_t = torch.as_tensor(mask)
        frame = pd.DataFrame({'RecordID': labels.index, 'y': y_np})
        if groups is not None:
            frame['patient_group'] = groups.to_numpy()
        case_preds = {}
        for kind in ('full', 'scratch'):
            seed_probs = []
            for seed in SEEDS:
                x_norm = normalize_dynamic(values, mask, loaded[seed]['dyn_scaler'])
                st_norm = normalize_static(cont_raw, cat_oh, loaded[seed]['st_scaler'])
                enc, head = loaded[seed][kind]
                raw = predict_logits(enc, head, torch.as_tensor(x_norm), mask_t, torch.as_tensor(st_norm), device, config['micro_batch'])
                metrics, prob = compute_scores(y_np, raw)
                seed_probs.append(prob)
                frame[f'{kind}_seed{seed}'] = prob
                if name == 'clean':
                    clean_ap_seed[(kind, seed)] = metrics['ap']
                base = clean_ap_seed[(kind, seed)] if is_c else metrics['ap']
                per_seed_rows.append({
                    'model': f'SMART_static_{kind}', 'seed': seed, 'cohort': name,
                    'n': int(len(y_np)), 'deaths': int(y_np.sum()),
                    **metrics, 'ap_change_from_clean': metrics['ap'] - base, **(audit or {}),
                })
            seed_probs = np.stack(seed_probs, axis=0)
            ens_prob = seed_probs.mean(axis=0)
            frame[f'{kind}_ens'] = ens_prob
            from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve, auc
            prec, rec, _ = precision_recall_curve(y_np, ens_prob)
            ens_ap = float(average_precision_score(y_np, ens_prob))
            ens_auroc = float(roc_auc_score(y_np, ens_prob))
            ens_brier = float(brier_score_loss(y_np, ens_prob))
            ens_trap = float(auc(rec, prec))
            if name == 'clean':
                clean_ap_ens[kind] = ens_ap
            base_ens = clean_ap_ens[kind] if is_c else ens_ap
            seed_aps = [r['ap'] for r in per_seed_rows if r['model'] == f'SMART_static_{kind}' and r['cohort'] == name]
            seed_aurocs = [r['auroc'] for r in per_seed_rows if r['model'] == f'SMART_static_{kind}' and r['cohort'] == name]
            seed_briers = [r['brier'] for r in per_seed_rows if r['model'] == f'SMART_static_{kind}' and r['cohort'] == name]
            ens_rows.append({
                'model': f'SMART_static_{kind}', 'cohort': name,
                'n': int(len(y_np)), 'deaths': int(y_np.sum()),
                'seed_mean_ap': float(np.mean(seed_aps)), 'seed_sd_ap': float(np.std(seed_aps, ddof=1)),
                'seed_min_ap': float(np.min(seed_aps)), 'seed_max_ap': float(np.max(seed_aps)),
                'seed_mean_auroc': float(np.mean(seed_aurocs)), 'seed_sd_auroc': float(np.std(seed_aurocs, ddof=1)),
                'seed_mean_brier': float(np.mean(seed_briers)),
                'ens_ap': ens_ap, 'ens_auroc': ens_auroc, 'ens_brier': ens_brier, 'ens_auprc_trapezoid': ens_trap,
                'ens_ap_change_from_clean': ens_ap - base_ens,
                'seed_mean_ap_change_from_clean': float(np.mean([
                    r['ap_change_from_clean'] for r in per_seed_rows if r['model'] == f'SMART_static_{kind}' and r['cohort'] == name
                ])),
            })
            case_preds[f'{kind}_seeds'] = seed_probs
            case_preds[f'{kind}_ens'] = ens_prob
        frame.to_csv(pred_dir / f'predictions_{name}.csv', index=False, float_format='%.17g')
        all_preds[name] = case_preds
        print(
            f'  [{name:20s}] Full ens AP={ens_rows[-2]["ens_ap"]:.5f} (mean={ens_rows[-2]["seed_mean_ap"]:.5f}+/-{ens_rows[-2]["seed_sd_ap"]:.5f}) '
            f'| Scratch ens AP={ens_rows[-1]["ens_ap"]:.5f} (mean={ens_rows[-1]["seed_mean_ap"]:.5f}+/-{ens_rows[-1]["seed_sd_ap"]:.5f})',
            flush=True,
        )

    print('Evaluating Set C (clean, gcs_full, six_full, 12 P61 24h cases)...', flush=True)
    eval_case('clean', y_c, c_events, c_cont, c_cat, is_c=True)
    for name, target in [('gcs_full', ('GCS',)), ('six_full', SIX)]:
        ev, audit = masked_events(c_events, y_c.index, target, hour_masks(len(y_c), 'full', 48, -1))
        eval_case(name, y_c, ev, c_cont, c_cat, is_c=True, audit=audit)

    p61_groups = []
    for tname, target in [('gcs', ('GCS',)), ('six', SIX)]:
        for design in ('random', 'block'):
            grp = []
            for rep in range(3):
                cname = f'{tname}_{design}_24_r{rep}'
                hrs = hour_masks(len(y_c), design, 24, rep)
                ev, audit = masked_events(c_events, y_c.index, target, hrs)
                eval_case(cname, y_c, ev, c_cont, c_cat, is_c=True, audit=audit)
                grp.append(cname)
            p61_groups.append((f'{tname}_{design}_24_locations_mean', grp))

    print('Evaluating eICU Demo (hourly, native)...', flush=True)
    demo_outputs = load_demo_with_static()
    demo_cohorts = {}
    for mode, cohort, events, d_cont, d_cat in demo_outputs:
        cname = f'eicu_{mode}'
        eval_case(cname, cohort.y, events, d_cont, d_cat, is_c=False, groups=cohort.uniquepid)
        demo_cohorts[cname] = cohort

    # Paired bootstrap comparisons
    boot_rows = []
    y_c_np = y_c.to_numpy()
    old_smart_dir = SMART_BASE / 'artifacts/run_seed42_20261128'
    r1_dir = TEAM / 'R1_baseline/artifacts'

    # 1. SMART+Static Full vs Scratch (5-seed ensemble) across all C groups
    for cname, locs in [('clean', ['clean']), ('gcs_full', ['gcs_full']), ('six_full', ['six_full'])] + p61_groups:
        a = np.stack([all_preds[k]['full_ens'] for k in locs])
        b = np.stack([all_preds[k]['scratch_ens'] for k in locs])
        boot_rows.append({
            'cohort': cname, 'comparison': 'SMART_static_full_ens_minus_scratch_ens',
            **paired_bootstrap(y_c_np, a, b, all_preds['clean']['full_ens'], all_preds['clean']['scratch_ens'], count=2000),
        })
        # Compare vs old SMART_baseline (seed 42, no static)
        old_dfs = [pd.read_csv(old_smart_dir / f'predictions_{k}.csv', float_precision='round_trip') for k in locs]
        old_clean = pd.read_csv(old_smart_dir / 'predictions_clean.csv', float_precision='round_trip')
        np.testing.assert_array_equal(old_clean.RecordID.to_numpy(), y_c.index.to_numpy())
        for old_kind in ('full', 'scratch'):
            old_arr = np.stack([d[old_kind].to_numpy() for d in old_dfs])
            boot_rows.append({
                'cohort': cname, 'comparison': f'SMART_static_full_ens_minus_old_SMART_{old_kind}',
                **paired_bootstrap(y_c_np, a, old_arr, all_preds['clean']['full_ens'], old_clean[old_kind].to_numpy(), count=2000),
            })
            # Single-seed 42 vs old SMART_baseline (pure single-seed apples-to-apples)
            s42 = np.stack([all_preds[k]['full_seeds'][0] for k in locs])
            boot_rows.append({
                'cohort': cname, 'comparison': f'SMART_static_full_seed42_minus_old_SMART_{old_kind}',
                **paired_bootstrap(y_c_np, s42, old_arr, all_preds['clean']['full_seeds'][0], old_clean[old_kind].to_numpy(), count=2000),
            })

    # 2. Demo paired bootstrap
    for cname, cohort in demo_cohorts.items():
        yd = cohort.y.to_numpy()
        grp = cohort.uniquepid.to_numpy()
        boot_rows.append({
            'cohort': cname, 'comparison': 'SMART_static_full_ens_minus_scratch_ens',
            **paired_bootstrap(yd, all_preds[cname]['full_ens'], all_preds[cname]['scratch_ens'],
                               all_preds[cname]['full_ens'], all_preds[cname]['scratch_ens'], groups=grp, count=1000),
        })
        old_df = pd.read_csv(old_smart_dir / f'predictions_{cname}.csv', float_precision='round_trip')
        np.testing.assert_array_equal(old_df.RecordID.to_numpy(), cohort.index.to_numpy())
        for old_kind in ('full', 'scratch'):
            boot_rows.append({
                'cohort': cname, 'comparison': f'SMART_static_full_ens_minus_old_SMART_{old_kind}',
                **paired_bootstrap(yd, all_preds[cname]['full_ens'], old_df[old_kind].to_numpy(),
                                   all_preds[cname]['full_ens'], old_df[old_kind].to_numpy(), groups=grp, count=1000),
            })
            boot_rows.append({
                'cohort': cname, 'comparison': f'SMART_static_full_seed42_minus_old_SMART_{old_kind}',
                **paired_bootstrap(yd, all_preds[cname]['full_seeds'][0], old_df[old_kind].to_numpy(),
                                   all_preds[cname]['full_seeds'][0], old_df[old_kind].to_numpy(), groups=grp, count=1000),
            })

    # 3. Compare vs XGB_Full and R1_XGBoost on 5 primary endpoints
    r1_clean = pd.read_csv(r1_dir / 'predictions_clean.csv', float_precision='round_trip')
    for cname in ('clean', 'gcs_full', 'six_full', 'eicu_hourly', 'eicu_native'):
        ref = pd.read_csv(r1_dir / f'predictions_{cname}.csv', float_precision='round_trip')
        if 'patientunitstayid' in ref.columns and 'RecordID' not in ref.columns:
            ref = ref.rename(columns={'patientunitstayid': 'RecordID'})
        external = cname.startswith('eicu_')
        y_arr = demo_cohorts[cname].y.to_numpy() if external else y_c_np
        ids_arr = demo_cohorts[cname].index.to_numpy() if external else y_c.index.to_numpy()
        grp_arr = demo_cohorts[cname].uniquepid.to_numpy() if external else None
        np.testing.assert_array_equal(ref.RecordID.to_numpy(), ids_arr)
        ref_clean = ref if external else r1_clean
        for comp in ('XGB_Full', 'R1_XGBoost'):
            for kind in ('full', 'scratch'):
                boot_rows.append({
                    'cohort': cname, 'comparison': f'SMART_static_{kind}_ens_minus_{comp}',
                    **paired_bootstrap(
                        y_arr, all_preds[cname][f'{kind}_ens'], ref[comp].to_numpy(),
                        all_preds[cname][f'{kind}_ens'] if external else all_preds['clean'][f'{kind}_ens'],
                        ref_clean[comp].to_numpy(), groups=grp_arr, count=1000 if external else 2000,
                    ),
                })

    # Verify weights unchanged
    after_hashes = {}
    for seed in SEEDS:
        srec = frozen['seeds'][str(seed)]
        for kind in ('full', 'scratch'):
            after_hashes[f'{seed}_{kind}'] = sha(ARTIFACTS / srec[kind]['checkpoint'])
    if before_hashes != after_hashes:
        raise ValueError('Frozen checkpoints changed during evaluation')

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_seed_rows).to_csv(RESULTS / 'test_metrics_per_seed.csv', index=False)
    pd.DataFrame(ens_rows).to_csv(RESULTS / 'test_metrics_5seed_summary.csv', index=False)
    pd.DataFrame(boot_rows).to_csv(RESULTS / 'paired_intervals.csv', index=False)
    write_json(RESULTS / 'evaluation.json', {
        'status': 'complete', 'added_fits': 0, 'weights_unchanged': True,
        'weights_sha256': before_hashes, 'frozen_manifest_sha256': sha(frozen_path),
    })
    print('\nFrozen 5-seed evaluation complete; results written to SMART_static_5seed/results/.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    args = parser.parse_args()
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device)
    evaluate(device)


if __name__ == '__main__':
    main()
