"""Frozen 5-seed evaluation of Improved KEDGN on Set C and eICU Demo (ZERO fitting).

Verifies SHA-256 of every frozen checkpoint before and after inference.
Reports seed 42, 5-seed mean +/- sample SD, 5-seed probability ensemble, and
paired bootstrap 95% CIs vs XGB_Full, SMART+Static Full (ens5), and Plain vs ChanDrop.
"""
import time
import numpy as np
import pandas as pd
import torch

from common import ARTIFACTS, CONFIG, R1_ART, RESULTS, SEEDS, SIX, TEAM, read_json, sha, write_json
from data import (
    load_upstream_knowledge, load_set_c_data, load_demo_data,
    mask_cube_channels, apply_dynamic_stats, apply_static_stats,
)
from model import ImprovedKEDGN, compute_metrics, predict_probs


def fast_ap(y, p):
    order = np.argsort(-p, kind='stable')
    truth, score = y[order], p[order]
    end = np.r_[score[:-1] != score[1:], True]
    tp = truth.cumsum()[end]
    return float(np.dot(np.diff(np.r_[0, tp]), tp / (np.flatnonzero(end) + 1)) / truth.sum())


def paired_bootstrap(y, a, b, clean_a, clean_b, groups=None, count=2000, seed=2026113001):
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


def verify_frozen(manifest):
    for variant, seeds_map in manifest['models'].items():
        for s, entry in seeds_map.items():
            p = ARTIFACTS / entry['path']
            if sha(p) != entry['sha256']:
                raise ValueError(f'Frozen checkpoint hash mismatch: {variant} seed {s}')


def load_frozen_model(entry, device):
    payload = torch.load(ARTIFACTS / entry['path'], map_location=device, weights_only=False)
    arch = payload['arch']
    model = ImprovedKEDGN(
        hidden_dim=arch['hidden_dim'],
        num_variables=CONFIG['num_variables'],
        static_dim=CONFIG['static_dim'],
        n_class=2,
        rarity_alpha=CONFIG['rarity_alpha'],
        query_vector_dim=arch['query_vector_dim'],
        node_emb_dim=arch['node_emb_dim'],
        plm_rep_dim=CONFIG['plm_rep_dim'],
        node_readout_dim=CONFIG['node_readout_dim'],
        dropout=CONFIG['dropout'],
    ).to(device)
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, payload['dynamic_stats'], payload['static_stats']


def main():
    t0 = time.perf_counter()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    manifest = read_json(ARTIFACTS / 'frozen_5seed.json')
    verify_frozen(manifest)

    variables, plm_emb_cpu = load_upstream_knowledge()
    plm_emb = plm_emb_cpu.to(device)

    set_c = load_set_c_data(variables)
    c_gcs_v, c_gcs_m, c_gcs_a = mask_cube_channels(set_c['values'], set_c['mask'], variables, ('GCS',))
    c_six_v, c_six_m, c_six_a = mask_cube_channels(set_c['values'], set_c['mask'], variables, SIX)
    demo = load_demo_data(variables)

    cases = {
        'clean': (set_c['ids'], set_c['y'], None, set_c['values'], set_c['mask'], set_c['avg_interval'], set_c['raw_static']),
        'gcs_full': (set_c['ids'], set_c['y'], None, c_gcs_v, c_gcs_m, c_gcs_a, set_c['raw_static']),
        'six_full': (set_c['ids'], set_c['y'], None, c_six_v, c_six_m, c_six_a, set_c['raw_static']),
        'eicu_hourly': (demo['hourly']['ids'], demo['hourly']['y'], demo['hourly']['groups'], demo['hourly']['values'], demo['hourly']['mask'], demo['hourly']['avg_interval'], demo['hourly']['raw_static']),
        'eicu_native': (demo['native']['ids'], demo['native']['y'], demo['native']['groups'], demo['native']['values'], demo['native']['mask'], demo['native']['avg_interval'], demo['native']['raw_static']),
    }

    # Load frozen reference predictions (XGB_Full from R1_baseline; SMART+Static Full ens if available)
    ref_preds = {'XGB_Full': {}}
    smart_pred_dir = TEAM / 'Clean_Repro_Experiments/SMART_static_5seed/artifacts/predictions'
    has_smart = smart_pred_dir.exists()
    if has_smart:
        ref_preds['SMART_Static_Full_ens'] = {}

    for cname, (ids, y_arr, _, _, _, _, _) in cases.items():
        df = pd.read_csv(R1_ART / f'predictions_{cname}.csv', float_precision='round_trip')
        if 'patientunitstayid' in df.columns and 'RecordID' not in df.columns:
            df = df.rename(columns={'patientunitstayid': 'RecordID'})
        np.testing.assert_array_equal(df['RecordID'].to_numpy(), ids)
        ref_preds['XGB_Full'][cname] = df['XGB_Full'].to_numpy(dtype=np.float64)
        if has_smart:
            sp = smart_pred_dir / f'{cname}.npz'
            if sp.exists():
                with np.load(sp) as z:
                    np.testing.assert_array_equal(z['ids'], ids)
                    ref_preds['SMART_Static_Full_ens'][cname] = z['full_ens'].astype(np.float64)
            else:
                has_smart = False

    pred_dir = ARTIFACTS / 'predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)
    per_seed_rows = []
    summary_rows = []
    preds_store = {}

    # Load all 10 frozen models once
    loaded = {}
    for variant in ('plain', 'chandrop'):
        loaded[variant] = {
            seed: load_frozen_model(manifest['models'][variant][str(seed)], device)
            for seed in SEEDS
        }

    for cname, (ids, y_arr, grp, vals, msk, avg_int, rstat) in cases.items():
        save_dict = {'ids': ids, 'y': y_arr}
        for variant in ('plain', 'chandrop'):
            seed_ps = []
            for seed in SEEDS:
                model, d_stats, s_stats = loaded[variant][seed]
                nv = apply_dynamic_stats(vals, msk, d_stats)
                ns = apply_static_stats(rstat, s_stats)
                p = predict_probs(model, nv, msk, avg_int, ns, plm_emb, device)
                seed_ps.append(p)
                m = compute_metrics(y_arr, p)
                per_seed_rows.append({'variant': variant, 'seed': seed, 'cohort': cname, **m})
            seed_ps = np.stack(seed_ps, axis=0)
            ens_p = seed_ps.mean(axis=0)
            save_dict[f'{variant}_seeds'] = seed_ps
            save_dict[f'{variant}_ens'] = ens_p

            m42 = compute_metrics(y_arr, seed_ps[0])
            mens = compute_metrics(y_arr, ens_p)
            aps = [compute_metrics(y_arr, seed_ps[i])['ap'] for i in range(len(SEEDS))]
            aurocs = [compute_metrics(y_arr, seed_ps[i])['auroc'] for i in range(len(SEEDS))]
            briers = [compute_metrics(y_arr, seed_ps[i])['brier'] for i in range(len(SEEDS))]
            summary_rows.append({
                'variant': variant, 'cohort': cname,
                'seed42_ap': m42['ap'], 'seed42_auroc': m42['auroc'], 'seed42_brier': m42['brier'],
                'seed5_mean_ap': float(np.mean(aps)), 'seed5_sd_ap': float(np.std(aps, ddof=1)),
                'seed5_mean_auroc': float(np.mean(aurocs)), 'seed5_sd_auroc': float(np.std(aurocs, ddof=1)),
                'seed5_mean_brier': float(np.mean(briers)),
                'ens5_ap': mens['ap'], 'ens5_auroc': mens['auroc'], 'ens5_brier': mens['brier'],
            })
            preds_store[(cname, variant)] = {'seed42': seed_ps[0], 'ens': ens_p}
        np.savez_compressed(pred_dir / f'{cname}.npz', **save_dict)

    # Paired bootstrap 95% CIs
    boot_rows = []
    for cname, (_, y_arr, grp, _, _, _, _) in cases.items():
        external = cname.startswith('eicu_')
        n_boot = 1000 if external else 2000

        pairs = [
            ('plain', 'ens', 'XGB_Full', None),
            ('chandrop', 'ens', 'XGB_Full', None),
            ('chandrop', 'ens', 'plain', 'ens'),
            ('plain', 'seed42', 'XGB_Full', None),
            ('chandrop', 'seed42', 'XGB_Full', None),
        ]
        if has_smart:
            pairs.extend([
                ('plain', 'ens', 'SMART_Static_Full_ens', None),
                ('chandrop', 'ens', 'SMART_Static_Full_ens', None),
            ])

        for cand_v, cand_m, ctrl_v, ctrl_m in pairs:
            a = preds_store[(cname, cand_v)][cand_m]
            ca = a if external else preds_store[('clean', cand_v)][cand_m]
            if ctrl_m is None:
                b = ref_preds[ctrl_v][cname]
                cb = b if external else ref_preds[ctrl_v]['clean']
                comp_name = f'{cand_v}({cand_m})_minus_{ctrl_v}'
            else:
                b = preds_store[(cname, ctrl_v)][ctrl_m]
                cb = b if external else preds_store[('clean', ctrl_v)][ctrl_m]
                comp_name = f'{cand_v}({cand_m})_minus_{ctrl_v}({ctrl_m})'
            boot_rows.append({
                'cohort': cname, 'comparison': comp_name,
                **paired_bootstrap(y_arr, a, b, ca, cb, groups=grp, count=n_boot),
            })

    verify_frozen(manifest)
    sum_df = pd.DataFrame(summary_rows)
    boot_df = pd.DataFrame(boot_rows)
    pd.DataFrame(per_seed_rows).to_csv(RESULTS / 'test_metrics_per_seed.csv', index=False)
    sum_df.to_csv(RESULTS / 'test_metrics_summary.csv', index=False)
    boot_df.to_csv(RESULTS / 'paired_intervals.csv', index=False)
    write_json(RESULTS / 'evaluation.json', {
        'selected_arch': manifest['selected_arch'],
        'new_training_fits': 0,
        'all_frozen_hashes_verified': True,
        'elapsed_seconds': time.perf_counter() - t0,
    })

    print('\n=== Frozen 5-Seed Evaluation Summary (Improved KEDGN) ===')
    print(sum_df[['variant', 'cohort', 'seed42_ap', 'seed5_mean_ap', 'seed5_sd_ap', 'ens5_ap', 'ens5_auroc', 'ens5_brier']].to_string(index=False))
    print('\n=== Key Paired Bootstrap 95% CIs (5-seed ens) ===')
    sub_b = boot_df[boot_df.comparison.str.contains(r'\(ens\)')]
    print(sub_b[['cohort', 'comparison', 'delta_ap', 'delta_ap_low', 'delta_ap_high', 'delta_change_from_clean', 'delta_change_low', 'delta_change_high']].to_string(index=False))
    print(f'\nEvaluation complete in {time.perf_counter() - t0:.1f}s (fit=0).')


if __name__ == '__main__':
    main()
