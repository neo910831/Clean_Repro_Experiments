"""Train Improved KEDGN on P12 A/B ONLY (Stage 1: 3-fold CV arch selection; Stage 2: 5-seed freeze).

Strict governance:
- ZERO Set C or eICU Demo access during development, selection, or training.
- ZERO eICU missingness statistics used (ChanDrop drops 1..6 channels uniformly at random across all 36).
- Saves frozen 5-seed checkpoints + SHA-256 manifest before evaluate.py is ever run.
"""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit

from common import ARTIFACTS, CONFIG, RESULTS, SEEDS, sha, write_json, read_json
from data import (
    load_upstream_knowledge, load_ab_data, mask_cube_channels,
    fit_dynamic_stats, apply_dynamic_stats, fit_static_stats, apply_static_stats,
)
from model import ImprovedKEDGN, compute_metrics, predict_probs


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_random_channel_dropout(vals, mask, avg_int, prob, min_k, max_k):
    """Domain-agnostic pure-A/B channel dropout on GPU batch (exact zeroing of value/mask/avg_int)."""
    b, t, v = vals.shape
    device = vals.device
    keep = torch.ones((b, 1, v), device=device, dtype=vals.dtype)
    drop_flags = torch.rand(b, device=device) < prob
    if drop_flags.any():
        idxs = torch.nonzero(drop_flags, as_tuple=False).squeeze(-1)
        for bi in idxs.tolist():
            k = int(torch.randint(min_k, max_k + 1, (1,), device=device).item())
            chosen = torch.randperm(v, device=device)[:k]
            keep[bi, 0, chosen] = 0.0
    return vals * keep, mask * keep, avg_int * keep


def train_single_run(
    arch, tr_vals, tr_mask, tr_avg, tr_stat, tr_y,
    va_vals, va_mask, va_avg, va_stat, va_y,
    plm_emb, device, seed, use_chandrop=False,
):
    seed_everything(seed)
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

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG['max_epochs'], eta_min=CONFIG['min_lr'],
    )
    criterion = nn.CrossEntropyLoss()

    n_tr = len(tr_y)
    bs = CONFIG['batch_size']
    tr_v_t = torch.from_numpy(tr_vals)
    tr_m_t = torch.from_numpy(tr_mask)
    tr_a_t = torch.from_numpy(tr_avg)
    tr_s_t = torch.from_numpy(tr_stat)
    tr_y_t = torch.from_numpy(tr_y).long()

    best_ap = -1.0
    best_epoch = 0
    best_state = None
    best_val_probs = None
    no_improve = 0
    history = []

    rng = np.random.default_rng(seed)
    for epoch in range(1, CONFIG['max_epochs'] + 1):
        model.train()
        order = rng.permutation(n_tr)
        total_loss = 0.0
        n_seen = 0
        for start in range(0, n_tr, bs):
            idx = order[start:start + bs]
            bv = tr_v_t[idx].to(device, non_blocking=True)
            bm = tr_m_t[idx].to(device, non_blocking=True)
            ba = tr_a_t[idx].to(device, non_blocking=True)
            bstat = tr_s_t[idx].to(device, non_blocking=True)
            by = tr_y_t[idx].to(device, non_blocking=True)
            if use_chandrop:
                bv, bm, ba = apply_random_channel_dropout(
                    bv, bm, ba, CONFIG['chandrop_prob'], CONFIG['chandrop_min_k'], CONFIG['chandrop_max_k'],
                )
            optimizer.zero_grad(set_to_none=True)
            logits = model(bv, bm, ba, bstat, plm_emb)
            loss = criterion(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'])
            optimizer.step()
            total_loss += float(loss.item()) * len(idx)
            n_seen += len(idx)
        scheduler.step()

        va_probs = predict_probs(model, va_vals, va_mask, va_avg, va_stat, plm_emb, device)
        vm = compute_metrics(va_y, va_probs)
        history.append({
            'epoch': epoch, 'train_loss': total_loss / n_seen,
            'val_ap': vm['ap'], 'val_auroc': vm['auroc'], 'val_brier': vm['brier'],
            'lr': optimizer.param_groups[0]['lr'],
        })

        if epoch >= CONFIG['min_select_epoch']:
            if vm['ap'] > best_ap:
                best_ap = vm['ap']
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                best_val_probs = va_probs.copy()
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= CONFIG['early_stop_patience']:
                    break

    if best_state is None:
        best_epoch = len(history)
        best_state = copy.deepcopy(model.state_dict())
        best_val_probs = va_probs.copy()
    model.load_state_dict(best_state)
    return model, best_epoch, best_val_probs, history


def run_cv(ab, variables, plm_emb, device):
    t0 = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    y = ab['y']
    folds = ab['folds']

    # Precompute GCS-masked A/B cube for clean A/B missingness check (ZERO eICU)
    gcs_vals, gcs_mask, gcs_avg = mask_cube_channels(ab['values'], ab['mask'], variables, ('GCS',))

    fold_rows = []
    summary_rows = []
    best_arch = None
    best_pooled_ap = -1.0

    # Step 1a: Compare h8 / h16 / h32 (Plain) on pure A/B 3-fold CV
    for arch in CONFIG['hidden_candidates']:
        tag = arch['tag']
        oof_clean = np.full(len(y), np.nan, dtype=np.float64)
        oof_gcs = np.full(len(y), np.nan, dtype=np.float64)
        ep_list = []
        for fold in (0, 1, 2):
            tr = folds != fold
            va = ~tr
            d_stats = fit_dynamic_stats(ab['values'][tr], ab['mask'][tr])
            s_stats = fit_static_stats(ab['raw_static'][tr])

            tr_v = apply_dynamic_stats(ab['values'][tr], ab['mask'][tr], d_stats)
            va_v = apply_dynamic_stats(ab['values'][va], ab['mask'][va], d_stats)
            va_gv = apply_dynamic_stats(gcs_vals[va], gcs_mask[va], d_stats)
            tr_s = apply_static_stats(ab['raw_static'][tr], s_stats)
            va_s = apply_static_stats(ab['raw_static'][va], s_stats)

            model, ep, va_p, _ = train_single_run(
                arch, tr_v, ab['mask'][tr], ab['avg_interval'][tr], tr_s, y[tr],
                va_v, ab['mask'][va], ab['avg_interval'][va], va_s, y[va],
                plm_emb, device, seed=42 + fold, use_chandrop=False,
            )
            va_gp = predict_probs(model, va_gv, gcs_mask[va], gcs_avg[va], va_s, plm_emb, device)
            oof_clean[va] = va_p
            oof_gcs[va] = va_gp
            ep_list.append(ep)
            mc = compute_metrics(y[va], va_p)
            mg = compute_metrics(y[va], va_gp)
            fold_rows.append({
                'variant': f'plain_{tag}', 'tag': tag, 'chandrop': False, 'fold': fold, 'best_epoch': ep,
                'clean_ap': mc['ap'], 'clean_auroc': mc['auroc'], 'clean_brier': mc['brier'],
                'gcs_full_ap': mg['ap'], 'gcs_full_auroc': mg['auroc'],
            })
            print(f"[CV plain_{tag} fold {fold}] ep={ep} clean_ap={mc['ap']:.5f} auroc={mc['auroc']:.5f} brier={mc['brier']:.5f} gcs_ap={mg['ap']:.5f}", flush=True)

        pooled_c = compute_metrics(y, oof_clean)
        pooled_g = compute_metrics(y, oof_gcs)
        sub = [r for r in fold_rows if r['variant'] == f'plain_{tag}']
        row = {
            'variant': f'plain_{tag}', 'tag': tag, 'chandrop': False,
            'mean_clean_ap': float(np.mean([r['clean_ap'] for r in sub])),
            'sd_clean_ap': float(np.std([r['clean_ap'] for r in sub], ddof=1)),
            'pooled_clean_ap': pooled_c['ap'], 'pooled_clean_auroc': pooled_c['auroc'], 'pooled_clean_brier': pooled_c['brier'],
            'mean_gcs_full_ap': float(np.mean([r['gcs_full_ap'] for r in sub])),
            'pooled_gcs_full_ap': pooled_g['ap'], 'best_epochs': str(ep_list),
        }
        summary_rows.append(row)
        if pooled_c['ap'] > best_pooled_ap:
            best_pooled_ap = pooled_c['ap']
            best_arch = arch

    # Step 1b: Also verify ChanDrop on pure A/B 3-fold CV with the winning arch
    oof_clean = np.full(len(y), np.nan, dtype=np.float64)
    oof_gcs = np.full(len(y), np.nan, dtype=np.float64)
    ep_list = []
    for fold in (0, 1, 2):
        tr = folds != fold
        va = ~tr
        d_stats = fit_dynamic_stats(ab['values'][tr], ab['mask'][tr])
        s_stats = fit_static_stats(ab['raw_static'][tr])
        tr_v = apply_dynamic_stats(ab['values'][tr], ab['mask'][tr], d_stats)
        va_v = apply_dynamic_stats(ab['values'][va], ab['mask'][va], d_stats)
        va_gv = apply_dynamic_stats(gcs_vals[va], gcs_mask[va], d_stats)
        tr_s = apply_static_stats(ab['raw_static'][tr], s_stats)
        va_s = apply_static_stats(ab['raw_static'][va], s_stats)

        model, ep, va_p, _ = train_single_run(
            best_arch, tr_v, ab['mask'][tr], ab['avg_interval'][tr], tr_s, y[tr],
            va_v, ab['mask'][va], ab['avg_interval'][va], va_s, y[va],
            plm_emb, device, seed=42 + fold, use_chandrop=True,
        )
        va_gp = predict_probs(model, va_gv, gcs_mask[va], gcs_avg[va], va_s, plm_emb, device)
        oof_clean[va] = va_p
        oof_gcs[va] = va_gp
        ep_list.append(ep)
        mc = compute_metrics(y[va], va_p)
        mg = compute_metrics(y[va], va_gp)
        fold_rows.append({
            'variant': f"chandrop_{best_arch['tag']}", 'tag': best_arch['tag'], 'chandrop': True, 'fold': fold, 'best_epoch': ep,
            'clean_ap': mc['ap'], 'clean_auroc': mc['auroc'], 'clean_brier': mc['brier'],
            'gcs_full_ap': mg['ap'], 'gcs_full_auroc': mg['auroc'],
        })
        print(f"[CV chandrop_{best_arch['tag']} fold {fold}] ep={ep} clean_ap={mc['ap']:.5f} auroc={mc['auroc']:.5f} brier={mc['brier']:.5f} gcs_ap={mg['ap']:.5f}", flush=True)

    pooled_c = compute_metrics(y, oof_clean)
    pooled_g = compute_metrics(y, oof_gcs)
    sub = [r for r in fold_rows if r['variant'] == f"chandrop_{best_arch['tag']}"]
    summary_rows.append({
        'variant': f"chandrop_{best_arch['tag']}", 'tag': best_arch['tag'], 'chandrop': True,
        'mean_clean_ap': float(np.mean([r['clean_ap'] for r in sub])),
        'sd_clean_ap': float(np.std([r['clean_ap'] for r in sub], ddof=1)),
        'pooled_clean_ap': pooled_c['ap'], 'pooled_clean_auroc': pooled_c['auroc'], 'pooled_clean_brier': pooled_c['brier'],
        'mean_gcs_full_ap': float(np.mean([r['gcs_full_ap'] for r in sub])),
        'pooled_gcs_full_ap': pooled_g['ap'], 'best_epochs': str(ep_list),
    })

    fold_df = pd.DataFrame(fold_rows)
    sum_df = pd.DataFrame(summary_rows)
    fold_df.to_csv(RESULTS / 'ab_cv_folds.csv', index=False)
    sum_df.to_csv(RESULTS / 'ab_cv_summary.csv', index=False)
    write_json(RESULTS / 'selection.json', {
        'selection_rule': 'Maximum pure A/B 3-fold pooled OOF clean AP (ZERO Set C / eICU access)',
        'selected_arch': best_arch,
        'cv_elapsed_seconds': time.perf_counter() - t0,
        'config': CONFIG,
    })
    print('\n=== Pure A/B 3-Fold CV Summary ===')
    print(sum_df[['variant', 'mean_clean_ap', 'pooled_clean_ap', 'pooled_clean_auroc', 'pooled_clean_brier', 'pooled_gcs_full_ap', 'best_epochs']].to_string(index=False))
    print('Selected arch strictly on A/B:', best_arch, flush=True)
    return best_arch


def run_seeds(ab, plm_emb, device, arch):
    t0 = time.perf_counter()
    y = ab['y']
    out_dir = ARTIFACTS / 'seeds_42_46'
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_rows = []
    manifest_models = {}

    for variant, use_chandrop in [('plain', False), ('chandrop', True)]:
        manifest_models[variant] = {}
        for seed in SEEDS:
            ckpt_dir = out_dir / variant / f'seed_{seed}'
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / 'best.pt'
            done_path = ckpt_dir / 'done.json'

            sss = StratifiedShuffleSplit(n_splits=1, test_size=CONFIG['val_fraction'], random_state=seed)
            tr_idx, va_idx = next(sss.split(np.zeros(len(y)), y))

            d_stats = fit_dynamic_stats(ab['values'][tr_idx], ab['mask'][tr_idx])
            s_stats = fit_static_stats(ab['raw_static'][tr_idx])

            tr_v = apply_dynamic_stats(ab['values'][tr_idx], ab['mask'][tr_idx], d_stats)
            va_v = apply_dynamic_stats(ab['values'][va_idx], ab['mask'][va_idx], d_stats)
            tr_s = apply_static_stats(ab['raw_static'][tr_idx], s_stats)
            va_s = apply_static_stats(ab['raw_static'][va_idx], s_stats)

            model, best_ep, va_p, history = train_single_run(
                arch, tr_v, ab['mask'][tr_idx], ab['avg_interval'][tr_idx], tr_s, y[tr_idx],
                va_v, ab['mask'][va_idx], ab['avg_interval'][va_idx], va_s, y[va_idx],
                plm_emb, device, seed=seed, use_chandrop=use_chandrop,
            )
            vm = compute_metrics(y[va_idx], va_p)
            torch.save({
                'arch': arch,
                'state_dict': model.state_dict(),
                'dynamic_stats': d_stats,
                'static_stats': s_stats,
                'seed': seed,
                'variant': variant,
                'best_epoch': best_ep,
                'val_metrics': vm,
            }, ckpt_path)
            digest = sha(ckpt_path)
            write_json(done_path, {
                'variant': variant, 'seed': seed, 'arch': arch,
                'best_epoch': best_ep, 'val_metrics': vm, 'ckpt_sha256': digest,
            })
            manifest_models[variant][str(seed)] = {
                'path': ckpt_path.relative_to(ARTIFACTS).as_posix(),
                'sha256': digest, 'best_epoch': best_ep, 'val_metrics': vm,
            }
            for h in history:
                curve_rows.append({'variant': variant, 'seed': seed, **h})
            print(f"[Seed {seed} {variant}] ep={best_ep} val_ap={vm['ap']:.5f} auroc={vm['auroc']:.5f} brier={vm['brier']:.5f}", flush=True)

    pd.DataFrame(curve_rows).to_csv(RESULTS / 'seeds_learning_curves.csv', index=False)
    write_json(ARTIFACTS / 'frozen_5seed.json', {
        'protocol': CONFIG['name'],
        'selected_arch': arch,
        'seeds': list(SEEDS),
        'training_only_AB': True,
        'zero_eicu_leakage': True,
        'models': manifest_models,
        'elapsed_seconds': time.perf_counter() - t0,
    })
    print(f'Frozen all 10 checkpoints (5 seeds x 2 variants) in {time.perf_counter() - t0:.1f}s.', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['cv', 'seeds', 'all'], default='all')
    args = p.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device} ({torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"})', flush=True)

    variables, plm_emb_cpu = load_upstream_knowledge()
    plm_emb = plm_emb_cpu.to(device)
    ab = load_ab_data(variables)
    print(f"Loaded A/B: {len(ab['y'])} stays, {ab['y'].sum()} deaths, cube={ab['values'].shape}", flush=True)

    if args.stage in ('cv', 'all'):
        arch = run_cv(ab, variables, plm_emb, device)
    else:
        arch = read_json(RESULTS / 'selection.json')['selected_arch']

    if args.stage in ('seeds', 'all'):
        run_seeds(ab, plm_emb, device, arch)


if __name__ == '__main__':
    main()
