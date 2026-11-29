"""Train SMART+Static (A/B 3-fold CV verification + 5-seed regularized early-stopped models).

Strictly A/B only: this script NEVER loads Set C or eICU Demo.
"""
import argparse
import copy
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch

from common import ARTIFACTS, RESULTS, CONFIG, SEEDS, sha, read_json, write_json, record_fit
from data import (
    load_ab_with_static, fit_dynamic_scaler, normalize_dynamic,
    fit_static_scaler, normalize_static,
)
from model import (
    seed_all, build_modules, encode, artificial_mask, reconstruction_sum,
    predict_logits, compute_scores, save_checkpoint, load_checkpoint,
)


def train_pretrain_epoch(encoder, head, teacher, optimizer, x_tr, mask_tr, config, epoch, total_epochs, device, step, seed):
    encoder.train()
    head.train()
    teacher.train()  # Match upstream SMART target network dropout behavior.
    n = len(x_tr)
    eff = config['effective_batch']
    micro = config['micro_batch']
    order = torch.randperm(n)
    gen = torch.Generator().manual_seed(seed + 100000 * epoch + 17)
    batches = math.ceil(n / eff)
    num_sum, denom_sum = 0.0, 0
    for start in range(0, n, eff):
        sel = order[start:start + eff]
        sel_gpu = sel.to(device)
        mask_cpu = mask_tr[sel_gpu].cpu()
        art = artificial_mask(mask_cpu, gen, config['min_mask_ratio'], config['max_mask_ratio'])
        target_count = int(art.sum()) * config['d_model']
        optimizer.zero_grad(set_to_none=True)
        loss_val = 0.0
        for off in range(0, len(sel), micro):
            idx = sel_gpu[off:off + micro]
            a = x_tr[idx]
            b = mask_tr[idx]
            missing = art[off:off + micro].to(device, non_blocking=True)
            with torch.no_grad():
                target = encode(teacher, a, b)
            hidden = encode(encoder, a.masked_fill(missing, 0.0), b & ~missing)
            loss = reconstruction_sum(head(hidden), target, missing) / (target_count + 1e-6)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite pretrain loss')
            loss.backward()
            loss_val += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(head.parameters()), config['grad_clip'])
        optimizer.step()
        momentum = config['ema_start'] + step * (config['ema_end'] - config['ema_start']) / (batches * total_epochs)
        with torch.no_grad():
            for p_q, p_k in zip(encoder.parameters(), teacher.parameters(), strict=True):
                p_k.mul_(momentum).add_(p_q.detach(), alpha=1.0 - momentum)
        step += 1
        num_sum += loss_val * target_count
        denom_sum += target_count
    return num_sum / max(denom_sum, 1), step


@torch.no_grad()
def val_pretrain_loss(encoder, head, teacher, x_va, mask_va, fixed_art, device, micro):
    encoder.eval()
    head.eval()
    teacher.eval()
    total, count = 0.0, 0
    for start in range(0, len(x_va), micro):
        a = x_va[start:start + micro]
        b = mask_va[start:start + micro]
        missing = fixed_art[start:start + micro].to(device, non_blocking=True)
        target = encode(teacher, a, b)
        pred = head(encode(encoder, a.masked_fill(missing, 0.0), b & ~missing))
        total += float(reconstruction_sum(pred, target, missing))
        count += int(missing.sum()) * pred.shape[-1]
    return total / max(count, 1)


def train_cls_epoch(encoder, head, optimizer, x_tr, mask_tr, st_tr, y_tr, config, frozen, device):
    encoder.train()
    head.train()
    encoder.requires_grad_(not frozen)
    n = len(x_tr)
    eff = config['effective_batch']
    micro = config['micro_batch']
    order = torch.randperm(n, device=device)
    total_loss = 0.0
    for start in range(0, n, eff):
        sel = order[start:start + eff]
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for off in range(0, len(sel), micro):
            idx = sel[off:off + micro]
            a = x_tr[idx]
            b = mask_tr[idx]
            s = st_tr[idx]
            yb = y_tr[idx]
            with torch.set_grad_enabled(not frozen):
                h = encode(encoder, a, b)
            raw = head(h, s)
            loss = torch.nn.functional.cross_entropy(raw, yb, reduction='sum') / len(sel)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite classification loss')
            loss.backward()
            batch_loss += float(loss.detach())
        params = list(head.parameters()) + ([] if frozen else list(encoder.parameters()))
        torch.nn.utils.clip_grad_norm_(params, config['grad_clip'])
        optimizer.step()
        total_loss += batch_loss * len(sel)
    return total_loss / n


def run_stage(stage_dir, ledger_path, stage_name, kind, seed, config,
              x_tr, mask_tr, st_tr, y_tr, x_va, mask_va, st_va, y_va_np,
              device, pretrain_ckpt=None):
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    done_path = stage_dir / 'done.json'
    best_path = stage_dir / 'best.pt'
    if done_path.exists() and best_path.exists():
        info = read_json(done_path)
        if sha(best_path) == info['checkpoint_sha256']:
            print(f'[SKIP completed] {stage_name}: best_epoch={info["best_epoch"]}, best_val={info["best_value"]:.5f}', flush=True)
            return info

    is_pretrain = (kind == 'pretrain')
    seed_all(seed)
    encoder, head = build_modules(config, is_pretrain, device)
    if kind == 'full':
        assert pretrain_ckpt is not None
        ckpt = load_checkpoint(pretrain_ckpt, device)
        encoder.load_state_dict(ckpt['encoder'])

    teacher = copy.deepcopy(encoder).requires_grad_(False) if is_pretrain else None
    if is_pretrain:
        optimizer = torch.optim.AdamW(
            list(encoder.parameters()) + list(head.parameters()),
            lr=config['pretrain_lr'], weight_decay=config['weight_decay'],
        )
        epochs = config['pretrain_epochs']
        scheduler = None
        gen = torch.Generator().manual_seed(seed + 971)
        fixed_art = artificial_mask(mask_va.cpu(), gen, config['min_mask_ratio'], config['max_mask_ratio'])
    else:
        enc_lr = config['full_encoder_lr'] if kind == 'full' else config['scratch_encoder_lr']
        freeze_ep = config['full_freeze_epochs'] if kind == 'full' else config['scratch_freeze_epochs']
        optimizer = torch.optim.AdamW([
            {'params': encoder.parameters(), 'lr': enc_lr},
            {'params': head.parameters(), 'lr': config['head_lr']},
        ], weight_decay=config['weight_decay'])
        epochs = config['finetune_epochs']
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=config['min_lr'])

    record_fit(ledger_path, stage_name, {
        'kind': kind, 'seed': seed, 'train_n': int(len(x_tr)), 'val_n': int(len(x_va)), 'max_epochs': epochs,
    })

    t0 = time.perf_counter()
    step = 0
    history = []
    best_val = math.inf if is_pretrain else -math.inf
    best_epoch = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        if is_pretrain:
            tr_loss, step = train_pretrain_epoch(
                encoder, head, teacher, optimizer, x_tr, mask_tr, config, epoch, epochs, device, step, seed,
            )
            va_loss = val_pretrain_loss(encoder, head, teacher, x_va, mask_va, fixed_art, device, config['micro_batch'])
            row = {'stage': stage_name, 'epoch': epoch, 'train_loss': tr_loss, 'val_recon_loss': va_loss}
            improved = va_loss < best_val
            val_metric = va_loss
        else:
            frozen = (epoch <= freeze_ep)
            tr_loss = train_cls_epoch(encoder, head, optimizer, x_tr, mask_tr, st_tr, y_tr, config, frozen, device)
            scheduler.step()
            raw = predict_logits(encoder, head, x_va, mask_va, st_va, device, config['micro_batch'])
            metrics, _ = compute_scores(y_va_np, raw)
            row = {
                'stage': stage_name, 'epoch': epoch, 'train_loss': tr_loss, 'frozen_encoder': int(frozen),
                'enc_lr': optimizer.param_groups[0]['lr'], 'head_lr': optimizer.param_groups[1]['lr'],
                **{f'val_{k}': v for k, v in metrics.items()},
            }
            val_metric = metrics['ap']
            eligible = epoch >= max(freeze_ep + 1, config['min_select_epoch'])
            improved = eligible and (val_metric > best_val)

        history.append(row)
        if improved:
            best_val = val_metric
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(best_path, {
                'encoder': {k: v.cpu() for k, v in encoder.state_dict().items()},
                'head': {k: v.cpu() for k, v in head.state_dict().items()},
                'epoch': epoch, 'seed': seed, 'kind': kind, 'best_val': best_val,
            })
        elif not is_pretrain and epoch >= max(freeze_ep + 1, config['min_select_epoch']):
            no_improve += 1

        if epoch % 5 == 0 or epoch == epochs or improved:
            if is_pretrain:
                print(f'  {stage_name} ep {epoch:2d}/{epochs}: tr={tr_loss:.4f} va_recon={va_loss:.4f} (best={best_val:.4f}@{best_epoch})', flush=True)
            else:
                print(f'  {stage_name} ep {epoch:2d}/{epochs}: tr={tr_loss:.4f} va_AP={val_metric:.4f} va_AUC={metrics["auroc"]:.4f} (best={best_val:.4f}@{best_epoch})', flush=True)

        if (not is_pretrain) and no_improve >= config['early_stop_patience']:
            print(f'  {stage_name} early-stopped at ep {epoch} (patience={config["early_stop_patience"]}, best={best_val:.4f}@{best_epoch})', flush=True)
            break

    elapsed = time.perf_counter() - t0
    pd.DataFrame(history).to_csv(stage_dir / 'history.csv', index=False)
    info = {
        'stage': stage_name, 'kind': kind, 'seed': seed,
        'train_n': int(len(x_tr)), 'val_n': int(len(x_va)),
        'epochs_run': len(history), 'best_epoch': int(best_epoch), 'best_value': float(best_val),
        'seconds': float(elapsed), 'checkpoint': str(best_path.relative_to(ARTIFACTS)),
        'checkpoint_sha256': sha(best_path),
    }
    write_json(done_path, info)
    del encoder, head, teacher, optimizer
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return info


def prepare_tensors(arrays, tr_idx, va_idx, device):
    dyn_scaler = fit_dynamic_scaler(arrays['x'], arrays['mask'], tr_idx)
    st_scaler = fit_static_scaler(arrays['static_cont_raw'], tr_idx)
    x_norm = normalize_dynamic(arrays['x'], arrays['mask'], dyn_scaler)
    st_norm = normalize_static(arrays['static_cont_raw'], arrays['static_cat_oh'], st_scaler)
    x_tr = torch.as_tensor(x_norm[tr_idx], device=device)
    m_tr = torch.as_tensor(arrays['mask'][tr_idx], device=device)
    s_tr = torch.as_tensor(st_norm[tr_idx], device=device)
    y_tr = torch.as_tensor(arrays['y'][tr_idx], dtype=torch.long, device=device)
    x_va = torch.as_tensor(x_norm[va_idx], device=device)
    m_va = torch.as_tensor(arrays['mask'][va_idx], device=device)
    s_va = torch.as_tensor(st_norm[va_idx], device=device)
    y_va = arrays['y'][va_idx]
    return (x_tr, m_tr, s_tr, y_tr, x_va, m_va, s_va, y_va), dyn_scaler, st_scaler


def run_cv(device):
    arrays, prov = load_ab_with_static()
    y, folds = arrays['y'], arrays['folds']
    pre_root = ARTIFACTS / 'cv_seed42'
    cv_root = ARTIFACTS / 'cv_v2_seed42'
    ledger = ARTIFACTS / 'fit_ledger.jsonl'
    seed = 42
    oof = {'full': np.full(len(y), np.nan), 'scratch': np.full(len(y), np.nan)}
    cv_rows = []
    all_hist = []

    for fold in range(3):
        tr_idx = np.flatnonzero(folds != fold)
        va_idx = np.flatnonzero(folds == fold)
        tensors, dyn_sc, st_sc = prepare_tensors(arrays, tr_idx, va_idx, device)
        x_tr, m_tr, s_tr, y_tr, x_va, m_va, s_va, y_va = tensors

        pre_info = run_stage(
            pre_root / f'fold_{fold}_pretrain', ledger, f'cv_fold_{fold}_pretrain', 'pretrain',
            seed, CONFIG, x_tr, m_tr, s_tr, y_tr, x_va, m_va, s_va, y_va, device,
        )
        all_hist.append(pd.read_csv(pre_root / f'fold_{fold}_pretrain/history.csv'))

        for kind in ('full', 'scratch'):
            pre_ckpt = (ARTIFACTS / pre_info['checkpoint']) if kind == 'full' else None
            info = run_stage(
                cv_root / f'fold_{fold}_{kind}', ledger, f'cv_v2_fold_{fold}_{kind}', kind,
                seed, CONFIG, x_tr, m_tr, s_tr, y_tr, x_va, m_va, s_va, y_va, device, pretrain_ckpt=pre_ckpt,
            )
            all_hist.append(pd.read_csv(cv_root / f'fold_{fold}_{kind}/history.csv'))
            enc, head = build_modules(CONFIG, False, device)
            ckpt = load_checkpoint(ARTIFACTS / info['checkpoint'], device)
            enc.load_state_dict(ckpt['encoder'])
            head.load_state_dict(ckpt['head'])
            raw = predict_logits(enc, head, x_va, m_va, s_va, device, CONFIG['micro_batch'])
            metrics, prob = compute_scores(y_va, raw)
            oof[kind][va_idx] = prob
            cv_rows.append({
                'model': f'SMART_static_{kind}', 'fold': fold, 'n': int(len(va_idx)),
                'deaths': int(y_va.sum()), 'best_epoch': info['best_epoch'],
                'epochs_run': info['epochs_run'], 'seconds': info['seconds'], **metrics,
            })
            del enc, head
        del x_tr, m_tr, s_tr, y_tr, x_va, m_va, s_va
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cv_rows).to_csv(RESULTS / 'ab_cv_metrics.csv', index=False)
    pd.concat(all_hist, ignore_index=True).to_csv(RESULTS / 'ab_cv_learning_curves.csv', index=False)
    pd.DataFrame({'RecordID': arrays['ids'], 'y': y, 'fold': folds, **oof}).to_csv(cv_root / 'ab_oof.csv', index=False)

    summary = {
        'provenance': prov,
        'config': CONFIG,
        'fold_metrics': cv_rows,
        'mean_fold_ap': {k: float(np.mean([r['ap'] for r in cv_rows if r['model'] == f'SMART_static_{k}'])) for k in ('full', 'scratch')},
        'mean_fold_auroc': {k: float(np.mean([r['auroc'] for r in cv_rows if r['model'] == f'SMART_static_{k}'])) for k in ('full', 'scratch')},
        'pooled_oof_ap': {k: float(average_precision_score(y, oof[k])) for k in ('full', 'scratch')},
        'best_epochs': {k: [r['best_epoch'] for r in cv_rows if r['model'] == f'SMART_static_{k}'] for k in ('full', 'scratch')},
    }
    write_json(RESULTS / 'ab_cv_summary.json', summary)
    print('\n=== A/B 3-Fold CV Summary (seed 42) ===')
    print(f"SMART+Static Full:    mean_fold_AP={summary['mean_fold_ap']['full']:.5f}, pooled_OOF_AP={summary['pooled_oof_ap']['full']:.5f}, mean_AUROC={summary['mean_fold_auroc']['full']:.5f}, best_ep={summary['best_epochs']['full']}")
    print(f"SMART+Static Scratch: mean_fold_AP={summary['mean_fold_ap']['scratch']:.5f}, pooled_OOF_AP={summary['pooled_oof_ap']['scratch']:.5f}, mean_AUROC={summary['mean_fold_auroc']['scratch']:.5f}, best_ep={summary['best_epochs']['scratch']}")


def run_seeds(device):
    arrays, prov = load_ab_with_static()
    y = arrays['y']
    seeds_root = ARTIFACTS / 'seeds_42_46'
    ledger = ARTIFACTS / 'fit_ledger.jsonl'
    frozen_seeds = {}
    all_hist = []

    for seed in SEEDS:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=CONFIG['val_fraction'], random_state=seed)
        tr_idx, va_idx = next(sss.split(np.zeros(len(y)), y))
        tensors, dyn_sc, st_sc = prepare_tensors(arrays, tr_idx, va_idx, device)
        x_tr, m_tr, s_tr, y_tr, x_va, m_va, s_va, y_va = tensors

        s_dir = seeds_root / f'seed_{seed}'
        pre_info = run_stage(
            s_dir / 'pretrain', ledger, f'seed_{seed}_pretrain', 'pretrain',
            seed, CONFIG, x_tr, m_tr, s_tr, y_tr, x_va, m_va, s_va, y_va, device,
        )
        all_hist.append(pd.read_csv(s_dir / 'pretrain/history.csv'))

        seed_rec = {
            'seed': seed, 'train_n': int(len(tr_idx)), 'val_n': int(len(va_idx)),
            'train_deaths': int(y[tr_idx].sum()), 'val_deaths': int(y[va_idx].sum()),
            'dynamic_scaler': dyn_sc, 'static_scaler': st_sc,
            'pretrain': pre_info,
        }
        for kind in ('full', 'scratch'):
            pre_ckpt = (ARTIFACTS / pre_info['checkpoint']) if kind == 'full' else None
            info = run_stage(
                s_dir / kind, ledger, f'seed_{seed}_{kind}', kind,
                seed, CONFIG, x_tr, m_tr, s_tr, y_tr, x_va, m_va, s_va, y_va, device, pretrain_ckpt=pre_ckpt,
            )
            all_hist.append(pd.read_csv(s_dir / f'{kind}/history.csv'))
            seed_rec[kind] = info

        frozen_seeds[str(seed)] = seed_rec
        del x_tr, m_tr, s_tr, y_tr, x_va, m_va, s_va
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    pd.concat(all_hist, ignore_index=True).to_csv(RESULTS / 'seeds_learning_curves.csv', index=False)
    frozen = {
        'provenance': prov,
        'config': CONFIG,
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'torch_version': str(torch.__version__),
        'test_data_access_for_training': False,
        'seeds': frozen_seeds,
    }
    write_json(ARTIFACTS / 'frozen_5seed.json', frozen)
    print('\nAll 5 seeds trained and frozen at artifacts/frozen_5seed.json (zero test data accessed).', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['cv', 'seeds', 'all'], default='all')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    args = parser.parse_args()
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device)
    print(f'Running SMART+Static phase={args.phase} on {device}', flush=True)
    if args.phase in ('cv', 'all'):
        run_cv(device)
    if args.phase in ('seeds', 'all'):
        run_seeds(device)


if __name__ == '__main__':
    main()
