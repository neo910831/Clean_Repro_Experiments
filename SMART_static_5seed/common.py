"""SMART with Static Features & Overfitting Control (5-Seed Protocol).

Strictly isolated under SMART_static_5seed/ so prior frozen artifacts and
source hashes in SMART_baseline/, R1_baseline/, and ML/ remain 100% unchanged.
"""
from pathlib import Path
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
TEAM = next(p for p in HERE.parents if (p / 'ML').is_dir())
WORKSPACE = TEAM.parent
ORIGINAL = WORKSPACE / 'ML/artifacts'
P12 = WORKSPACE / 'data/predicting-mortality-of-icu-patients-the-physionet-computing-in-cardiology-challenge-2012-1.0.0'
DEMO = WORKSPACE / 'data/eicu-crd-demo-2.0.1'
SMART_BASE = TEAM / 'SMART_baseline'
COMMIT = 'f0c89f9757f098feec8eb2aaeb0a8f27c37cc80b'
UPSTREAM = SMART_BASE / 'artifacts/upstream' / ('SMART-' + COMMIT)
ARTIFACTS = HERE / 'artifacts'
RESULTS = HERE / 'results'
SIX = ('GCS', 'Lactate', 'MAP', 'Mg', 'Urine', 'MechVent')
MASK_SEED = 2026112261
SEEDS = (42, 43, 44, 45, 46)

CONFIG = {
    'name': 'SMART+Static with Regularized Fine-tuning & Early Stopping (5 Seeds)',
    'seeds': list(SEEDS),
    'hours': 48,
    'input_dim': 37,
    'static_dim': 12,
    'd_model': 32,
    'n_heads': 4,
    'e_layers': 2,
    'dropout': 0.1,
    'head_dropout': 0.15,
    'static_proj_dim': 32,
    'num_class': 2,
    'pretrain_epochs': 25,
    'finetune_epochs': 25,
    'full_freeze_epochs': 5,
    'scratch_freeze_epochs': 0,
    'pretrain_lr': 1e-3,
    'head_lr': 1e-3,
    'full_encoder_lr': 1e-3,
    'scratch_encoder_lr': 1e-3,
    'min_lr': 1e-5,
    'weight_decay': 1e-2,
    'grad_clip': 1.0,
    'early_stop_patience': 8,
    'min_select_epoch': 6,
    'effective_batch': 256,
    'micro_batch': 64,
    'min_mask_ratio': 0.0,
    'max_mask_ratio': 0.75,
    'ema_start': 0.996,
    'ema_end': 1.0,
    'val_fraction': 0.10,
}


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def check_upstream():
    record = read_json(SMART_BASE / 'upstream.json')
    if record['commit'] != COMMIT:
        raise ValueError('Unexpected author commit')
    for name, digest in record['files'].items():
        if sha(UPSTREAM / name) != digest:
            raise ValueError(f'Author source changed: {name}')
    return record


def record_fit(ledger_path, stage, metadata):
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open('a', encoding='utf-8') as f:
        f.write(json.dumps({'stage': stage, **metadata}, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
