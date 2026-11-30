"""Improved KEDGN (5-Seed Protocol) — Clean A/B Retraining & Frozen Evaluation.

Isolated under Clean_Repro_Experiments/KEDGN_improved_5seed/.
Never modifies ML/, R1_baseline/, SMART_baseline/, or any existing frozen artifacts.
"""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
TEAM = next(p for p in HERE.parents if (p / 'ML').is_dir())
WORKSPACE = TEAM.parent
ORIGINAL = WORKSPACE / 'ML/artifacts'
P12 = WORKSPACE / 'data/predicting-mortality-of-icu-patients-the-physionet-computing-in-cardiology-challenge-2012-1.0.0'
DEMO = WORKSPACE / 'data/eicu-crd-demo-2.0.1'
R1_ART = TEAM / 'R1_baseline/artifacts'
ARTIFACTS = HERE / 'artifacts'
UPSTREAM = ARTIFACTS / 'upstream'
RESULTS = HERE / 'results'

KEDGN_COMMIT = 'c82bc004cd1d1305fc58ca7150369d78682fccad'
SEEDS = (42, 43, 44, 45, 46)
HOURS = 48
SIX = ('GCS', 'Lactate', 'MAP', 'Mg', 'Urine', 'MechVent')

CONFIG = {
    'name': 'KEDGN+Fixed (Explicit Mask, Fixed Static Norm, 48h Grid, Calibrated CE, AdamW+EarlyStop)',
    'upstream_commit': KEDGN_COMMIT,
    'seeds': list(SEEDS),
    'hours': HOURS,
    'num_variables': 36,
    'static_dim': 12,
    'plm_rep_dim': 768,
    'rarity_alpha': 1.0,
    'node_readout_dim': 4,
    'dropout': 0.15,
    'max_epochs': 35,
    'early_stop_patience': 8,
    'min_select_epoch': 5,
    'batch_size': 128,
    'lr': 2e-3,
    'min_lr': 1e-5,
    'weight_decay': 1e-2,
    'grad_clip': 1.0,
    'val_fraction': 0.10,
    'hidden_candidates': [
        {'tag': 'h8', 'hidden_dim': 8, 'query_vector_dim': 5, 'node_emb_dim': 9},
        {'tag': 'h16', 'hidden_dim': 16, 'query_vector_dim': 8, 'node_emb_dim': 16},
        {'tag': 'h32', 'hidden_dim': 32, 'query_vector_dim': 8, 'node_emb_dim': 16},
    ],
    'chandrop_prob': 0.50,
    'chandrop_min_k': 1,
    'chandrop_max_k': 6,
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)
