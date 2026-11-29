"""Pinned upstream SMART Encoder/Decoder + Regularized Static Fusion Classifier."""
import importlib.util
from pathlib import Path
import random
import sys
import types
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn

from common import UPSTREAM, check_upstream


def author_module():
    check_upstream()
    name = '_smart_static_pinned_author_model'
    if name not in sys.modules:
        if 'utils' not in sys.modules:
            pkg = types.ModuleType('utils')
            pkg.__path__ = [str(UPSTREAM / 'utils')]
            sys.modules['utils'] = pkg
        spec = importlib.util.spec_from_file_location(name, UPSTREAM / 'models/smart.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class StaticClassifier(nn.Module):
    """Lightweight upstream SMART CLS classifier (~11K params) + residual static branch."""

    def __init__(self, source_mod, config):
        super().__init__()
        args = SimpleNamespace(**config, max_len=config['hours'])
        self.mlp = source_mod.MLPBlock(
            dim=args.d_model, mlp_ratio=4, proj_drop=args.dropout,
            act_layer=nn.GELU, norm_layer=nn.LayerNorm,
        )
        dyn_in = args.d_model * args.input_dim
        static_proj = config['static_proj_dim']
        hdrop = config['head_dropout']

        self.dyn_norm = nn.LayerNorm(args.d_model)
        self.dyn_drop = nn.Dropout(hdrop)
        self.dyn_out = nn.Linear(dyn_in, args.num_class)

        self.static_branch = nn.Sequential(
            nn.Linear(config['static_dim'], static_proj),
            nn.LayerNorm(static_proj),
            nn.GELU(),
            nn.Dropout(hdrop),
            nn.Linear(static_proj, args.num_class),
        )

    def forward(self, h, static):
        # h: [B, V=37, T+1=49, H=32]
        cls_token = self.dyn_norm(self.mlp(h[:, :, 0]))
        dyn_logits = self.dyn_out(self.dyn_drop(cls_token.reshape(cls_token.shape[0], -1)))
        static_logits = self.static_branch(static)
        return dyn_logits + static_logits


def build_modules(config, pretrain, device):
    source = author_module()
    args = SimpleNamespace(**config, max_len=config['hours'])
    encoder = source.Encoder(args).to(device)
    head = (source.EmbeddingDecoder(args) if pretrain else StaticClassifier(source, config)).to(device)
    return encoder, head


def encode(encoder, values, mask):
    lens = torch.full((len(values),), values.shape[1], dtype=torch.long, device=values.device)
    return encoder(values, lens, mask.float())


def artificial_mask(mask_cpu, generator, low=0.0, high=0.75):
    shape = tuple(mask_cpu.shape)
    ratios = torch.rand(shape[0], generator=generator) * (high - low) + low
    proposed = torch.rand(shape, generator=generator) < ratios[:, None, None]
    return proposed & mask_cpu.bool()


def reconstruction_sum(pred, target, target_mask):
    diff = torch.nn.functional.smooth_l1_loss(pred[:, :, 1:], target[:, :, 1:], reduction='none', beta=1.0)
    weights = target_mask.permute(0, 2, 1).unsqueeze(-1)
    return (diff * weights).sum()


@torch.no_grad()
def predict_logits(encoder, head, x_t, mask_t, static_t, device, batch=64):
    encoder.eval()
    head.eval()
    outputs = []
    for start in range(0, len(x_t), batch):
        a = x_t[start:start + batch].to(device, non_blocking=True)
        b = mask_t[start:start + batch].to(device, non_blocking=True)
        s = static_t[start:start + batch].to(device, non_blocking=True)
        outputs.append(head(encode(encoder, a, b), s).cpu())
    return torch.cat(outputs).numpy()


def compute_scores(y, raw_logits):
    from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve, auc
    p = torch.as_tensor(raw_logits).softmax(-1)[:, 1].numpy().astype(np.float64)
    prec, rec, _ = precision_recall_curve(y, p)
    return {
        'ap': float(average_precision_score(y, p)),
        'auroc': float(roc_auc_score(y, p)),
        'brier': float(brier_score_loss(y, p)),
        'auprc_trapezoid': float(auc(rec, prec)),
    }, p


def save_checkpoint(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def load_checkpoint(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=False)
