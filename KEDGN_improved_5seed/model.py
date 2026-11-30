"""Faithful GPU-vectorized KEDGN with clean readout & static fusion (zero einops dependency).

Preserves KEDGN's exact Knowledge-Empowered Dynamic Graph core:
- Official BERT-GPT 768-dim variable embeddings (var_plm_rep_tensor)
- projection_f (variable query vectors) & projection_g (semantic normalized adjacency)
- Variable-specific parameterized GRU gates (MLP_Param via einsum)
- Observation density rarity scaling: rarity = rarity_alpha * tanh(avg_interval / (counts + 1))
- Masked dense graph recurrence (exact equivalent to author's VSDGCRNN)
- Improved node readout (per-node LayerNorm + Linear(H, 4) instead of collapsing H via sum)
  and clean 12-dim static residual branch with Dropout.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss


class ValueEncoder(nn.Module):
    def __init__(self, output_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(1, output_dim), nn.ReLU())

    def forward(self, x):
        return self.encoder(x.unsqueeze(-1))


class TimeEncoder(nn.Module):
    def __init__(self, embed_time):
        super().__init__()
        self.periodic = nn.Linear(1, embed_time - 1)
        self.linear = nn.Linear(1, 1)

    def forward(self, tt):
        # tt: (B, T) -> (B, T, 1, 1)
        tt = tt.unsqueeze(-1).unsqueeze(-1)
        return torch.cat([self.linear(tt), torch.sin(self.periodic(tt))], dim=-1)


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        return self.layers(x)


class MLPParam(nn.Module):
    def __init__(self, input_size, output_size, query_vector_dim):
        super().__init__()
        self.W_1 = nn.Parameter(torch.empty(query_vector_dim, input_size, output_size))
        self.b_1 = nn.Parameter(torch.empty(query_vector_dim, output_size))
        nn.init.xavier_uniform_(self.W_1)
        nn.init.xavier_uniform_(self.b_1)


class AGCRNCellParams(nn.Module):
    def __init__(self, hidden_dim, query_vector_dim):
        super().__init__()
        in_dim = 2 * hidden_dim + 1
        self.update_gate = MLPParam(in_dim, hidden_dim, query_vector_dim)
        self.reset_gate = MLPParam(in_dim, hidden_dim, query_vector_dim)
        self.candidate_gate = MLPParam(in_dim, hidden_dim, query_vector_dim)


class DenseVSDGCRNN(nn.Module):
    """Exact dense GPU implementation of KEDGN's Variable-Specific Dynamic Graph CRNN."""
    def __init__(self, hidden_dim, num_nodes, rarity_alpha=1.0, query_vector_dim=8, node_emb_dim=16, plm_rep_dim=768):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_nodes = num_nodes
        self.rarity_alpha = rarity_alpha
        self.gated_update = AGCRNCellParams(hidden_dim, query_vector_dim)
        self.rarity_W = nn.Parameter(torch.empty(num_nodes, num_nodes))
        nn.init.normal_(self.rarity_W, mean=0.0, std=0.1)
        self.projection_f = MLP(plm_rep_dim, 2 * hidden_dim, query_vector_dim)
        self.projection_g = MLP(plm_rep_dim, 2 * hidden_dim, node_emb_dim)

    def forward(self, obs_emb, observed_mask, avg_interval, var_plm_rep_tensor):
        batch, steps, nodes, _ = obs_emb.shape
        device = obs_emb.device
        h = torch.zeros((batch, nodes, self.hidden_dim), device=device, dtype=obs_emb.dtype)
        eye = torch.eye(nodes, device=device, dtype=obs_emb.dtype)[None]

        query = self.projection_f(var_plm_rep_tensor)
        node_emb = F.normalize(self.projection_g(var_plm_rep_tensor), p=2, dim=-1)
        adj = torch.softmax(node_emb @ node_emb.T, dim=-1)[None]

        weights = {}
        for key in ('reset_gate', 'update_gate', 'candidate_gate'):
            gate = getattr(self.gated_update, key)
            weights[key] = (
                torch.einsum('vq,qio->vio', query, gate.W_1),
                query @ gate.b_1,
            )

        def project(key, value):
            w, b = weights[key]
            return torch.einsum('bvi,vio->bvo', value, w) + b[None]

        counts = observed_mask.sum(dim=1)
        for step in range(steps):
            mask = observed_mask[:, step]
            observed = mask.bool().unsqueeze(-1)
            rarity = self.rarity_alpha * torch.tanh(avg_interval[:, step] / (counts + 1.0))
            distance = (rarity[:, :, None] - rarity[:, None, :]).abs()
            score = -self.rarity_W[None] * distance
            both = mask[:, :, None] * mask[:, None, :]
            current = adj * (1.0 + score) * both * (1.0 - eye) + eye
            x = torch.cat([obs_emb[:, step], rarity.unsqueeze(-1)], dim=-1)
            combined = current @ torch.cat([x, h], dim=-1)
            reset = torch.sigmoid(project('reset_gate', combined))
            update = torch.sigmoid(project('update_gate', combined))
            reset_h = torch.where(observed, reset * h, h)
            candidate = torch.tanh(project('candidate_gate', torch.cat([x, reset_h], dim=-1)))
            next_h = (1.0 - update) * reset_h + update * candidate
            h = torch.where(observed, next_h, reset_h)
        return h


class ImprovedKEDGN(nn.Module):
    def __init__(
        self,
        hidden_dim=16,
        num_variables=36,
        static_dim=12,
        n_class=2,
        rarity_alpha=1.0,
        query_vector_dim=8,
        node_emb_dim=16,
        plm_rep_dim=768,
        node_readout_dim=4,
        dropout=0.15,
    ):
        super().__init__()
        self.num_variables = num_variables
        self.hidden_dim = hidden_dim
        self.value_enc = ValueEncoder(hidden_dim)
        self.abs_time_enc = TimeEncoder(hidden_dim)
        self.type_emb = nn.Embedding(num_variables, hidden_dim)
        self.gcrnn = DenseVSDGCRNN(
            hidden_dim=hidden_dim,
            num_nodes=num_variables,
            rarity_alpha=rarity_alpha,
            query_vector_dim=query_vector_dim,
            node_emb_dim=node_emb_dim,
            plm_rep_dim=plm_rep_dim,
        )
        # Preserve per-node graph states + observation density summary
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.node_proj = nn.Linear(hidden_dim, node_readout_dim)
        dyn_feat_dim = num_variables * (node_readout_dim + 1)  # node features + log1p(obs_count)

        self.static_branch = nn.Sequential(
            nn.Linear(static_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(dyn_feat_dim + 32),
            nn.Dropout(dropout),
            nn.Linear(dyn_feat_dim + 32, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_class),
        )

    def forward(self, values, mask, avg_interval, static, var_plm_rep_tensor):
        # values, mask, avg_interval: (B, T, V); static: (B, S)
        b, t, v = values.shape
        device = values.device
        # Normalized hourly time grid (0.5..47.5)/48
        time_grid = ((torch.arange(t, device=device, dtype=values.dtype) + 0.5) / float(t)).unsqueeze(0).expand(b, t)

        m_exp = mask.unsqueeze(-1)
        val_emb = self.value_enc(values) * m_exp
        time_emb = self.abs_time_enc(time_grid) * m_exp
        type_emb = self.type_emb.weight.unsqueeze(0).unsqueeze(0).expand(b, t, v, self.hidden_dim)
        struct_emb = (val_emb + time_emb + type_emb) * m_exp

        last_h = self.gcrnn(struct_emb, mask, avg_interval, var_plm_rep_tensor)  # (B, V, H)
        node_out = self.node_proj(self.node_norm(last_h)).reshape(b, -1)
        obs_density = torch.log1p(mask.sum(dim=1)) / 4.0  # (B, V), smooth log-density
        static_out = self.static_branch(static)
        return self.classifier(torch.cat([node_out, obs_density, static_out], dim=-1))


def compute_metrics(y, probs):
    return {
        'ap': float(average_precision_score(y, probs)),
        'auroc': float(roc_auc_score(y, probs)),
        'brier': float(brier_score_loss(y, probs)),
    }


@torch.no_grad()
def predict_probs(model, values, mask, avg_interval, static, plm_emb, device, batch_size=256):
    model.eval()
    n = len(values)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        logits = model(
            torch.from_numpy(values[start:end]).to(device),
            torch.from_numpy(mask[start:end]).to(device),
            torch.from_numpy(avg_interval[start:end]).to(device),
            torch.from_numpy(static[start:end]).to(device),
            plm_emb,
        )
        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy().astype(np.float64)
        out[start:end] = probs
    return out
