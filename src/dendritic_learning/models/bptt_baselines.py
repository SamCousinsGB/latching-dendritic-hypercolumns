import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BPTTGRUBaseline(nn.Module):
    """Parameter-matched Adam-trained BPTT GRU baseline (~24K params)."""

    def __init__(self, d_in=48, d_hid=64, d_out=2):
        super().__init__()
        self.d_hid = d_hid
        self.gru = nn.GRU(input_size=d_in, hidden_size=d_hid, num_layers=1, batch_first=False)
        self.head = nn.Sequential(
            nn.Linear(d_hid, 32),
            nn.ReLU(),
            nn.Linear(32, d_out),
        )

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward_episode(self, seq, t_dec, h_prev=None):
        """Run full sequence [T, B, d_in], returning logits at t_dec and final detached hidden state."""
        out_pre, h_dec = self.gru(seq[: t_dec + 1], h_prev)
        logits = self.head(out_pre[t_dec])
        if t_dec + 1 < len(seq):
            with torch.no_grad():
                _, h_end = self.gru(seq[t_dec + 1 :], h_dec.detach())
        else:
            h_end = h_dec.detach()
        return logits, h_end.detach()


class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(1))  # [max_len, 1, d_model]

    def forward(self, x):
        return x + self.pe[: x.size(0)]


class BPTTTransformerBaseline(nn.Module):
    """Parameter-matched 2-layer Pre-LN Causal Transformer baseline (~19K params)."""

    def __init__(self, d_in=48, d_model=32, nhead=4, d_ff=64, num_layers=2, d_out=2, max_len=512):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_model)
        self.pe = SinusoidalPE(d_model, max_len=max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            dropout=0.0,
            activation="gelu",
            batch_first=False,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_out)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward_episode(self, seq, t_dec):
        x = seq[: t_dec + 1]  # [T_dec+1, B, d_in]
        T = x.size(0)
        h = self.pe(self.in_proj(x))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h = self.encoder(h, mask=mask, is_causal=True)
        h = self.norm(h[t_dec])
        return self.head(h)


def train_and_eval_bptt(
    model_type,
    subspaces,
    episode_fn,
    M=48,
    num_episodes=1500,
    lr=3e-3,
    seed=2026,
    device="cpu",
    loss_mode="supervised",  # "supervised" (exact CE oracle!) or "reinforce" (fair scalar reward!)
):
    torch.manual_seed(seed)
    if model_type == "gru":
        net = BPTTGRUBaseline(d_in=48, d_hid=64, d_out=2).to(device)
    elif model_type == "transformer":
        net = BPTTTransformerBaseline(d_in=48, d_model=32, nhead=4, d_ff=64, num_layers=2, d_out=2).to(device)
    else:
        raise ValueError(model_type)

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    h_state = None
    r_bar = torch.zeros(M, device=device)
    acc_hist = []

    with torch.enable_grad():
        net.train()
        for _ in range(num_episodes):
            seq, target, t_dec, _, _, _, _ = episode_fn(M, subspaces)
            opt.zero_grad(set_to_none=True)
            if model_type == "gru":
                logits, h_state = net.forward_episode(seq, t_dec, h_prev=h_state)
            else:
                logits = net.forward_episode(seq, t_dec)

            if loss_mode == "supervised":
                loss = F.cross_entropy(logits, target)
                acc = (logits.argmax(dim=-1) == target).float().mean().item()
            else:
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                act = dist.sample()
                correct = (act == target).float()
                rew = correct * 2.0 - 1.0
                adv = rew - r_bar
                r_bar = 0.96 * r_bar + 0.04 * rew
                loss = -(dist.log_prob(act) * adv.detach()).mean()
                acc = correct.mean().item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            acc_hist.append(acc)

    return net, opt, h_state, acc_hist


@torch.no_grad()
def eval_bptt_horizon(net, model_type, subspaces, episode_fn, M=48, num_episodes=120, device="cpu"):
    net.eval()
    h_state = None
    accs = []
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = episode_fn(M, subspaces)
        if model_type == "gru":
            logits, h_state = net.forward_episode(seq, t_dec, h_prev=h_state)
        else:
            logits = net.forward_episode(seq, t_dec)
        accs.append((logits.argmax(dim=-1) == target).float().mean().item())
    return sum(accs) / len(accs)
