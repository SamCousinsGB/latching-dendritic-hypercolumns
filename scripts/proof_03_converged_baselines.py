import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import (
    generate_streaming_episode,
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
)
from dendritic_learning.benchmarks.cognitive_tasks import (
    generate_kv_recall_episode,
    make_kv_recall_subspaces,
)
from dendritic_learning.models.bptt_baselines import BPTTGRUBaseline, SinusoidalPE


class TunedTransformerBaseline(nn.Module):
    """
    Strong, well-tuned 2-layer Pre-LN Causal Transformer supporting BOTH:
      - pos_mode="sinusoidal" (standard Vaswani PE)
      - pos_mode="none" (NoPE - Causal masking provides implicit position; fair length extrapolation!)
    """

    def __init__(self, d_in=48, d_model=64, nhead=4, d_ff=128, num_layers=2, d_out=2, pos_mode="none", max_len=512):
        super().__init__()
        self.pos_mode = pos_mode
        self.in_proj = nn.Linear(d_in, d_model)
        self.pe = SinusoidalPE(d_model, max_len=max_len) if pos_mode == "sinusoidal" else None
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
        x = seq[: t_dec + 1]  # [T, B, d_in]
        T = x.size(0)
        h = self.in_proj(x)
        if self.pe is not None:
            h = self.pe(h)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h = self.encoder(h, mask=mask, is_causal=True)
        return self.head(self.norm(h[t_dec]))


class TunedGRUBaseline(nn.Module):
    """Strong raw-input GRU baseline (preserves quiet background SNR; 100% convergence on 1x)."""

    def __init__(self, d_in=48, d_hid=64, d_out=2):
        super().__init__()
        self.gru = nn.GRU(input_size=d_in, hidden_size=d_hid, num_layers=1, batch_first=False)
        self.head = nn.Sequential(nn.Linear(d_hid, 32), nn.ReLU(), nn.Linear(32, d_out))

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward_episode(self, seq, t_dec, h_prev=None):
        out_pre, h_dec = self.gru(seq[: t_dec + 1], h_prev)
        logits = self.head(out_pre[t_dec])
        if t_dec + 1 < len(seq):
            with torch.no_grad():
                _, h_end = self.gru(seq[t_dec + 1 :], h_dec.detach())
        else:
            h_end = h_dec.detach()
        return logits, h_end.detach()


def build_model(spec, device="cpu"):
    if spec == "gru_ln":
        return TunedGRUBaseline(48, 64, 2).to(device), True
    if spec == "gru_raw":
        return BPTTGRUBaseline(48, 64, 2).to(device), True
    if spec == "tf_nope":
        return TunedTransformerBaseline(48, 64, 4, 128, 2, 2, pos_mode="none").to(device), False
    if spec == "tf_sin":
        return TunedTransformerBaseline(48, 64, 4, 128, 2, 2, pos_mode="sinusoidal").to(device), False
    raise ValueError(spec)


@torch.no_grad()
def eval_model(net, is_rnn, subspaces, ep_fn, M=48, num_episodes=100):
    net.eval()
    h_st = None
    accs = []
    for _ in range(num_episodes):
        seq, target, t_dec, _, _, _, _ = ep_fn(M, subspaces)
        if is_rnn:
            logits, h_st = net.forward_episode(seq, t_dec, h_prev=h_st)
        else:
            logits = net.forward_episode(seq, t_dec)
        accs.append((logits.argmax(dim=-1) == target).float().mean().item())
    return 100.0 * sum(accs) / len(accs)


def train_tuned_baseline(
    spec,
    subspaces,
    ep_fn,
    M=48,
    num_episodes=5000,
    lr=2e-3,
    loss_mode="supervised",
    seed=2026,
    device="cpu",
):
    torch.manual_seed(seed)
    net, is_rnn = build_model(spec, device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    def lr_lambda(step):
        warmup = 200
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, num_episodes - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    h_st = None
    r_bar = torch.zeros(M, device=device)
    curve = []
    recent = []

    with torch.enable_grad():
        net.train()
        for ep in range(num_episodes):
            seq, target, t_dec, _, _, _, _ = ep_fn(M, subspaces)
            opt.zero_grad(set_to_none=True)
            if is_rnn:
                logits, h_st = net.forward_episode(seq, t_dec, h_prev=h_st)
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
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            sched.step()
            recent.append(acc)
            if ep in (0, 500, 1000, 1500, 2500, 3500, num_episodes - 1):
                w = recent[-100:]
                curve.append((ep, round(100.0 * sum(w) / len(w), 1)))

    return net, is_rnn, h_st, curve


def run_swap_recovery(net, is_rnn, h_st, swapped_subspaces, ep_fn, M=48, num_episodes=900, lr=2e-3, loss_mode="supervised", device="cpu"):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    r_bar = torch.zeros(M, device=device)
    recent = []
    with torch.enable_grad():
        net.train()
        for _ in range(num_episodes):
            seq, target, t_dec, _, _, _, _ = ep_fn(M, swapped_subspaces)
            opt.zero_grad(set_to_none=True)
            if is_rnn:
                logits, h_st = net.forward_episode(seq, t_dec, h_prev=h_st)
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
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            recent.append(acc)
    return 100.0 * sum(recent[-100:]) / 100.0


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    seeds = [2026, 2027, 2028]
    out_path = Path("results/proof_03_converged_baselines.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_res = {"xor_4.5x": [], "kv_recall_4.5x": []}

    horizons = [("1x", 3, 6), ("3x", 10, 15), ("8x", 25, 35), ("16x", 50, 70)]

    # Test strong tuned LayerNorm-input GRU, NoPE Transformer, and Sinusoidal Transformer (3 seeds each!)
    configs = [
        ("Tuned GRU (Sup-CE, 5k)", "gru_ln", "supervised", 2e-3, 5000),
        ("Tuned NoPE-Transformer (Sup-CE, 5k)", "tf_nope", "supervised", 1.5e-3, 5000),
        ("Tuned Sin-Transformer (Sup-CE, 5k)", "tf_sin", "supervised", 1.5e-3, 5000),
        ("Tuned GRU (RL, 5k)", "gru_ln", "reinforce", 2e-3, 5000),
        ("Tuned NoPE-Transformer (RL, 5k)", "tf_nope", "reinforce", 1.5e-3, 5000),
    ]

    print("=" * 124)
    print("PROOF #3A: TUNED CONVERGED BASELINES ON 3-EVENT XOR (4.5x)  -  3 SEEDS EACH (1x, 3x, 8x, 16x, SWAP)")
    print("=" * 124)
    for lbl, spec, lmode, lr, neps in configs:
        seed_rows = []
        for s in seeds:
            subs = make_random_subspaces(48, "cpu", seed=s)
            sw_subs = make_adversarial_swapped_subspaces(subs, "cpu")
            fn_tr = lambda M, sub: generate_streaming_episode(M, sub, 48, 3, 6, distractor_amp=2.65)
            t0 = time.time()
            net, is_rnn, h_st, curve = train_tuned_baseline(spec, subs, fn_tr, 48, neps, lr, lmode, s)
            params = net.count_params()
            h_res = {
                hl: eval_model(net, is_rnn, subs, lambda M, sub, g0=g0, g1=g1: generate_streaming_episode(M, sub, 48, g0, g1, distractor_amp=2.65))
                for hl, g0, g1 in horizons
            }
            sw_tr = run_swap_recovery(net, is_rnn, h_st, sw_subs, fn_tr, 48, 900, lr, lmode)
            sw_gr = eval_model(net, is_rnn, sw_subs, fn_tr)
            seed_rows.append({"seed": s, "params": params, "horizons": h_res, "swap_greedy": sw_gr, "curve": curve, "time_s": time.time() - t0})
        mean_h = {hl: sum(r["horizons"][hl] for r in seed_rows) / len(seeds) for hl, _, _ in horizons}
        mean_sw = sum(r["swap_greedy"] for r in seed_rows) / len(seeds)
        entry = {"label": lbl, "params": seed_rows[0]["params"], "mean_horizons": mean_h, "mean_swap": mean_sw, "seeds": seed_rows}
        all_res["xor_4.5x"].append(entry)
        out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        print(
            f"  {lbl:36s} ({entry['params']:6,d}p) | 1x:{mean_h['1x']:5.1f}% | 3x:{mean_h['3x']:5.1f}% | "
            f"8x:{mean_h['8x']:5.1f}% | 16x:{mean_h['16x']:5.1f}% | Swap:{mean_sw:5.1f}% | curves[0]={seed_rows[0]['curve'][-1]}",
            flush=True,
        )

    print("\n" + "=" * 124)
    print("PROOF #3B: TUNED CONVERGED BASELINES ON ASSOCIATIVE KV-RECALL (4.5x)  -  3 SEEDS EACH (1x, 3x, 8x, 16x)")
    print("=" * 124)
    for lbl, spec, lmode, lr, _ in configs:
        seed_rows = []
        for s in seeds:
            subs = make_kv_recall_subspaces(48, "cpu", seed=s + 2000)
            fn_tr = lambda M, sub: generate_kv_recall_episode(M, sub, 48, 3, 6, distractor_amp=2.65)
            t0 = time.time()
            net, is_rnn, _, curve = train_tuned_baseline(spec, subs, fn_tr, 48, 3000, lr, lmode, s)
            params = net.count_params()
            h_res = {
                hl: eval_model(net, is_rnn, subs, lambda M, sub, g0=g0, g1=g1: generate_kv_recall_episode(M, sub, 48, g0, g1, distractor_amp=2.65))
                for hl, g0, g1 in horizons
            }
            seed_rows.append({"seed": s, "params": params, "horizons": h_res, "curve": curve, "time_s": time.time() - t0})
        mean_h = {hl: sum(r["horizons"][hl] for r in seed_rows) / len(seeds) for hl, _, _ in horizons}
        entry = {"label": lbl.replace("5k", "3k"), "params": seed_rows[0]["params"], "mean_horizons": mean_h, "seeds": seed_rows}
        all_res["kv_recall_4.5x"].append(entry)
        out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        print(
            f"  {entry['label']:36s} ({entry['params']:6,d}p) | 1x:{mean_h['1x']:5.1f}% | 3x:{mean_h['3x']:5.1f}% | "
            f"8x:{mean_h['8x']:5.1f}% | 16x:{mean_h['16x']:5.1f}%",
            flush=True,
        )

    print(f"\nSaved Proof #3 converged baselines to {out_path}")


if __name__ == "__main__":
    main()
