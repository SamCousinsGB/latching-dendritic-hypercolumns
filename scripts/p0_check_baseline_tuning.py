import math
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import generate_streaming_episode, make_random_subspaces
from dendritic_learning.models.bptt_baselines import SinusoidalPE


class CleanTransformer(nn.Module):
    def __init__(self, d_in=48, d_model=32, nhead=4, d_ff=64, num_layers=2, d_out=2, pos_mode="none", pe_scale=0.2, max_len=512):
        super().__init__()
        self.pe_scale = pe_scale
        self.in_proj = nn.Linear(d_in, d_model)
        self.pe = SinusoidalPE(d_model, max_len=max_len) if pos_mode == "sinusoidal" else None
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff, dropout=0.0,
            activation="gelu", batch_first=False, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_out)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward_episode(self, seq, t_dec):
        x = seq[: t_dec + 1]
        T = x.size(0)
        h = self.in_proj(x)
        if self.pe is not None:
            h = h + self.pe_scale * self.pe.pe[:T]
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        return self.head(self.norm(self.encoder(h, mask=mask, is_causal=True)[t_dec]))


class CleanRNN(nn.Module):
    def __init__(self, rnn_type="lstm", d_in=48, d_hid=64, num_layers=1, d_out=2):
        super().__init__()
        self.rnn_type = rnn_type
        cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = cls(input_size=d_in, hidden_size=d_hid, num_layers=num_layers, batch_first=False)
        self.head = nn.Sequential(nn.Linear(d_hid, 32), nn.ReLU(), nn.Linear(32, d_out))

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward_episode(self, seq, t_dec, h_prev=None):
        out_pre, h_dec = self.rnn(seq[: t_dec + 1], h_prev)
        logits = self.head(out_pre[t_dec])
        if t_dec + 1 < len(seq):
            with torch.no_grad():
                h_d = (h_dec[0].detach(), h_dec[1].detach()) if self.rnn_type == "lstm" else h_dec.detach()
                _, h_end = self.rnn(seq[t_dec + 1 :], h_d)
        else:
            h_end = h_dec
        h_out = (h_end[0].detach(), h_end[1].detach()) if self.rnn_type == "lstm" else h_end.detach()
        return logits, h_out


def quick_test(name, net, is_rnn, subs, lr=3e-3, neps=4000, seed=2026):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    h_st = None
    t0 = time.time()
    recent = []
    with torch.enable_grad():
        net.train()
        for ep in range(neps):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(48, subs, 48, 3, 6, distractor_amp=2.65)
            opt.zero_grad(set_to_none=True)
            if is_rnn:
                logits, h_st = net.forward_episode(seq, t_dec, h_prev=h_st)
            else:
                logits = net.forward_episode(seq, t_dec)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            recent.append((logits.argmax(-1) == target).float().mean().item())
            if len(recent) >= 100 and sum(recent[-100:]) / 100.0 > 0.995:
                break
    # Eval 1x & 16x
    net.eval()
    with torch.no_grad():
        def ev(g0, g1):
            h = None
            a = []
            for _ in range(60):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(48, subs, 48, g0, g1, distractor_amp=2.65)
                if is_rnn:
                    lg, h = net.forward_episode(seq, t_dec, h_prev=h)
                else:
                    lg = net.forward_episode(seq, t_dec)
                a.append((lg.argmax(-1) == target).float().mean().item())
            return 100.0 * sum(a) / len(a)
        a1 = ev(3, 6)
        a16 = ev(50, 70)
    print(f"  {name:38s} ({net.count_params():6,d}p) | ep={ep+1:4d} | 1x:{a1:5.1f}% | 16x:{a16:5.1f}% | {time.time()-t0:4.1f}s", flush=True)


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    subs = make_random_subspaces(48, "cpu", 2026)
    print("=" * 110)
    print("P0 CONVERGENCE TUNING CHECK ON 1x 3-EVENT XOR (4.5x Distractors, Supervised CE)")
    print("=" * 110)
    quick_test("GRU-1L (h=96, lr=3e-3)", CleanRNN("gru", 48, 96, 1, 2), True, subs, lr=3e-3, neps=5000)
    quick_test("GRU-2L (h=64, lr=3e-3)", CleanRNN("gru", 48, 64, 2, 2), True, subs, lr=3e-3, neps=5000)
    quick_test("LSTM-1L (h=64, lr=3e-3)", CleanRNN("lstm", 48, 64, 1, 2), True, subs, lr=3e-3, neps=5000)
    quick_test("LSTM-1L (h=96, lr=3e-3)", CleanRNN("lstm", 48, 96, 1, 2), True, subs, lr=3e-3, neps=5000)
    quick_test("NoPE-TF Matched (d=32, 18K, lr=3e-3)", CleanTransformer(48, 32, 4, 64, 2, 2, "none"), False, subs, lr=3e-3, neps=5000)
    quick_test("Sin-TF Scaled (d=64, pe=0.2, lr=2e-3)", CleanTransformer(48, 64, 4, 128, 2, 2, "sinusoidal", 0.2), False, subs, lr=2e-3, neps=5000)
    quick_test("Sin-TF Matched (d=32, pe=0.2, lr=3e-3)", CleanTransformer(48, 32, 4, 64, 2, 2, "sinusoidal", 0.2), False, subs, lr=3e-3, neps=5000)


if __name__ == "__main__":
    main()
