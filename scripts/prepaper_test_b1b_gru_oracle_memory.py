"""
Pre-Registered Test B1b: gru_cols + ORACLE cue memory (n=5 blind seeds 11001..11005, 8-Rule, 1x & 16x, 800-trial eval).

Each routed GRU column uses the EXACT SAME unsupervised subspace router & write protection on raw 128D x_t,
but the column itself receives the TRUE cue identities and signs held from each cue's arrival time to t_dec
(6D perfect oracle latch: [pos0, neg0, pos1, neg1, pos2, neg2], ZERO distractors, ZERO forgetting).

Arms: 1-bit RL and supervised (CE), both online (no-replay) and 4-pass within-column replay, at 1x (600/rule)
and 16x (9,600/rule). Tuned strictly on tuning seeds 9501..9503 at 1x so GRU+Oracle gets every fair advantage.

Fixed Pre-Registered Decision Rule (locked BEFORE execution):
  - If GRU + oracle memory reaches within 3 pts of v3.3 1x (97.70%, i.e. >= 94.70%) at 1x:
      The advantage is specifically learning WHAT to latch (selective distractor-immune event memory).
  - If GRU + oracle memory is still > 3 pts behind v3.3 1x:
      The dendritic learning rule itself adds sample efficiency beyond perfect memory.
"""

import concurrent.futures
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.benchmarks.streaming_xor import generate_streaming_episode
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from s2_p4a_scaling_probe import make_multirule_128d_bank
from cleanup_step4_budget_sweep import BatchedGRUColumn, FastRoutedGRUHypercolumns


def generate_multirule_128d_with_oracle(rules, d_in=128, distractor_amp=2.65):
    """Generates exact 128D 8-Rule episode PLUS a [T, 6] perfect oracle cue-memory sequence (no distractors)."""
    r_idx = int(torch.randint(0, len(rules), (1,)).item())
    rule = rules[r_idx]
    seq, target, t_dec, _, cue_times, _, cues = generate_streaming_episode(
        1, rule, d_in=d_in, min_gap=3, max_gap=6, distractor_amp=distractor_amp
    )
    if rule["invert"]:
        target = 1 - target
    T = seq.shape[0]
    oracle = torch.zeros(T, 6, dtype=torch.float32)
    # cues is (ctx, ev_a, ev_b) each shape [1] in {-1.0, +1.0}
    for k in range(3):
        tk = int(cue_times[k])
        sgn = float(cues[k][0].item())
        if sgn > 0:
            oracle[tk:, 2 * k] = 1.0
        else:
            oracle[tk:, 2 * k + 1] = 1.0
    return seq, oracle, target, t_dec


class RoutedGRUOracleMemory(FastRoutedGRUHypercolumns):
    """Identical v3.3 router & write protection on raw x_t; each GRU column receives pure 6D oracle cue memory."""
    def __init__(self, d_in=128, n_hyper=38, d_hid=32, lr=1e-2, signal="1bit_rl", col_batch=16, n_passes=1, seed=0):
        self.n_passes = int(n_passes)
        super().__init__(d_in=d_in, n_hyper=n_hyper, d_hid=d_hid, r_rank=3, lr=lr, signal=signal, col_batch=col_batch, seed=seed)

    def _get_col(self, h):
        if self.cols[h] is None:
            torch.manual_seed(self._seed_base + h)
            c = BatchedGRUColumn(6, self.d_hid, 2)
            self.cols[h] = c
            self.opts[h] = torch.optim.Adam(c.parameters(), lr=self.lr)
        return self.cols[h], self.opts[h]

    def _flush_col(self, h_a):
        buf = self._bufs[h_a]
        if not buf:
            return
        self._bufs[h_a] = []
        col, opt = self._get_col(h_a)
        B = len(buf)
        T_max = max(item[0].shape[0] for item in buf)
        S = torch.zeros(T_max, B, 6, dtype=torch.float32)
        t_decs = torch.zeros(B, dtype=torch.long)
        tgts = torch.zeros(B, dtype=torch.long)
        for bi, (o_seq, td, tg) in enumerate(buf):
            S[: o_seq.shape[0], bi] = o_seq
            t_decs[bi] = td
            tgts[bi] = tg

        col.train()
        with torch.enable_grad():
            if self.signal == "ce":
                for _ in range(self.n_passes):
                    opt.zero_grad(set_to_none=True)
                    lg, _ = col.forward_at_tdec(S, t_decs)
                    loss = F.cross_entropy(lg, tgts)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(col.parameters(), 1.0)
                    opt.step()
            else:
                with torch.no_grad():
                    lg0, v0 = col.forward_at_tdec(S, t_decs)
                    d0 = torch.distributions.Categorical(logits=lg0)
                    acts = d0.sample()
                    old_lp = d0.log_prob(acts)
                    rews = (acts == tgts).float() * 2.0 - 1.0
                    adv = rews - v0
                    if B >= 4:
                        adv = (adv - adv.mean()) / adv.std().clamp(min=0.25)
                for _ in range(self.n_passes):
                    opt.zero_grad(set_to_none=True)
                    lg, v = col.forward_at_tdec(S, t_decs)
                    dist = torch.distributions.Categorical(logits=lg)
                    lp = dist.log_prob(acts)
                    ratio = torch.exp(lp - old_lp)
                    p_loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
                    v_loss = 0.5 * F.mse_loss(v, rews)
                    loss = p_loss + v_loss - 0.015 * dist.entropy().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(col.parameters(), 1.0)
                    opt.step()

    def train_stream_oracle(self, rules, n_eps):
        for _ in range(n_eps):
            seq, o_seq, tgt, td = generate_multirule_128d_with_oracle(rules, d_in=self.d_in, distractor_amp=2.65)
            sq = seq[:, 0]
            cues = self._detect_first_cue_and_all(sq.numpy(), td, train=True)
            h_a, routed = self._route(cues, train=True)
            if not routed:
                continue
            h_home = self._home_column(cues, h_a)
            if h_home == h_a:
                self._bufs[h_a].append((o_seq, td, int(tgt[0].item())))
                self.ep_count[h_a] += 1
                self._update_router(cues, h_home)
                if len(self._bufs[h_a]) >= self.col_batch:
                    self._flush_col(h_a)
            else:
                self._update_router(cues, h_home)
        for h_i in range(self.H):
            if self._bufs[h_i]:
                self._flush_col(h_i)

    def eval_stream_oracle(self, rules, n_eval=800):
        corr = 0
        with torch.no_grad():
            for _ in range(n_eval):
                seq, o_seq, tgt, td = generate_multirule_128d_with_oracle(rules, d_in=self.d_in, distractor_amp=2.65)
                sq = seq[:, 0]
                cues = self._detect_first_cue_and_all(sq.numpy(), td, train=False)
                h_a, _ = self._route(cues, train=False)
                if self.cols[h_a] is None:
                    corr += int(0 == int(tgt[0].item()))
                    continue
                col = self.cols[h_a]
                col.eval()
                lg, _ = col.forward_at_tdec(o_seq.unsqueeze(1), torch.tensor([td], dtype=torch.long))
                corr += int(int(lg[0].argmax().item()) == int(tgt[0].item()))
        return 100.0 * corr / n_eval


def worker_b1b(args):
    tag, mult, sig, h, lr, B, npa, seed, n_eval = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    rules = make_multirule_128d_bank(n_rules=8, d_in=128, seed=seed)
    m = RoutedGRUOracleMemory(128, n_hyper=38, d_hid=h, lr=lr, signal=sig, col_batch=B, n_passes=npa, seed=seed)
    m.train_stream_oracle(rules, 4800 * mult)
    acc = m.eval_stream_oracle(rules, n_eval=n_eval)
    return {"tag": tag, "mult": mult, "signal": sig, "seed": seed, "acc": round(acc, 2), "wall_s": round(time.time() - t0, 1)}


def main():
    t0 = time.time()
    tune_seeds = [9501, 9502, 9503]
    blind_seeds = list(range(11001, 11006))
    print("=" * 116, flush=True)
    print("PRE-REGISTERED TEST B1b: gru_cols + ORACLE CUE MEMORY (n=5 BLIND 11001..11005, 1x & 16x, 800-TRIAL)", flush=True)
    print("=" * 116, flush=True)

    # Tune (h, lr, B) on 9501..9503 AT 1x so GRU+Oracle gets its best possible 1x accuracy!
    tune_rl = [
        ("rl_h32_lr1e2_B8",  32, 1e-2, 8,  1),
        ("rl_h32_lr2e2_B16", 32, 2e-2, 16, 2),
        ("rl_h64_lr1e2_B16", 64, 1e-2, 16, 2),
        ("rl_h64_lr6e3_B32", 64, 6e-3, 32, 2),
    ]
    tune_ce = [
        ("ce_h32_lr1e2_B8",  32, 1e-2, 8,  1),
        ("ce_h32_lr2e2_B16", 32, 2e-2, 16, 1),
        ("ce_h64_lr1e2_B16", 64, 1e-2, 16, 1),
        ("ce_h64_lr2e2_B8",  64, 2e-2, 8,  1),
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        tjobs = [(nm, 1, "1bit_rl", h, lr, B, npa, s, 400) for nm, h, lr, B, npa in tune_rl for s in tune_seeds]
        tjobs += [(nm, 1, "ce",     h, lr, B, npa, s, 400) for nm, h, lr, B, npa in tune_ce for s in tune_seeds]
        tres = list(ex.map(worker_b1b, tjobs))

        def pick(cfgs):
            best_c, best_m = None, -1.0
            for c in cfgs:
                accs = [r["acc"] for r in tres if r["tag"] == c[0]]
                mu = float(np.mean(accs))
                print(f"  [TUNE 1x] {c[0]:18s} -> {mu:5.2f}% ({accs})", flush=True)
                if mu > best_m:
                    best_m, best_c = mu, c
            return best_c

        win_rl = pick(tune_rl)
        win_ce = pick(tune_ce)
        print(f"  Selected RL: {win_rl[0]} | Selected CE: {win_ce[0]}", flush=True)

        jobs = []
        for mult in [16, 1]:
            for s in blind_seeds:
                jobs.append((f"oracle_1bit_rl_noreplay_{mult}x", mult, "1bit_rl", win_rl[1], win_rl[2], win_rl[3], win_rl[4], s, 800))
                jobs.append((f"oracle_1bit_rl_replay4_{mult}x",  mult, "1bit_rl", win_rl[1], win_rl[2], win_rl[3], 4,         s, 800))
                jobs.append((f"oracle_ce_noreplay_{mult}x",       mult, "ce",      win_ce[1], win_ce[2], win_ce[3], 1,         s, 800))
                jobs.append((f"oracle_ce_replay4_{mult}x",        mult, "ce",      win_ce[1], win_ce[2], win_ce[3], 4,         s, 800))
        rows = list(ex.map(worker_b1b, jobs))

    s2_v33 = json.loads((ROOT / "results" / "v33_8rule_and_gru_sweep_blind11001.json").read_text(encoding="utf-8"))
    v33_1x_5 = s2_v33["v33_H38_curve"]["4800"]["per_unit"][:5]
    v33_mean5 = float(np.mean(v33_1x_5))

    summary, paired = {}, {}
    for arm in ["noreplay", "replay4"]:
        summary[arm] = {}
        for sig in ["1bit_rl", "ce"]:
            summary[arm][sig] = {}
            for mult in [1, 16]:
                tg = f"oracle_{sig}_{arm}_{mult}x"
                rr = sorted([r for r in rows if r["tag"] == tg], key=lambda x: x["seed"])
                arr = [r["acc"] for r in rr]
                summary[arm][sig][f"{mult}x"] = summarize_exact_t(arr)
                paired[tg] = paired_tests(v33_1x_5, arr)
    ht = holm_bonferroni({k: v["p_paired_t"] for k, v in paired.items()})
    hs = holm_bonferroni({k: v["p_signflip"] for k, v in paired.items()})
    for k in paired:
        paired[k]["p_t_holm"], paired[k]["p_sf_holm"] = ht[k], hs[k]

    print(f"\n--- TEST B1b SUMMARY (v3.3 1x on same 5 seeds = {v33_mean5:.2f}%) ---", flush=True)
    for arm in ["noreplay", "replay4"]:
        for sig in ["1bit_rl", "ce"]:
            for mult in [1, 16]:
                tg = f"oracle_{sig}_{arm}_{mult}x"
                st, pt = summary[arm][sig][f"{mult}x"], paired[tg]
                print(f"  [{tg:30s}] {st['mean']:5.2f}% (+/-{st['std']:4.2f}%, worst={st['min']:5.2f}%, CI {st['t_ci95']}) | vs v3.3 1x: {pt['mean_diff']:+5.2f}% p_t_holm={pt['p_t_holm']:.2e}", flush=True)

    best_1x_rl_no = summary["noreplay"]["1bit_rl"]["1x"]["mean"]
    best_1x_rl_r4 = summary["replay4"]["1bit_rl"]["1x"]["mean"]
    best_1x_ce_no = summary["noreplay"]["ce"]["1x"]["mean"]
    best_1x_ce_r4 = summary["replay4"]["ce"]["1x"]["mean"]
    dec_rl_no = "ADVANTAGE_IS_LEARNING_WHAT_TO_LATCH" if (v33_mean5 - best_1x_rl_no) <= 3.0 else "DENDRITIC_RULE_ADDS_EFFICIENCY_BEYOND_MEMORY"
    dec_rl_r4 = "ADVANTAGE_IS_LEARNING_WHAT_TO_LATCH" if (v33_mean5 - best_1x_rl_r4) <= 3.0 else "DENDRITIC_RULE_ADDS_EFFICIENCY_BEYOND_MEMORY"
    dec_ce_no = "ADVANTAGE_IS_LEARNING_WHAT_TO_LATCH" if (v33_mean5 - best_1x_ce_no) <= 3.0 else "DENDRITIC_RULE_ADDS_EFFICIENCY_BEYOND_MEMORY"
    dec_ce_r4 = "ADVANTAGE_IS_LEARNING_WHAT_TO_LATCH" if (v33_mean5 - best_1x_ce_r4) <= 3.0 else "DENDRITIC_RULE_ADDS_EFFICIENCY_BEYOND_MEMORY"

    print(f"\nPRE-REGISTERED TEST B1b DECISION (threshold = 3.0 pts vs v3.3 1x {v33_mean5:.2f}%):", flush=True)
    print(f"  1-bit RL online   1x = {best_1x_rl_no:5.2f}% (gap {v33_mean5-best_1x_rl_no:+5.2f}%) -> {dec_rl_no}", flush=True)
    print(f"  1-bit RL 4-pass   1x = {best_1x_rl_r4:5.2f}% (gap {v33_mean5-best_1x_rl_r4:+5.2f}%) -> {dec_rl_r4}", flush=True)
    print(f"  CE online         1x = {best_1x_ce_no:5.2f}% (gap {v33_mean5-best_1x_ce_no:+5.2f}%) -> {dec_ce_no}", flush=True)
    print(f"  CE 4-pass         1x = {best_1x_ce_r4:5.2f}% (gap {v33_mean5-best_1x_ce_r4:+5.2f}%) -> {dec_ce_r4}", flush=True)

    out = {
        "model_ref": "v3.3 (v3.2 minus SST)",
        "blind_seeds": blind_seeds,
        "selected_rl": win_rl[0],
        "selected_ce": win_ce[0],
        "v33_1x_5seed": summarize_exact_t(v33_1x_5),
        "oracle_gru_800eval": summary,
        "paired_vs_v33_1x": paired,
        "decisions": {
            "1bit_rl_noreplay": dec_rl_no, "1bit_rl_replay4": dec_rl_r4,
            "ce_noreplay": dec_ce_no, "ce_replay4": dec_ce_r4,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = ROOT / "results" / "v33_test_b1b_gru_oracle_memory_blind11001.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Test B1b results in {out['elapsed_s']}s to {out_p}", flush=True)


if __name__ == "__main__":
    main()
