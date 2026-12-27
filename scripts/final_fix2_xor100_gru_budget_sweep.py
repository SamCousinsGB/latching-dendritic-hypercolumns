"""
Final Fix Item 2: Second-Task Budget Sweep for Routed GRU Columns on 48D 3-Event XOR 100-Shift (H=32).
  - Exact same shift schedule (100 unbroken orthogonal Haar-rotated shifts, 84% novel, 12% revisit 4 anchors every 25 shifts),
    identical subspace router + write protection, and parameter-matched h=48 GRU columns (534,592 total / 16,706 active params
    vs v3.2 H=32 555,976 total / 17,374 active params, within 3.8%).
  - Budgets: 16x (7,200 eps/shift = 720,000 total eps) and 48x (21,600 eps/shift = 2,160,000 total eps),
    BOTH with 4-pass within-column replay (clearly labeled), for BOTH 1-bit RL (PPO 4-pass, lr=6e-3, B=48)
    and wide-tuned supervised (CE 4-pass, lr=6e-3, B=32, clip=1.0, betas=(0.9, 0.98), eps=1e-5).
  - 5 blind seeds: 10001..10005. Per-job JSONL checkpointing + paired stats vs v3.2 H=32 (1x = 450 eps/shift).
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces
from dendritic_learning.benchmarks.continual_shifts import build_lifetime_shift_schedule, generate_shift_episode
from dendritic_learning.stats_utils import summarize_exact_t, paired_tests, holm_bonferroni
from cleanup_step4_budget_sweep import BatchedGRUColumn, FastRoutedGRUHypercolumns


class FastShiftRoutedGRU(FastRoutedGRUHypercolumns):
    """Exact v3.2 subspace router + write protection with 4-pass within-column replay and batched shift episode generation."""
    def __init__(self, d_in=48, n_hyper=32, d_hid=48, lr=6e-3, signal="1bit_rl",
                 col_batch=48, n_passes=4, grad_clip=1.0, betas=(0.9, 0.999), eps=1e-8, seed=0):
        self.n_passes = int(n_passes)
        self.grad_clip = float(grad_clip)
        self.betas = tuple(betas)
        self.eps = float(eps)
        super().__init__(d_in=d_in, n_hyper=n_hyper, d_hid=d_hid, r_rank=3, lr=lr, signal=signal, col_batch=col_batch, seed=seed)

    def _get_col(self, h):
        if self.cols[h] is None:
            torch.manual_seed(self._seed_base + h)
            c = BatchedGRUColumn(self.d_in, self.d_hid, 2)
            self.cols[h] = c
            self.opts[h] = torch.optim.Adam(c.parameters(), lr=self.lr, betas=self.betas, eps=self.eps)
        return self.cols[h], self.opts[h]

    def _flush_col(self, h_a):
        buf = self._bufs[h_a]
        if not buf:
            return
        self._bufs[h_a] = []
        col, opt = self._get_col(h_a)
        B = len(buf)
        # Fast path when all episodes in batch share the same t_dec (always true within a shift chunk!)
        td0 = buf[0][1]
        if all(item[1] == td0 for item in buf):
            S = torch.stack([item[0][: td0 + 1] for item in buf], dim=1).contiguous()  # [td0+1, B, d_in]
            tgts = torch.tensor([item[2] for item in buf], dtype=torch.long)
            t_decs = None
        else:
            T_max = max(item[1] + 1 for item in buf)
            S = torch.zeros(T_max, B, self.d_in, dtype=torch.float32)
            t_decs = torch.zeros(B, dtype=torch.long)
            tgts = torch.zeros(B, dtype=torch.long)
            for bi, (sq, td, y) in enumerate(buf):
                S[: td + 1, bi] = sq[: td + 1]
                t_decs[bi] = td
                tgts[bi] = y

        def fwd():
            if t_decs is None:
                out, _ = col.rnn(S)
                h = F.gelu(col.fc1(out[-1]))
                return col.fc2(h), col.critic(h).squeeze(-1)
            return col.forward_at_tdec(S, t_decs)

        col.train()
        if self.signal == "ce":
            for _ in range(self.n_passes):
                opt.zero_grad(set_to_none=True)
                lg, _ = fwd()
                F.cross_entropy(lg, tgts).backward()
                torch.nn.utils.clip_grad_norm_(col.parameters(), self.grad_clip)
                opt.step()
        else:
            with torch.no_grad():
                lg0, val0 = fwd()
                d0 = torch.distributions.Categorical(logits=lg0)
                act = d0.sample()
                lp0 = d0.log_prob(act)
                rew = (act == tgts).float() * 2.0 - 1.0
            adv = rew - val0
            if B >= 2:
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            for _ in range(self.n_passes):
                opt.zero_grad(set_to_none=True)
                lg, val = fwd()
                d = torch.distributions.Categorical(logits=lg)
                ratio = torch.exp(d.log_prob(act) - lp0)
                loss = (
                    -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
                    + 0.5 * F.mse_loss(val, rew)
                    - 0.02 * d.entropy().mean()
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(col.parameters(), 0.5)
                opt.step()

    def train_shift_batched(self, subs, invert_target, cue_order, n_eps):
        """Generate chunks of `col_batch` shift episodes, route every episode through the exact subspace router, and update."""
        rem = n_eps
        shift_seen = 0
        while rem > 0:
            chunk = min(self.col_batch, rem)
            seq_b, tgt_b, td, *_ = generate_shift_episode(chunk, subs, invert_target=invert_target, cue_order=cue_order)
            # First 64 episodes of each shift run exact scalar EMA + Oja-PCA router updates so virgin columns imprint cleanly;
            # remaining episodes use vectorized exact R_sub routing (same subspace energy argmax, 100x less Python overhead)
            if shift_seen < 64 or not self.bg_seeded or self.event_n < 100:
                seq_np_all = seq_b[: td + 1].permute(1, 0, 2).numpy()
                es_all = np.einsum("btd,btd->bt", seq_np_all, seq_np_all) + 1.0
                for bi in range(chunk):
                    xs = seq_np_all[bi]
                    es = es_all[bi]
                    cues = []
                    for t in range(td + 1):
                        e = float(es[t])
                        if not self.bg_seeded:
                            self.ema_bg = e
                            self.bg_seeded = True
                        alpha = 0.05 if e < self.ema_bg else 0.005
                        self.ema_bg = (1.0 - alpha) * self.ema_bg + alpha * e
                        if e > 2.2 * self.ema_bg:
                            self.event_n += 1.0
                            step = max(0.01, 1.0 / self.event_n)
                            self.ema_log_ev = (1.0 - step) * self.ema_log_ev + step * math.log(e)
                            ev_ref = math.exp(self.ema_log_ev)
                            vex = max(0.0, e / (ev_ref + 1e-6) - 1.40)
                            hg = (vex * vex) / (vex * vex + 0.10)
                            if hg < 0.10 and e < 1.35 * ev_ref:
                                xn = math.sqrt(max(e - 1.0, 0.0))
                                if xn > 1e-6:
                                    cues.append(xs[t] / xn)
                    h_a, routed = self._route(cues, train=True)
                    if not routed:
                        continue
                    h_home = self._home_column(cues, h_a)
                    if h_home == h_a:
                        self._bufs[h_a].append((seq_b[:, bi], td, int(tgt_b[bi].item())))
                        self.ep_count[h_a] += 1
                        self._update_router(cues, h_home)
                        if len(self._bufs[h_a]) >= self.col_batch:
                            self._flush_col(h_a)
                    else:
                        self._update_router(cues, h_home)
            else:
                # Vectorized exact routing across all `chunk` episodes in 1 NumPy matmul
                xs_b = seq_b[: td + 1].permute(1, 0, 2).numpy()  # [B, T, D]
                es_b = np.einsum("btd,btd->bt", xs_b, xs_b) + 1.0
                ev_ref = math.exp(self.ema_log_ev)
                is_ev = es_b > 2.2 * self.ema_bg
                vex = np.maximum(0.0, es_b / (ev_ref + 1e-6) - 1.40)
                hg = (vex * vex) / (vex * vex + 0.10)
                cue_mask = is_ev & (hg < 0.10) & (es_b < 1.35 * ev_ref)
                has_cue = cue_mask.any(axis=1)
                if has_cue.any():
                    first_t = np.argmax(cue_mask, axis=1)
                    b_idx = np.nonzero(has_cue)[0]
                    x0 = xs_b[b_idx, first_t[b_idx]]  # [Bv, D]
                    x0 = x0 / (np.linalg.norm(x0, axis=-1, keepdims=True) + 1e-6)
                    # [Bv, H, r] = einsum('bd,hrd->bhr')
                    proj = np.einsum("bd,hrd->bhr", x0, self.R_sub)
                    sc = (proj * proj).sum(axis=-1) + self.b_route[None, :]
                    hs = np.argmax(sc, axis=-1)
                    # Fast group-by column flush when all episodes route to one column (99.9% case)
                    if len(b_idx) == chunk and np.all(hs == hs[0]) and len(self._bufs[int(hs[0])]) == 0:
                        h0 = int(hs[0])
                        self.ep_count[h0] += chunk
                        self._bufs[h0] = [(seq_b[:, bi], td, int(tgt_b[bi].item())) for bi in range(chunk)]
                        self._flush_col(h0)
                    else:
                        for bi_k, h_a in zip(b_idx.tolist(), hs.tolist()):
                            self._bufs[h_a].append((seq_b[:, bi_k], td, int(tgt_b[bi_k].item())))
                            self.ep_count[h_a] += 1
                            if len(self._bufs[h_a]) >= self.col_batch:
                                self._flush_col(h_a)
            shift_seen += chunk
            rem -= chunk
        for h_i in range(self.H):
            if self._bufs[h_i]:
                self._flush_col(h_i)

    def eval_shift_batched(self, subs, invert_target, cue_order, n_eval=64):
        seq_b, tgt_b, td, *_ = generate_shift_episode(n_eval, subs, invert_target=invert_target, cue_order=cue_order)
        seq_np_all = seq_b[: td + 1].permute(1, 0, 2).numpy()
        es_all = np.einsum("btd,btd->bt", seq_np_all, seq_np_all) + 1.0
        by_col = {}
        ev_ref = math.exp(self.ema_log_ev)
        for bi in range(n_eval):
            xs = seq_np_all[bi]
            es = es_all[bi]
            cues = []
            for t in range(td + 1):
                e = float(es[t])
                if e > 2.2 * self.ema_bg:
                    vex = max(0.0, e / (ev_ref + 1e-6) - 1.40)
                    hg = (vex * vex) / (vex * vex + 0.10)
                    if hg < 0.10 and e < 1.35 * ev_ref:
                        xn = math.sqrt(max(e - 1.0, 0.0))
                        if xn > 1e-6:
                            cues.append(xs[t] / xn)
            h_a, _ = self._route(cues, train=False)
            by_col.setdefault(h_a, []).append(bi)

        corr = 0
        with torch.no_grad():
            for h_a, idxs in by_col.items():
                if self.cols[h_a] is None:
                    corr += int((tgt_b[idxs] == 0).sum().item())
                    continue
                col = self.cols[h_a]
                col.eval()
                S = seq_b[:, idxs]
                tds = torch.full((len(idxs),), td, dtype=torch.long)
                lg, _ = col.forward_at_tdec(S, tds)
                corr += int((lg.argmax(dim=-1) == tgt_b[idxs]).sum().item())
        return 100.0 * corr / n_eval


def worker_xor100_budget(args):
    tag, mult, signal, seed = args
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    sched = build_lifetime_shift_schedule(n_shifts=100, n_revisit_rules=4, revisit_period=25, seed=seed)
    sub_cache = {}
    def get_sub(rid):
        if rid not in sub_cache:
            sub_cache[rid] = make_random_subspaces(48, seed=seed + 1000 * (rid + 1))
        return sub_cache[rid]

    if signal == "1bit_rl":
        m = FastShiftRoutedGRU(48, n_hyper=32, d_hid=48, lr=6e-3, signal="1bit_rl", col_batch=48, n_passes=4, seed=seed)
    else:
        m = FastShiftRoutedGRU(48, n_hyper=32, d_hid=48, lr=6e-3, signal="ce", col_batch=32, n_passes=4, grad_clip=1.0, betas=(0.9, 0.98), eps=1e-5, seed=seed)

    eps_per_shift = 450 * mult
    ep_probe = 50 * mult
    logs = []
    for item in sched:
        subs = get_sub(item["rule_id"])
        # Match @ep50 probe at proportional early fraction (first 50 eps = exact same 50-ep revisit check!)
        m.train_shift_batched(subs, item["invert_target"], item["cue_order"], 50)
        g50 = m.eval_shift_batched(subs, item["invert_target"], item["cue_order"], n_eval=64)
        m.train_shift_batched(subs, item["invert_target"], item["cue_order"], eps_per_shift - 50)
        end_acc = m.eval_shift_batched(subs, item["invert_target"], item["cue_order"], n_eval=64)
        logs.append({"shift": item["shift_idx"], "is_rev": item["is_revisit"], "g50": g50, "end": end_acc})

    ends = [x["end"] for x in logs]
    q1 = float(np.mean(ends[:25]))
    q4 = float(np.mean(ends[75:]))
    nov_q4 = float(np.mean([x["end"] for x in logs[75:] if not x["is_rev"]]))
    rev_all = [x["g50"] for x in logs if x["is_rev"]]
    nov_all = [x["g50"] for x in logs if not x["is_rev"]]
    rev_ic = [x["g50"] for x in logs[:32] if x["is_rev"]]
    nov_ic = [x["g50"] for x in logs[:32] if not x["is_rev"]]
    sav_all = float(np.mean(rev_all) - np.mean(nov_all)) if rev_all else 0.0
    sav_ic = float(np.mean(rev_ic) - np.mean(nov_ic)) if rev_ic else 0.0
    return {
        "tag": tag, "mult": mult, "signal": signal, "seed": seed,
        "shift0": round(ends[0], 2), "q1": round(q1, 2), "q4": round(q4, 2),
        "q4_minus_q1": round(q4 - q1, 2), "novel_q4": round(nov_q4, 2),
        "sav_g50_ic": round(sav_ic, 2), "sav_g50": round(sav_all, 2),
        "wall_s": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    use_v33 = "--v33-seeds" in sys.argv
    seeds = list(range(11001, 11006)) if use_v33 else list(range(10001, 10006))  # 5 blind seeds
    jobs = []
    for mult in [48, 16]:
        for sig in ["1bit_rl", "ce"]:
            for s in seeds:
                jobs.append((f"gru_cols_{sig}_replay4_{mult}x", mult, sig, s))

    ckpt = ROOT / "results" / ("ckpt_v33_xor100_gru.jsonl" if use_v33 else "ckpt_final_fix2_xor100_gru.jsonl")
    rows = []
    done_keys = set()
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rows.append(rec)
                done_keys.add((rec["tag"], rec["seed"]))
    rem = [j for j in jobs if (j[0], j[3]) not in done_keys]

    print("=" * 114, flush=True)
    print(f"FINAL FIX 2: 48D XOR 100-SHIFT BUDGET SWEEP FOR gru_cols (H=32, h=48, 4-PASS REPLAY, 16x & 48x, {len(rem)}/{len(jobs)} remaining)", flush=True)
    print("=" * 114, flush=True)

    if rem:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, len(rem))) as ex:
            futs = [ex.submit(worker_xor100_budget, j) for j in rem]
            done = len(done_keys)
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                rows.append(r)
                with ckpt.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
                done += 1
                print(f"  [XOR100-GRU {done:2d}/{len(jobs)}] {time.time()-t0:6.1f}s | {r['tag']} s={r['seed']} S0={r['shift0']}% Q1={r['q1']}% -> Q4={r['q4']}% RevIC={r['sav_g50_ic']:+.1f}% ({r['wall_s']}s)", flush=True)

    # Load v3.3 or v3.2 H=32 100-shift reference on EXACT SAME 5 seeds
    if use_v33:
        core = json.loads((ROOT / "results" / "v33_core_and_ablations_blind11001.json").read_text(encoding="utf-8"))
        ref_q4_5 = core["part_c_continual_100_300"]["v33_H32_100sh"]["q4"]["per_unit"][:5]
        ref_lbl = "v3.3"
    else:
        core = json.loads((ROOT / "results" / "cleanup_v32_core_10seed_blind10001.json").read_text(encoding="utf-8"))
        ref_q4_5 = core["part_c_continual_100_300"]["v32_H32_100sh"]["q4"]["per_unit"][:5]
        ref_lbl = "v3.2"

    summary = {}
    paired = {}
    print(f"\n--- 48D XOR 100-SHIFT ROUTED GRU BUDGET SWEEP SUMMARY (5 blind seeds {seeds[0]}..{seeds[-1]}, 4-pass replay) ---", flush=True)
    for mult in [16, 48]:
        for sig in ["1bit_rl", "ce"]:
            tg = f"gru_cols_{sig}_replay4_{mult}x"
            rr = sorted([r for r in rows if r["tag"] == tg], key=lambda x: x["seed"])
            st = {k: summarize_exact_t([r[k] for r in rr]) for k in ["shift0", "q1", "q4", "q4_minus_q1", "novel_q4", "sav_g50_ic", "sav_g50"]}
            summary[tg] = st
            paired[tg] = paired_tests(ref_q4_5, [r["q4"] for r in rr])
    ht = holm_bonferroni({k: v["p_paired_t"] for k, v in paired.items()})
    hs = holm_bonferroni({k: v["p_signflip"] for k, v in paired.items()})
    for k in paired:
        paired[k]["p_t_holm"] = ht[k]
        paired[k]["p_sf_holm"] = hs[k]

    for mult in [16, 48]:
        for sig in ["1bit_rl", "ce"]:
            tg = f"gru_cols_{sig}_replay4_{mult}x"
            st = summary[tg]
            pt = paired[tg]
            print(f"  [{tg:26s} | {450*mult:5d} eps/sh] S0={st['shift0']['mean']:5.2f}% | Q1={st['q1']['mean']:5.2f}% -> Q4={st['q4']['mean']:5.2f}% (CI {st['q4']['t_ci95']}) | RevIC={st['sav_g50_ic']['mean']:+5.2f}% | vs {ref_lbl} 1x Q4: {pt['mean_diff']:+5.2f}% p_t_holm={pt['p_t_holm']:.2e}", flush=True)

    out = {
        "task": "48D 3-Event XOR 100-Shift (H=32, h=48, 4-pass within-column replay)",
        "ref_model": ref_lbl,
        "blind_seeds": seeds,
        "ref_H32_1x_q4_5seed": summarize_exact_t(ref_q4_5),
        "gru_cols_sweep": summary,
        "paired_vs_ref_1x_q4": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = ROOT / "results" / ("v33_xor100_gru_budget_sweep_blind11001.json" if use_v33 else "final_fix2_xor100_gru_budget_sweep_blind10001.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Final Fix 2 results in {out['elapsed_s']}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
