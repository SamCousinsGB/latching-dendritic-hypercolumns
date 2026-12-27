import gc
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from dendritic_learning import (
    HierarchicalDendriticCircuit,
    generate_streaming_episode,
    make_random_subspaces,
)
from dendritic_learning.benchmarks.tmaze_cue_accum import (
    generate_tmaze_episode,
    make_tmaze_subspaces,
)
from dendritic_learning.models.fast_cpp_backend import run_episode_cpp
from dendritic_learning.models.online_baselines import (
    EPropALIFBaseline,
    SnAp1GRUBaseline,
    TunedRecurrentBaseline,
    train_ppo_recurrent,
)
from test_biophysical_proofs import audit_model_memory_bytes, get_process_rss_bytes

torch.set_num_threads(8)


def measure_autograd_saved_bytes(fn):
    """Exact CPU/GPU measurement of tensors saved by PyTorch autograd for backward()."""
    saved_ids = set()
    total_bytes = [0]

    def pack(t):
        tid = t.data_ptr()
        if tid not in saved_ids:
            saved_ids.add(tid)
            total_bytes[0] += t.numel() * t.element_size()
        return t

    def unpack(t):
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = fn()
    return out, total_bytes[0]


def benchmark_profiled_memory_crossover():
    """
    Replaces analytical formulas with EXACT PyTorch autograd saved-tensor hooks + persistent
    tensor accounting + OS RSS (at T=1,000..5,000 where RSS delta rises above interpreter baseline)
    across T = 16, 130, 560, 1000, 2000, 5000 for:
      - v2 Dendritic O(1) online training (bool-masked 419.6 KiB / current fp32 559.6 KiB)
      - e-prop ALIF O(1) online training (527.1 KiB)
      - Full-BPTT GRU-26K O(T) training (exact saved-tensor hook at M=1 and B=48!)
      - TBPTT(K=20) GRU-26K bounded-window training (exact saved-tensor hook!)
    """
    print("=" * 116, flush=True)
    print("PART 1: EXACT SAVED-TENSOR HOOK + PERSISTENT MEMORY + OS RSS CROSSOVER (T = 16 .. 5,000)", flush=True)
    print("=" * 116, flush=True)

    rows = []
    for T in [16, 130, 560, 1000, 2000, 5000]:
        gc.collect()
        # 1. v2 Dendritic (M=1, online training, 0 B autograd tape)
        m_v2 = HierarchicalDendriticCircuit(M=1, d_in=48, mode="full", device="cpu")
        x1 = torch.randn(1, 48)
        targ = torch.tensor([1], dtype=torch.long)
        t0 = time.time()
        with torch.no_grad():
            for t in range(T):
                is_dec = (t == T - 1)
                m_v2.step(x1, neuromod_reset=None, is_decision=is_dec, train=True)
                if is_dec:
                    m_v2.apply_dopamine(targ, sleep_interval=10**9)
        dt_v2 = time.time() - t0
        v2_fp32_b = audit_model_memory_bytes(m_v2)["total_persistent_bytes"]
        v2_bool_b = v2_fp32_b - (m_v2.W2_mask.numel() * 4 + m_v2.B1_mask.numel() * 4 - m_v2.W2_mask.numel() * 1)
        del m_v2
        gc.collect()

        # 2. e-prop ALIF (M=1, d_rec=160, 0 B autograd tape)
        m_ep = EPropALIFBaseline(M=1, d_in=48, d_rec=160, device="cpu")
        ep_struct_b = sum(
            v.numel() * v.element_size() for v in vars(m_ep).values() if isinstance(v, torch.Tensor)
        )
        del m_ep
        gc.collect()

        # 3. Full-BPTT GRU-26K (exact autograd saved-tensor hook at M=1 AND B=48 + OS RSS at B=48)
        net_gru = TunedRecurrentBaseline(kind="gru", d_in=48, d_hid=64)
        gru_base_b = net_gru.count_params() * 4 * 3  # weights + Adam m + v
        seq_1 = torch.randn(T, 1, 48)
        targ_1 = torch.randint(0, 2, (1,))
        with torch.enable_grad():
            (lg1, _, _), bptt_hook_m1_b = measure_autograd_saved_bytes(
                lambda: net_gru.forward_episode(seq_1, T - 1, tbptt_k=None, reset_episode=True)
            )
            F.cross_entropy(lg1, targ_1).backward()

        seq_b = torch.randn(T, 48, 48)
        targ_b = torch.randint(0, 2, (48,))
        opt = torch.optim.Adam(net_gru.parameters(), lr=1e-2)
        gc.collect()
        rss0 = get_process_rss_bytes()
        t0 = time.time()
        with torch.enable_grad():
            opt.zero_grad(set_to_none=True)
            (lg, _, _), bptt_hook_b48_b = measure_autograd_saved_bytes(
                lambda: net_gru.forward_episode(seq_b, T - 1, tbptt_k=None, reset_episode=True)
            )
            rss_peak_bptt = max(0, get_process_rss_bytes() - rss0)
            F.cross_entropy(lg, targ_b).backward()
            rss_peak_bptt = max(rss_peak_bptt, max(0, get_process_rss_bytes() - rss0))
            opt.step()
        dt_bptt = time.time() - t0
        del net_gru, opt, seq_1, seq_b
        gc.collect()

        # 4. TBPTT(K=20) GRU-26K (exact autograd saved-tensor hook at M=1 and B=48)
        net_tb = TunedRecurrentBaseline(kind="gru", d_in=48, d_hid=64)
        seq_1 = torch.randn(T, 1, 48)
        with torch.enable_grad():
            (lg1, _, _), tbptt_hook_m1_b = measure_autograd_saved_bytes(
                lambda: net_tb.forward_episode(seq_1, T - 1, tbptt_k=20, reset_episode=True)
            )
            F.cross_entropy(lg1, targ_1).backward()
        del net_tb, seq_1
        gc.collect()

        row = {
            "T": T,
            "v2_bool_kib": round(v2_bool_b / 1024.0, 1),
            "v2_fp32_kib": round(v2_fp32_b / 1024.0, 1),
            "v2_autograd_hook_kib": 0.0,
            "v2_time_s": round(dt_v2, 3),
            "eprop_kib": round(ep_struct_b / 1024.0, 1),
            "gru_bptt_m1_total_kib": round((gru_base_b + bptt_hook_m1_b) / 1024.0, 1),
            "gru_bptt_m1_hook_kib": round(bptt_hook_m1_b / 1024.0, 1),
            "gru_tbptt_k20_m1_total_kib": round((gru_base_b + tbptt_hook_m1_b) / 1024.0, 1),
            "gru_tbptt_k20_m1_hook_kib": round(tbptt_hook_m1_b / 1024.0, 1),
            "gru_bptt_b48_hook_mb": round(bptt_hook_b48_b / (1024.0 * 1024.0), 2),
            "gru_bptt_b48_rss_delta_mb": round(rss_peak_bptt / (1024.0 * 1024.0), 2),
            "gru_bptt_b48_time_s": round(dt_bptt, 3),
        }
        rows.append(row)
        print(
            f"  T={T:5d} | v2(bool)={row['v2_bool_kib']:6.1f} KiB | e-prop={row['eprop_kib']:6.1f} KiB | "
            f"GRU-BPTT(M=1)={row['gru_bptt_m1_total_kib']:7.1f} KiB (hook={row['gru_bptt_m1_hook_kib']:6.1f}) | "
            f"TBPTT(20,M=1)={row['gru_tbptt_k20_m1_total_kib']:6.1f} KiB | "
            f"BPTT(B=48) hook={row['gru_bptt_b48_hook_mb']:5.2f} MiB (dRSS={row['gru_bptt_b48_rss_delta_mb']:5.2f} MiB)",
            flush=True,
        )
    return rows


def load_locked_n_graded():
    p = ROOT / "configs" / "protocol_v21.json"
    if p.exists():
        return int(json.loads(p.read_text(encoding="utf-8")).get("locked_v21_n_graded", 2))
    return 2


def benchmark_accuracy_past_crossover(seed=4001):
    """
    Measures ACTUAL TASK ACCURACY (not just timing) past the ~130-step memory crossover:
      1. Single-episode zero-shot delay stretch at T ~ 1,000 steps (gap 480..500) & T ~ 1,500 steps!
      2. Unbroken 100,000-step continuous multi-episode stream with ZERO state resets!
    """
    n_graded = load_locked_n_graded()
    print("\n" + "=" * 116, flush=True)
    print(f"PART 2: ACTUAL TASK ACCURACY PAST T = 1,000 STEPS & UNBROKEN 100,000-STEP ZERO-RESET STREAM (v2.1 {8-n_graded}+{n_graded}, SEED {seed})", flush=True)
    print("=" * 116, flush=True)

    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    model = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=n_graded, active_event_hab=True, mode="full", device="cpu")

    # Standard 1x training (1,500 eps)
    for _ in range(1500):
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_cpp(model, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)

    # Zero-shot evaluation at extreme horizons T ~ 16, 130 (16x), 600, 1,000, 1,500!
    horizon_results = []
    for label, gmin, gmax, n_ev in [
        ("1x (T~16)", 3, 6, 40),
        ("16x (T~130)", 50, 70, 40),
        ("T~600 (crossover)", 280, 300, 20),
        ("T~1000 (past crossover)", 480, 500, 20),
        ("T~1500 (extreme)", 730, 750, 12),
    ]:
        accs = []
        tot_steps = 0
        for _ in range(n_ev):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, min_gap=gmin, max_gap=gmax, distractor_amp=2.65)
            tot_steps += len(seq)
            accs.append(run_episode_cpp(model, seq, target, t_dec, train=False, n_threads=8))
        acc_pct = round(100.0 * sum(accs) / len(accs), 2)
        avg_T = round(tot_steps / n_ev, 1)
        horizon_results.append({"label": label, "avg_T": avg_T, "greedy_acc": acc_pct})
        print(f"  {label:26s} | avg_T={avg_T:6.1f} | v2.1 Greedy Acc = {acc_pct:5.1f}%", flush=True)

    # Unbroken 100,000-step continuous stream (zero state resets, ~6,000 consecutive episodes!)
    stream_steps = 0
    stream_accs = []
    t0 = time.time()
    while stream_steps < 100_000:
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        stream_accs.append(run_episode_cpp(model, seq, target, t_dec, train=False, n_threads=8))
        stream_steps += len(seq)
    dt_stream = time.time() - t0
    first_100 = round(100.0 * sum(stream_accs[:100]) / 100, 2)
    last_100 = round(100.0 * sum(stream_accs[-100:]) / 100, 2)
    overall = round(100.0 * sum(stream_accs) / len(stream_accs), 2)
    print(
        f"  Unbroken {stream_steps:,}-step stream ({len(stream_accs):,} episodes, 0 resets): "
        f"overall={overall:.2f}% | first100={first_100:.2f}% | last100={last_100:.2f}% ({dt_stream:.1f}s)",
        flush=True,
    )
    return {
        "extreme_horizons": horizon_results,
        "stream_100k": {
            "total_steps": stream_steps,
            "total_episodes": len(stream_accs),
            "overall_acc": overall,
            "first_100_ep_acc": first_100,
            "last_100_ep_acc": last_100,
            "elapsed_s": round(dt_stream, 2),
        },
    }


def benchmark_tmaze_community(seeds=(4001, 4002, 4003, 4004, 4005)):
    """
    Recognized community benchmark: Cue-Accumulation T-Maze (Bellec et al., 2020)
    with 4.5x delay distractors, comparing frozen v2.1 vs e-prop vs SnAp-1 vs GRU vs PPO-GRU.
    """
    n_graded = load_locked_n_graded()
    print("\n" + "=" * 116, flush=True)
    print(f"PART 3: COMMUNITY BENCHMARK - CUE-ACCUMULATION T-MAZE ({len(seeds)} FRESH BLIND SEEDS, 1x & 12x DELAY)", flush=True)
    print("=" * 116, flush=True)

    def ep_tm_1x(M, subs):
        return generate_tmaze_episode(M, subs, delay_min=6, delay_max=10, distractor_amp=2.65)

    def ep_tm_12x(M, subs):
        return generate_tmaze_episode(M, subs, delay_min=80, delay_max=120, distractor_amp=2.65)

    out = {}

    # 1. v2.1 Dendritic (1-bit RL, 0-BPTT, 0-Resets)
    v2_1, v2_12 = [], []
    for s in seeds:
        torch.manual_seed(s)
        subs = make_tmaze_subspaces(48, seed=s)
        m = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=n_graded, active_event_hab=True, mode="full", device="cpu")
        for _ in range(1500):
            seq, target, t_dec, _, _, _, _ = ep_tm_1x(16, subs)
            run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
        for fn, bucket in [(ep_tm_1x, v2_1), (ep_tm_12x, v2_12)]:
            ev = [run_episode_cpp(m, *fn(16, subs)[:3], train=False, n_threads=8) for _ in range(40)]
            bucket.append(round(100.0 * sum(ev) / len(ev), 2))
    out["v21_dendritic_3factor"] = {"1x": v2_1, "12x": v2_12, "mean_1x": round(sum(v2_1)/len(v2_1), 2), "mean_12x": round(sum(v2_12)/len(v2_12), 2)}
    print(f"  v2.1 Dendritic ({8-n_graded}+{n_graded}, 1-bit RL)   -> 1x: {out['v21_dendritic_3factor']['mean_1x']:5.1f}% | 12x delay: {out['v21_dendritic_3factor']['mean_12x']:5.1f}%", flush=True)

    # 2. Tuned GRU-26K Full-BPTT (CE) & PPO-GRU-26K (1-bit RL)
    for label, is_ppo in [("gru_26k_full_bptt_ce", False), ("ppo_gru_26k_rl", True)]:
        r1, r12 = [], []
        for s in seeds:
            torch.manual_seed(s)
            subs = make_tmaze_subspaces(48, seed=s)
            net = TunedRecurrentBaseline(kind="gru", d_in=48, d_hid=64, bias_retain=1.0)
            if is_ppo:
                train_ppo_recurrent(net, subs, ep_tm_1x, M=48, num_episodes=1500, lr=1e-2, reset_episode=True)
            else:
                opt = torch.optim.Adam(net.parameters(), lr=1e-2)
                with torch.enable_grad():
                    for _ in range(1500):
                        seq, target, t_dec, _, _, _, _ = ep_tm_1x(48, subs)
                        opt.zero_grad(set_to_none=True)
                        lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                        F.cross_entropy(lg, target).backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                        opt.step()
            net.eval()
            with torch.no_grad():
                for fn, bucket in [(ep_tm_1x, r1), (ep_tm_12x, r12)]:
                    ev = []
                    for _ in range(40):
                        seq, target, t_dec, _, _, _, _ = fn(48, subs)
                        lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
                        ev.append((lg.argmax(-1) == target).float().mean().item())
                    bucket.append(round(100.0 * sum(ev) / len(ev), 2))
        out[label] = {"1x": r1, "12x": r12, "mean_1x": round(sum(r1)/len(r1), 2), "mean_12x": round(sum(r12)/len(r12), 2)}
        print(f"  {label:34s} -> 1x: {out[label]['mean_1x']:5.1f}% | 12x delay: {out[label]['mean_12x']:5.1f}%", flush=True)

    # 3. Batched SnAp-1 (B=48 Adam, 1-bit RL & CE) and e-prop ALIF (B=48 Adam, 1-bit RL)
    for label, cls_kind, lm in [
        ("eprop_alif_rl", "eprop", "rl"),
        ("snap1_gru_rl", "snap1", "rl"),
        ("snap1_gru_ce", "snap1", "supervised"),
    ]:
        r1, r12 = [], []
        for s in seeds:
            torch.manual_seed(s)
            M = 48
            subs = make_tmaze_subspaces(48, seed=s)
            if cls_kind == "eprop":
                m = EPropALIFBaseline(M=M, d_in=48, d_rec=160, feedback_mode="symmetric", loss_mode=lm, lr=3e-3)
                pnames = ["W_in", "W_rec", "W_out", "b_out"]
                for k in pnames + ["B_fb"]:
                    w = getattr(m, k); w.copy_(w[0:1].expand_as(w))
                eye_m = (1.0 - torch.eye(160)).unsqueeze(0)
            else:
                m = SnAp1GRUBaseline(M=M, d_in=48, d_hid=64, loss_mode=lm, lr=3e-3)
                pnames = ["W_zx", "W_zh", "W_nx", "W_nh", "W_ro1", "b_ro1", "W_out", "b_out"]
                for k in pnames + ["b_z", "b_n"]:
                    w = getattr(m, k); w.copy_(w[0:1].expand_as(w))
            ms = {k: torch.zeros_like(getattr(m, k)[0]) for k in pnames}
            vs = {k: torch.zeros_like(getattr(m, k)[0]) for k in pnames}
            for ep in range(1, 1501):
                m.reset_state()
                seq, target, t_dec, _, _, _, _ = ep_tm_1x(M, subs)
                for t in range(len(seq)):
                    m.step(seq[t], is_decision=(t == t_dec), train=True)
                corr = (m.last_act == target).float()
                if lm == "supervised":
                    err_out = F.one_hot(target, 2).float() - m.last_probs
                    mod = torch.ones(M, 1, 1)
                else:
                    rew = corr * 2.0 - 1.0
                    dop = rew - rew.mean()
                    mod = (dop / (dop.std() + 1e-4)).view(M, 1, 1)
                    err_out = F.one_hot(m.last_act, 2).float() - m.last_probs
                if cls_kind == "eprop":
                    L_j = torch.bmm(m.W_out.transpose(-1, -2), err_out.unsqueeze(-1))
                    grads = {
                        "W_out": (mod * torch.bmm(err_out.unsqueeze(-1), m.z_bar.unsqueeze(1))).mean(0),
                        "b_out": (mod.squeeze(-1) * err_out).mean(0),
                        "W_in": (mod * (L_j * m.e_in)).mean(0),
                        "W_rec": (mod * (L_j * m.e_rec)).mean(0),
                    }
                else:
                    feats, rolled, ro_act, ro_slope = m._dec_cache
                    d_ro = torch.bmm(m.W_out.transpose(-1, -2), err_out.unsqueeze(-1)).squeeze(-1) * ro_slope
                    d_feat = torch.bmm(m.W_ro1.transpose(-1, -2), d_ro.unsqueeze(-1)).squeeze(-1)
                    dh = d_feat[:, :64].clone()
                    for idx_s, sh in enumerate(m.shifts):
                        df_q = d_feat[:, (idx_s + 1) * 64 : (idx_s + 2) * 64]
                        dh = dh + df_q * rolled[idx_s] + torch.roll(df_q * m.h, shifts=-sh, dims=-1)
                    dh_u = dh.unsqueeze(-1)
                    grads = {
                        "W_out": (mod * torch.bmm(err_out.unsqueeze(-1), ro_act.unsqueeze(1))).mean(0),
                        "b_out": (mod.squeeze(-1) * err_out).mean(0),
                        "W_ro1": (mod * torch.bmm(d_ro.unsqueeze(-1), feats.unsqueeze(1))).mean(0),
                        "b_ro1": (mod.squeeze(-1) * d_ro).mean(0),
                        "W_zx": (mod * (dh_u * m.J_zx)).mean(0),
                        "W_zh": (mod * (dh_u * m.J_zh)).mean(0),
                        "W_nx": (mod * (dh_u * m.J_nx)).mean(0),
                        "W_nh": (mod * (dh_u * m.J_nh)).mean(0),
                    }
                b1, b2 = 0.9, 0.999
                bc1, bc2 = 1.0 - b1 ** ep, 1.0 - b2 ** ep
                for k, g in grads.items():
                    ms[k].mul_(b1).add_(g, alpha=1.0 - b1)
                    vs[k].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    step = (ms[k] / bc1) / ((vs[k] / bc2).sqrt() + 1e-8)
                    w = getattr(m, k)
                    w.copy_(torch.clamp(w[0] + 3e-3 * step, -4.0, 4.0).unsqueeze(0).expand_as(w))
                if cls_kind == "eprop":
                    m.W_rec *= eye_m
            for fn, bucket in [(ep_tm_1x, r1), (ep_tm_12x, r12)]:
                ev = []
                for _ in range(40):
                    m.reset_state()
                    seq, target, t_dec, _, _, _, _ = fn(M, subs)
                    for t in range(len(seq)):
                        m.step(seq[t], is_decision=(t == t_dec), train=False)
                    ev.append((m.last_act == target).float().mean().item())
                bucket.append(round(100.0 * sum(ev) / len(ev), 2))
        out[label] = {"1x": r1, "12x": r12, "mean_1x": round(sum(r1)/len(r1), 2), "mean_12x": round(sum(r12)/len(r12), 2)}
        print(f"  {label:34s} -> 1x: {out[label]['mean_1x']:5.1f}% | 12x delay: {out[label]['mean_12x']:5.1f}%", flush=True)
    return out


def benchmark_long_horizon_training_and_reset_control(seed=4001):
    """
    Two targeted controls:
      A. ACTUAL LONG-HORIZON TRAINING (T ~ 260, gap=120..130, past the ~130-step memory crossover):
         Trains v2.1 (O(1) memory), GRU-26K Full-BPTT (O(T) tape), and GRU-26K TBPTT(K=20) (O(K))
         directly at long delays, measuring exact saved-tensor hook memory AND learned accuracy.
      B. SYMMETRIC RESET EVAL CONTROL (at 1x & 16x):
         Evaluates v2.1 WITH vs WITHOUT episode state resets AND GRU WITH vs WITHOUT episode resets.
    """
    n_graded = load_locked_n_graded()
    print("\n" + "=" * 116, flush=True)
    print(f"PART 4: DIRECT LONG-HORIZON TRAINING (T~260) & SYMMETRIC RESET EVAL CONTROL (v2.1 {8-n_graded}+{n_graded}, SEED {seed})", flush=True)
    print("=" * 116, flush=True)

    # A. Direct long-horizon training (gap=120..130 => T ~ 260 steps per training episode!)
    torch.manual_seed(seed)
    subs_long = make_random_subspaces(48, seed=seed)

    # 1. v2.1 Dendritic trained directly at T~260 (1,000 episodes per agent, batch=1 per agent)
    m_long = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=n_graded, active_event_hab=True, mode="full", device="cpu")
    m1_ref = HierarchicalDendriticCircuit(M=1, d_in=48, n_graded=n_graded, active_event_hab=True, mode="full", device="cpu")
    v2_bool_kib = round((audit_model_memory_bytes(m1_ref)["total_persistent_bytes"] - (20480 * 4 + 20480 * 4 - 20480)) / 1024.0, 1)
    del m1_ref
    v2_hist, v2_curve = [], []
    t0 = time.time()
    for ep in range(1, 1001):
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs_long, min_gap=120, max_gap=130, distractor_amp=2.65)
        ep_acc = run_episode_cpp(m_long, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
        v2_hist.append(ep_acc)
        if ep in (100, 250, 500, 750, 1000):
            v2_curve.append([ep, round(100.0 * sum(v2_hist[-40:]) / min(40, len(v2_hist)), 2)])
    v2_long_s = time.time() - t0
    v2_ev = [
        run_episode_cpp(m_long, *generate_streaming_episode(16, subs_long, min_gap=120, max_gap=130, distractor_amp=2.65)[:3], train=False, n_threads=8)
        for _ in range(25)
    ]
    v2_long_acc = round(100.0 * sum(v2_ev) / len(v2_ev), 2)
    print(f"  Long Train (T~260) v2.1 Dendritic (O(1), 1k eps)    : acc={v2_long_acc:5.1f}% | mem={v2_bool_kib:6.1f} KiB (hook=0.0) | {v2_long_s:.1f}s", flush=True)

    # 2. GRU-26K Full-BPTT vs 3. GRU-26K TBPTT(K=20) trained directly at T~260
    gru_long_results = {}
    for g_label, k_tb in [("gru_26k_full_bptt_ce", None), ("gru_26k_tbptt_k20_ce", 20)]:
        torch.manual_seed(seed)
        gru_long = TunedRecurrentBaseline(kind="gru", d_in=48, d_hid=64, bias_retain=2.0)
        opt_g = torch.optim.Adam(gru_long.parameters(), lr=5e-3)
        base_kib = gru_long.count_params() * 4 * 3 / 1024.0
        g_hist, g_curve = [], []
        hook_m1_kib = 0.0
        hook_b48_mib = 0.0
        t0 = time.time()
        with torch.enable_grad():
            for ep in range(1, 1001):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(48, subs_long, min_gap=120, max_gap=130, distractor_amp=2.65)
                opt_g.zero_grad(set_to_none=True)
                if ep == 1:
                    (lg, _, _), hb = measure_autograd_saved_bytes(
                        lambda: gru_long.forward_episode(seq, t_dec, tbptt_k=k_tb, reset_episode=True)
                    )
                    hook_b48_mib = round(hb / (1024.0 * 1024.0), 2)
                    # Measure M=1 per-agent hook on exact same T
                    _, hb1 = measure_autograd_saved_bytes(
                        lambda: gru_long.forward_episode(seq[:, :1, :], t_dec, tbptt_k=k_tb, reset_episode=True)
                    )
                    hook_m1_kib = round(hb1 / 1024.0, 1)
                else:
                    lg, _, _ = gru_long.forward_episode(seq, t_dec, tbptt_k=k_tb, reset_episode=True)
                F.cross_entropy(lg, target).backward()
                torch.nn.utils.clip_grad_norm_(gru_long.parameters(), 5.0)
                opt_g.step()
                g_hist.append((lg.argmax(-1) == target).float().mean().item())
                if ep in (20, 100, 250, 500, 1000):  # ep=20 => 960 episodes seen (matched to v2's 1,000!)
                    g_curve.append([ep * 48, round(100.0 * sum(g_hist[-20:]) / min(20, len(g_hist)), 2)])
        g_s = time.time() - t0
        gru_long.eval()
        with torch.no_grad():
            g_ev = []
            for _ in range(25):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(48, subs_long, min_gap=120, max_gap=130, distractor_amp=2.65)
                lg, _, _ = gru_long.forward_episode(seq, t_dec, tbptt_k=k_tb, reset_episode=True)
                g_ev.append((lg.argmax(-1) == target).float().mean().item())
        g_acc = round(100.0 * sum(g_ev) / len(g_ev), 2)
        tot_m1_kib = round(base_kib + hook_m1_kib, 1)
        gru_long_results[g_label] = {
            "acc": g_acc, "m1_total_kib": tot_m1_kib, "m1_hook_kib": hook_m1_kib,
            "b48_hook_mib": hook_b48_mib, "time_s": round(g_s, 1), "curve_ep_seen": g_curve,
        }
        print(
            f"  Long Train (T~260) {g_label:30s}: acc={g_acc:5.1f}% | M=1 mem={tot_m1_kib:6.1f} KiB "
            f"(hook={hook_m1_kib:5.1f}, B48={hook_b48_mib:4.2f} MiB) | {g_s:.1f}s",
            flush=True,
        )

    # B. Symmetric Reset Eval Control (train both on 1x, evaluate BOTH with and without resets!)
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    m = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=n_graded, active_event_hab=True, mode="full", device="cpu")
    for _ in range(1500):
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)

    def eval_v2_ctrl(gmin, gmax, hard_reset):
        accs = []
        for _ in range(50):
            if hard_reset:
                m.m1.zero_()
                m.a_wta.fill_(0.02)
                m.c_sahp.zero_()
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, min_gap=gmin, max_gap=gmax, distractor_amp=2.65)
            accs.append(run_episode_cpp(m, seq, target, t_dec, train=False, n_threads=8))
        return round(100.0 * sum(accs) / len(accs), 2)

    torch.manual_seed(seed)
    net = TunedRecurrentBaseline(kind="gru", d_in=48, d_hid=64, bias_retain=1.0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    with torch.enable_grad():
        for _ in range(1500):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(48, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            opt.zero_grad(set_to_none=True)
            lg, _, _ = net.forward_episode(seq, t_dec, reset_episode=True)
            F.cross_entropy(lg, target).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

    @torch.no_grad()
    def eval_gru_ctrl(gmin, gmax, hard_reset):
        net.eval()
        h = None
        accs = []
        for _ in range(50):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(48, subs, min_gap=gmin, max_gap=gmax, distractor_amp=2.65)
            lg, _, h = net.forward_episode(seq, t_dec, h_prev=h, reset_episode=hard_reset)
            accs.append((lg.argmax(-1) == target).float().mean().item())
        return round(100.0 * sum(accs) / len(accs), 2)

    ctrl = {
        "v2_no_reset_1x": eval_v2_ctrl(3, 6, False),
        "v2_hard_reset_1x": eval_v2_ctrl(3, 6, True),
        "v2_no_reset_16x": eval_v2_ctrl(50, 70, False),
        "v2_hard_reset_16x": eval_v2_ctrl(50, 70, True),
        "gru_hard_reset_1x": eval_gru_ctrl(3, 6, True),
        "gru_no_reset_1x": eval_gru_ctrl(3, 6, False),
        "gru_hard_reset_16x": eval_gru_ctrl(50, 70, True),
        "gru_no_reset_16x": eval_gru_ctrl(50, 70, False),
    }
    print(f"  Reset Control v2  -> 1x (no-rst vs rst): {ctrl['v2_no_reset_1x']}% vs {ctrl['v2_hard_reset_1x']}% | 16x: {ctrl['v2_no_reset_16x']}% vs {ctrl['v2_hard_reset_16x']}%", flush=True)
    print(f"  Reset Control GRU -> 1x (rst vs no-rst): {ctrl['gru_hard_reset_1x']}% vs {ctrl['gru_no_reset_1x']}% | 16x: {ctrl['gru_hard_reset_16x']}% vs {ctrl['gru_no_reset_16x']}%", flush=True)

    return {
        "long_horizon_train_T260": {
            "v2": {"acc": v2_long_acc, "m1_total_kib": v2_bool_kib, "m1_hook_kib": 0.0, "time_s": round(v2_long_s, 1), "curve_ep_seen": v2_curve},
            **gru_long_results,
        },
        "symmetric_reset_control": ctrl,
    }


def main():
    out_path = ROOT / "results" / "s1_p2_tmaze_and_profiled_memory_blind4001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = {}
    res["profiled_memory_crossover"] = benchmark_profiled_memory_crossover()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["accuracy_past_crossover"] = benchmark_accuracy_past_crossover()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["tmaze_community_5seeds"] = benchmark_tmaze_community()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["long_train_and_reset_control"] = benchmark_long_horizon_training_and_reset_control()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved P2 T-maze & profiled memory results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
