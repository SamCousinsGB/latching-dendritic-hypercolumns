import math
import torch

from dendritic_learning.benchmarks.streaming_xor import (
    generate_streaming_episode,
    make_random_subspaces,
)


def make_rule_bank(n_rules=10, d_in=48, device="cpu", seed=3001):
    """
    Create a bank of distinct non-stationary task rules in shared d_in=48 sensory space.
    Each rule has its own Haar-rotated orthogonal (U_ctx, U_eva, U_evb, U_dist) subspaces,
    rule polarity (XOR vs XNOR inversion), and cue presentation order.
    """
    rules = []
    orders = [
        (0, 1, 2),
        (2, 0, 1),
        (1, 2, 0),
        (0, 2, 1),
        (2, 1, 0),
        (1, 0, 2),
    ]
    for r_idx in range(n_rules):
        subs = make_random_subspaces(d_in=d_in, device=device, seed=seed + 1000 * (r_idx + 1))
        rules.append({
            "rule_id": r_idx,
            "subspaces": subs,
            "invert_target": bool(r_idx % 2 == 1),
            "cue_order": orders[r_idx % len(orders)],
            "task_type": "xor",
        })
    return rules


def build_lifetime_shift_schedule(n_shifts=100, n_revisit_rules=4, revisit_period=25, seed=3001):
    """
    Constructs a deterministic 100..500 shift non-stationary lifetime schedule mixing:
      - Novel orthogonal subspace swaps + rule polarity inversions + cue-order shifts
      - Periodic revisits of earlier rules every `revisit_period` shifts (20-50 shifts later)
        to measure Replay-Free Synaptic Savings vs novel shifts at the same lifetime age.
    """
    gen = torch.Generator().manual_seed(seed)
    orders = [(0, 1, 2), (2, 0, 1), (1, 2, 0), (0, 2, 1), (2, 1, 0), (1, 0, 2)]
    schedule = []
    novel_counter = n_revisit_rules

    for s in range(n_shifts):
        if s < n_revisit_rules:
            # Initial exposure to the anchor rules that will later return
            schedule.append({
                "shift_idx": s,
                "rule_id": s,
                "is_revisit": False,
                "is_anchor_first": True,
                "invert_target": bool(s % 2 == 1),
                "cue_order": orders[s % len(orders)],
                "shift_kind": "anchor_init",
            })
        elif s >= revisit_period and (s % revisit_period) < n_revisit_rules:
            # Revisit anchor rule 25..50 shifts later (measures replay-free synaptic savings)
            anchor_id = s % revisit_period
            schedule.append({
                "shift_idx": s,
                "rule_id": anchor_id,
                "is_revisit": True,
                "is_anchor_first": False,
                "invert_target": bool(anchor_id % 2 == 1),
                "cue_order": orders[anchor_id % len(orders)],
                "shift_kind": "revisit",
            })
        else:
            # Brand new non-stationary shift (subspace swap / polarity flip / cue-order change)
            kind_roll = int(torch.randint(0, 3, (1,), generator=gen).item())
            if kind_roll == 0:
                shift_kind = "subspace_swap"
            elif kind_roll == 1:
                shift_kind = "polarity_and_swap"
            else:
                shift_kind = "order_and_swap"
            schedule.append({
                "shift_idx": s,
                "rule_id": novel_counter,
                "is_revisit": False,
                "is_anchor_first": False,
                "invert_target": bool((novel_counter + kind_roll) % 2 == 1),
                "cue_order": orders[(novel_counter + kind_roll) % len(orders)],
                "shift_kind": shift_kind,
            })
            novel_counter += 1

    return schedule


def generate_shift_episode(
    M,
    subspaces,
    invert_target=False,
    cue_order=(0, 1, 2),
    d_in=48,
    min_gap=3,
    max_gap=6,
    ctx_amp=1.25,
    ev_amp=1.25,
    distractor_amp=2.65,
    subspace_jitter=0.14,
    iti_len=3,
    device="cpu",
):
    """
    Generate one streaming episode for a given continual-shift rule (arbitrary subspace,
    optional target polarity inversion, and arbitrary cue presentation order).
    """
    g_pre = int(torch.randint(2, 4, (1,)).item())
    g0 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
    g1 = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
    g_post = int(torch.randint(1, 3, (1,)).item())

    t0 = g_pre
    t1 = t0 + 1 + g0
    t2 = t1 + 1 + g1
    t_dec = t2 + g_post
    T_total = t_dec + 1 + iti_len
    cue_times = [t0, t1, t2]

    ctx = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    ev_a = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    ev_b = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    parity_pos = (ctx * ev_a * ev_b) > 0
    target = (~parity_pos if invert_target else parity_pos).long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)

    cue_vecs = [
        ctx.unsqueeze(-1) * subspaces["v_ctx"].unsqueeze(0) * ctx_amp
        + subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_ctx"].T),
        ev_a.unsqueeze(-1) * subspaces["v_eva"].unsqueeze(0) * ev_amp
        + subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_eva"].T),
        ev_b.unsqueeze(-1) * subspaces["v_evb"].unsqueeze(0) * ev_amp
        + subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_evb"].T),
    ]
    for slot_idx, cue_idx in enumerate(cue_order):
        seq[cue_times[slot_idx]] += cue_vecs[cue_idx]

    dist_times = []
    if distractor_amp > 0:
        if t0 > 1:
            dist_times.append(int(torch.randint(0, t0, (1,)).item()))
        for start, end in [(t0 + 1, t1), (t1 + 1, t2)]:
            span = end - start
            if span >= 1:
                n_d = max(1, (span + 4) // 6)
                perm = torch.randperm(span)[:n_d] + start
                dist_times.extend(sorted(perm.tolist()))

        V_dist_bank = subspaces["V_dist_bank"]
        for td in dist_times:
            d_sign = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
            d_idx = torch.randint(0, V_dist_bank.shape[1], (M,), device=device)
            seq[td] += d_sign.unsqueeze(-1) * V_dist_bank[:, d_idx].T * distractor_amp

    reset_schedule = [0.0] * T_total
    return seq, target, t_dec, reset_schedule, cue_times, dist_times, [ctx, ev_a, ev_b]
