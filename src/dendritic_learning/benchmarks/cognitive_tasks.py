import math
import torch


def make_dms_subspaces(d_in=48, n_items=4, device="cpu", seed=3031):
    """48D Haar-rotated subspaces for Delayed Match-to-Sample (DMS) with distractors."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn(d_in, d_in, generator=gen).to(device)
    Q, R = torch.linalg.qr(raw)
    signs = torch.diagonal(R).sign()
    signs[signs == 0.0] = 1.0
    Q = Q * signs.unsqueeze(0)

    # 4 orthogonal item directions (each ||v||^2 = 4) for sample and probe channels,
    # plus 4-rank distractor bank
    V_sample = torch.stack(
        [Q[:, 4 * i : 4 * (i + 1)] @ torch.tensor([1.0, -1.0, 1.0, -1.0], device=device) for i in range(n_items)],
        dim=1,
    )  # [48, 4]
    V_probe = torch.stack(
        [Q[:, 16 + 4 * i : 16 + 4 * (i + 1)] @ torch.tensor([1.0, 1.0, -1.0, -1.0], device=device) for i in range(n_items)],
        dim=1,
    )  # [48, 4]
    V_dist = Q[:, 32:36] * 2.0  # [48, 4], ||v||^2 = 4
    return {"Q": Q, "V_sample": V_sample, "V_probe": V_probe, "V_dist": V_dist, "n_items": n_items}


def generate_dms_episode(
    M,
    subspaces,
    d_in=48,
    min_gap=4,
    max_gap=8,
    item_amp=1.25,
    distractor_amp=2.65,
    iti_len=3,
    device="cpu",
):
    """
    Continuous-stream 4-item Delayed Match-to-Sample (DMS):
      t0: Sample item s in {0..3}
      delay + distractors
      t1: Probe item p in {0..3} (50% match p==s, 50% non-match p!=s)
      t_dec: Output 1 if match else 0
    """
    g_pre = int(torch.randint(2, 4, (1,)).item())
    g_delay = int(torch.randint(min_gap, max_gap + 1, (1,)).item())
    g_post = int(torch.randint(1, 3, (1,)).item())

    t0 = g_pre
    t1 = t0 + 1 + g_delay
    t_dec = t1 + g_post
    T_total = t_dec + 1 + iti_len

    n_items = subspaces["n_items"]
    sample_id = torch.randint(0, n_items, (M,), device=device)
    is_match = torch.randint(0, 2, (M,), device=device)
    offset = torch.randint(1, n_items, (M,), device=device)
    probe_id = torch.where(is_match == 1, sample_id, (sample_id + offset) % n_items)
    target = is_match.long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)

    seq[t0] += subspaces["V_sample"][:, sample_id].T * item_amp
    seq[t1] += subspaces["V_probe"][:, probe_id].T * item_amp

    dist_times = []
    if distractor_amp > 0:
        if t0 > 1:
            dist_times.append(int(torch.randint(0, t0, (1,)).item()))
        span = t1 - (t0 + 1)
        if span >= 1:
            n_d = max(1, (span + 3) // 5)
            perm = torch.randperm(span)[:n_d] + (t0 + 1)
            dist_times.extend(sorted(perm.tolist()))
        V_dist = subspaces["V_dist"]
        for td in dist_times:
            d_sign = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
            d_idx = torch.randint(0, V_dist.shape[1], (M,), device=device)
            seq[td] += d_sign.unsqueeze(-1) * V_dist[:, d_idx].T * distractor_amp

    reset_schedule = [0.0] * T_total
    iti_profile = [0.95, 0.85, 0.65]
    for k in range(iti_len):
        reset_schedule[t_dec + 1 + k] = iti_profile[k] if k < len(iti_profile) else 0.45

    return seq, target, t_dec, reset_schedule, [t0, t1], dist_times, [sample_id, probe_id]


def make_kv_recall_subspaces(d_in=48, device="cpu", seed=4041):
    """48D Haar-rotated subspaces for Continuous Associative Key-Value Recall."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn(d_in, d_in, generator=gen).to(device)
    Q, R = torch.linalg.qr(raw)
    signs = torch.diagonal(R).sign()
    signs[signs == 0.0] = 1.0
    Q = Q * signs.unsqueeze(0)

    # Orthogonal 4D subspaces for Slot A value, Slot B value, Query signal, and 4-rank distractors
    v_slotA = Q[:, 0:4] @ torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
    v_slotB = Q[:, 4:8] @ torch.tensor([1.0, 1.0, -1.0, -1.0], device=device)
    v_query = Q[:, 8:12] @ torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)
    V_dist = Q[:, 12:16] * 2.0
    return {"Q": Q, "v_slotA": v_slotA, "v_slotB": v_slotB, "v_query": v_query, "V_dist": V_dist}


def generate_kv_recall_episode(
    M,
    subspaces,
    d_in=48,
    min_gap=3,
    max_gap=6,
    cue_amp=1.25,
    distractor_amp=2.65,
    iti_len=3,
    device="cpu",
):
    """
    Continuous-stream Associative Key-Value Recall (Conditional Memory Routing):
      t0: Store (Key A -> Val A in {-1, +1})
      gap0 + distractors
      t1: Store (Key B -> Val B in {-1, +1})
      gap1 + distractors
      t2: Query q in {-1 (Key A), +1 (Key B)}
      t_dec: Output 1 if Val_q == +1 else 0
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

    val_a = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    val_b = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
    query = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0  # -1 -> A, +1 -> B
    recalled = torch.where(query < 0, val_a, val_b)
    target = (recalled > 0).long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)

    seq[t0] += val_a.unsqueeze(-1) * subspaces["v_slotA"].unsqueeze(0) * cue_amp
    seq[t1] += val_b.unsqueeze(-1) * subspaces["v_slotB"].unsqueeze(0) * cue_amp
    seq[t2] += query.unsqueeze(-1) * subspaces["v_query"].unsqueeze(0) * cue_amp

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
        V_dist = subspaces["V_dist"]
        for td in dist_times:
            d_sign = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
            d_idx = torch.randint(0, V_dist.shape[1], (M,), device=device)
            seq[td] += d_sign.unsqueeze(-1) * V_dist[:, d_idx].T * distractor_amp

    reset_schedule = [0.0] * T_total
    iti_profile = [0.95, 0.85, 0.65]
    for k in range(iti_len):
        reset_schedule[t_dec + 1 + k] = iti_profile[k] if k < len(iti_profile) else 0.45

    return seq, target, t_dec, reset_schedule, [t0, t1, t2], dist_times, [val_a, val_b, query]
