import math
import torch


def make_4event_xor_subspaces(d_in=48, device="cpu", seed=5051):
    """48D Haar-rotated subspaces for 4-Event Hierarchical Parity (A xor B xor C xor D) + 4.5x distractors."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn(d_in, d_in, generator=gen).to(device)
    Q, R = torch.linalg.qr(raw)
    signs = torch.diagonal(R).sign()
    signs[signs == 0.0] = 1.0
    Q = Q * signs.unsqueeze(0)

    v_a = Q[:, 0:4] @ torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
    v_b = Q[:, 4:8] @ torch.tensor([1.0, 1.0, -1.0, -1.0], device=device)
    v_c = Q[:, 8:12] @ torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)
    v_d = Q[:, 12:16] @ torch.tensor([-1.0, 1.0, 1.0, 1.0], device=device)
    V_dist = Q[:, 16:20] * 2.0
    return {"Q": Q, "v_cues": [v_a, v_b, v_c, v_d], "V_dist": V_dist}


def generate_4event_xor_episode(
    M,
    subspaces,
    d_in=48,
    min_gap=2,
    max_gap=5,
    cue_amp=1.25,
    distractor_amp=2.65,
    iti_len=3,
    device="cpu",
):
    """4-way nonlinear temporal XOR across 4 separated events with distractors."""
    g_pre = int(torch.randint(2, 4, (1,)).item())
    gaps = [int(torch.randint(min_gap, max_gap + 1, (1,)).item()) for _ in range(3)]
    g_post = int(torch.randint(1, 3, (1,)).item())

    times = [g_pre]
    for g in gaps:
        times.append(times[-1] + 1 + g)
    t_dec = times[-1] + g_post
    T_total = t_dec + 1 + iti_len

    cues = [torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0 for _ in range(4)]
    prod = cues[0] * cues[1] * cues[2] * cues[3]
    target = (prod > 0).long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)
    for t_c, c_val, v_c in zip(times, cues, subspaces["v_cues"]):
        seq[t_c] += c_val.unsqueeze(-1) * v_c.unsqueeze(0) * cue_amp

    dist_times = []
    if distractor_amp > 0:
        if times[0] > 1:
            dist_times.append(int(torch.randint(0, times[0], (1,)).item()))
        for i in range(3):
            start, end = times[i] + 1, times[i + 1]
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
    for k, val in enumerate([0.95, 0.85, 0.65][:iti_len]):
        reset_schedule[t_dec + 1 + k] = val
    return seq, target, t_dec, reset_schedule, times, dist_times, cues


def make_3slot_kv_subspaces(d_in=48, device="cpu", seed=6061):
    """48D Haar-rotated subspaces for 3-Slot Associative Key-Value Recall (4 sequential events + distractors)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn(d_in, d_in, generator=gen).to(device)
    Q, R = torch.linalg.qr(raw)
    signs = torch.diagonal(R).sign()
    signs[signs == 0.0] = 1.0
    Q = Q * signs.unsqueeze(0)

    v_slots = [
        Q[:, 0:4] @ torch.tensor([1.0, -1.0, 1.0, -1.0], device=device),
        Q[:, 4:8] @ torch.tensor([1.0, 1.0, -1.0, -1.0], device=device),
        Q[:, 8:12] @ torch.tensor([1.0, -1.0, -1.0, 1.0], device=device),
    ]
    V_query = torch.stack(
        [
            Q[:, 12:16] @ torch.tensor([1.0, 1.0, 1.0, -1.0], device=device),
            Q[:, 16:20] @ torch.tensor([1.0, -1.0, 1.0, 1.0], device=device),
            Q[:, 20:24] @ torch.tensor([-1.0, 1.0, 1.0, 1.0], device=device),
        ],
        dim=1,
    )  # [48, 3]
    V_dist = Q[:, 24:28] * 2.0
    return {"Q": Q, "v_slots": v_slots, "V_query": V_query, "V_dist": V_dist}


def generate_3slot_kv_episode(
    M,
    subspaces,
    d_in=48,
    min_gap=2,
    max_gap=5,
    cue_amp=1.25,
    distractor_amp=2.65,
    iti_len=3,
    device="cpu",
):
    """Store 3 separate (Key -> Value in {-1,+1}) pairs across distractors, then late 3-way Query selects slot."""
    g_pre = int(torch.randint(2, 4, (1,)).item())
    gaps = [int(torch.randint(min_gap, max_gap + 1, (1,)).item()) for _ in range(3)]
    g_post = int(torch.randint(1, 3, (1,)).item())

    times = [g_pre]
    for g in gaps:
        times.append(times[-1] + 1 + g)
    t_dec = times[-1] + g_post
    T_total = t_dec + 1 + iti_len

    vals = torch.stack([torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0 for _ in range(3)], dim=1)  # [M, 3]
    q_idx = torch.randint(0, 3, (M,), device=device)
    recalled = vals[torch.arange(M, device=device), q_idx]
    target = (recalled > 0).long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)
    for i in range(3):
        seq[times[i]] += vals[:, i].unsqueeze(-1) * subspaces["v_slots"][i].unsqueeze(0) * cue_amp
    seq[times[3]] += subspaces["V_query"][:, q_idx].T * cue_amp

    dist_times = []
    if distractor_amp > 0:
        if times[0] > 1:
            dist_times.append(int(torch.randint(0, times[0], (1,)).item()))
        for i in range(3):
            start, end = times[i] + 1, times[i + 1]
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
    for k, val in enumerate([0.95, 0.85, 0.65][:iti_len]):
        reset_schedule[t_dec + 1 + k] = val
    return seq, target, t_dec, reset_schedule, times, dist_times, [vals, q_idx]
