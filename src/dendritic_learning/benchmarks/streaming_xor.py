import math
import torch


def make_random_subspaces(d_in=48, device="cpu", seed=2026):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn(d_in, d_in, generator=gen).to(device)
    Q, R = torch.linalg.qr(raw)

    diag_signs = torch.diagonal(R).sign()
    diag_signs[diag_signs == 0.0] = 1.0
    Q = Q * diag_signs.unsqueeze(0)

    U_ctx = Q[:, 0:4]      # [d_in, 4]
    U_eva = Q[:, 4:8]      # [d_in, 4]
    U_evb = Q[:, 8:12]     # [d_in, 4]
    U_dist = Q[:, 12:20]   # [d_in, 8]

    # Canonical directions (||v||^2 = 4 -> amp=1.25 gives E=6.25)
    v_ctx = U_ctx @ torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
    v_eva = U_eva @ torch.tensor([1.0, 1.0, -1.0, -1.0], device=device)
    v_evb = U_evb @ torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)

    # 4-rank distractor bank (8 signed directions, ||v||^2 = 4 -> amp=2.65 gives E=28.09, ~4.5x)
    V_dist_bank = U_dist[:, 0:4] * 2.0

    return {
        "Q": Q,
        "U_ctx": U_ctx,
        "U_eva": U_eva,
        "U_evb": U_evb,
        "U_dist": U_dist,
        "v_ctx": v_ctx,
        "v_eva": v_eva,
        "v_evb": v_evb,
        "V_dist_bank": V_dist_bank,
    }


def make_adversarial_swapped_subspaces(subspaces, device="cpu"):
    Q = subspaces["Q"]
    U_ctx_new = Q[:, 12:16]
    U_eva_new = Q[:, 16:20]
    U_evb_new = Q[:, 20:24]
    U_dist_new = Q[:, 0:8]

    v_ctx = U_ctx_new @ torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
    v_eva = U_eva_new @ torch.tensor([1.0, 1.0, -1.0, -1.0], device=device)
    v_evb = U_evb_new @ torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)
    V_dist_bank = U_dist_new[:, 0:4] * 2.0

    return {
        "Q": Q,
        "U_ctx": U_ctx_new,
        "U_eva": U_eva_new,
        "U_evb": U_evb_new,
        "U_dist": U_dist_new,
        "v_ctx": v_ctx,
        "v_eva": v_eva,
        "v_evb": v_evb,
        "V_dist_bank": V_dist_bank,
    }


def generate_streaming_episode(
    M,
    subspaces,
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
    target = ((ctx * ev_a * ev_b) > 0).long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)

    jit_ctx = subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_ctx"].T)
    jit_eva = subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_eva"].T)
    jit_evb = subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_evb"].T)

    seq[t0] += ctx.unsqueeze(-1) * subspaces["v_ctx"].unsqueeze(0) * ctx_amp + jit_ctx
    seq[t1] += ev_a.unsqueeze(-1) * subspaces["v_eva"].unsqueeze(0) * ev_amp + jit_eva
    seq[t2] += ev_b.unsqueeze(-1) * subspaces["v_evb"].unsqueeze(0) * ev_amp + jit_evb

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
            v_d = V_dist_bank[:, d_idx].T
            seq[td] += d_sign.unsqueeze(-1) * v_d * distractor_amp

    reset_schedule = [0.0] * T_total
    iti_profile = [0.95, 0.85, 0.65]
    for k in range(iti_len):
        reset_schedule[t_dec + 1 + k] = iti_profile[k] if k < len(iti_profile) else 0.45

    return seq, target, t_dec, reset_schedule, cue_times, dist_times, [ctx, ev_a, ev_b]


def measure_subspace_energy(W, subspaces):
    W_flat = W.reshape(-1, W.shape[-1])
    e_tot = W_flat.pow(2).sum().item() + 1e-8
    e_ctx = (W_flat @ subspaces["U_ctx"]).pow(2).sum().item()
    e_eva = (W_flat @ subspaces["U_eva"]).pow(2).sum().item()
    e_evb = (W_flat @ subspaces["U_evb"]).pow(2).sum().item()
    e_dist = (W_flat @ subspaces["U_dist"]).pow(2).sum().item()
    return (
        100.0 * e_ctx / e_tot,
        100.0 * (e_eva + e_evb) / e_tot,
        100.0 * e_dist / e_tot,
    )
