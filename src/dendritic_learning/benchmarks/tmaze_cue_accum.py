import math
import torch


def make_tmaze_subspaces(d_in=48, device="cpu", seed=3001):
    """
    Orthogonal Haar-rotated subspaces for the Cue-Accumulation T-Maze benchmark
    (adapted from Morcos & Harvey 2016 / Bellec et al. 2020 e-prop).
      - U_left:  Left sensory cues
      - U_right: Right sensory cues
      - U_go:    T-junction decision cue
      - U_dist:  High-energy distractor bank
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn(d_in, d_in, generator=gen).to(device)
    Q, R = torch.linalg.qr(raw)
    diag_signs = torch.diagonal(R).sign()
    diag_signs[diag_signs == 0.0] = 1.0
    Q = Q * diag_signs.unsqueeze(0)

    U_left = Q[:, 0:4]
    U_right = Q[:, 4:8]
    U_go = Q[:, 8:12]
    U_dist = Q[:, 12:20]

    v_left = U_left @ torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
    v_right = U_right @ torch.tensor([1.0, 1.0, -1.0, -1.0], device=device)
    v_go = U_go @ torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)
    V_dist_bank = U_dist[:, 0:4] * 2.0

    return {
        "Q": Q,
        "U_left": U_left,
        "U_right": U_right,
        "U_go": U_go,
        "U_dist": U_dist,
        "v_left": v_left,
        "v_right": v_right,
        "v_go": v_go,
        "V_dist_bank": V_dist_bank,
    }


def generate_tmaze_episode(
    M,
    subspaces,
    d_in=48,
    n_cues=7,
    cue_stride=2,
    delay_min=6,
    delay_max=10,
    cue_amp=1.25,
    distractor_amp=2.65,
    subspace_jitter=0.14,
    iti_len=3,
    device="cpu",
):
    """
    Continuous-stream Cue-Accumulation T-Maze (Bellec et al., 2020):
      1. `n_cues` (odd, default 7) left/right cue pulses arrive spaced by `cue_stride`.
      2. A silent + distractor-perturbed memory delay corridor of length `[delay_min..delay_max]`.
      3. Decision Go cue at `t_dec`: agent must turn Right (1) if #Right > #Left else Left (0).
      4. `iti_len` silent post-decision steps (no external reset).
    Zero-shot delay stretch tests `delay_min=80..120` (and up to `T=1,000+` steps!).
    """
    g_pre = 2
    delay_len = int(torch.randint(delay_min, delay_max + 1, (1,)).item())
    cue_times = [g_pre + k * cue_stride for k in range(n_cues)]
    t_last_cue = cue_times[-1]
    t_dec = t_last_cue + 1 + delay_len
    T_total = t_dec + 1 + iti_len

    # Binary cues per episode [n_cues, M] in {0=Left, 1=Right}; odd n_cues guarantees no tie
    cues_bin = torch.randint(0, 2, (n_cues, M), device=device)
    n_right = cues_bin.sum(dim=0)
    target = (n_right > (n_cues // 2)).long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)

    for k, tc in enumerate(cue_times):
        is_r = cues_bin[k].float().unsqueeze(-1)
        is_l = 1.0 - is_r
        jit_l = subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_left"].T)
        jit_r = subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_right"].T)
        seq[tc] += is_l * (subspaces["v_left"].unsqueeze(0) * cue_amp + jit_l)
        seq[tc] += is_r * (subspaces["v_right"].unsqueeze(0) * cue_amp + jit_r)

    # Decision Go cue at T-junction
    seq[t_dec] += subspaces["v_go"].unsqueeze(0) * cue_amp

    # Distractors during the delay corridor
    dist_times = []
    if distractor_amp > 0 and delay_len >= 2:
        n_d = max(1, delay_len // 6)
        start = t_last_cue + 1
        perm = torch.randperm(delay_len)[:n_d] + start
        dist_times = sorted(perm.tolist())
        V_dist_bank = subspaces["V_dist_bank"]
        for td in dist_times:
            d_sign = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
            d_idx = torch.randint(0, V_dist_bank.shape[1], (M,), device=device)
            seq[td] += d_sign.unsqueeze(-1) * V_dist_bank[:, d_idx].T * distractor_amp

    reset_schedule = [0.0] * T_total
    return seq, target, t_dec, reset_schedule, cue_times, dist_times, cues_bin
