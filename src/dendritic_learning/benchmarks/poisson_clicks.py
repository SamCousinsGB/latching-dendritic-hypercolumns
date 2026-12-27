import math
import torch

from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces


def make_poisson_clicks_subspaces(d_in=48, device="cpu", seed=4001):
    """
    Haar-rotated orthogonal sensory population subspaces for the Brunton, Botvinick & Brody (2013, Science)
    auditory Poisson Clicks evidence-accumulation task:
      - U_left, U_right: 4D left/right acoustic click subspaces
      - U_go: 4D decision / go cue subspace
      - U_dist: 8D high-energy acoustic distractor / artifact subspace
    """
    subs = make_random_subspaces(d_in=d_in, device=device, seed=seed)
    return {
        "Q": subs["Q"],
        "U_left": subs["U_ctx"],
        "U_right": subs["U_eva"],
        "U_go": subs["U_evb"],
        "U_dist": subs["U_dist"],
        "v_left": subs["v_ctx"],
        "v_right": subs["v_eva"],
        "v_go": subs["v_evb"],
        "V_dist_bank": subs["V_dist_bank"],
    }


def generate_poisson_clicks_episode(
    M,
    subspaces,
    d_in=48,
    min_stim_steps=10,
    max_stim_steps=20,
    total_rate_per_step=0.60,
    log_rate_ratios=(-1.5, -1.0, -0.5, 0.5, 1.0, 1.5),
    delay_min=3,
    delay_max=8,
    click_amp=1.25,
    go_amp=1.25,
    distractor_amp=0.0,
    subspace_jitter=0.14,
    iti_len=3,
    invert_rule=False,
    device="cpu",
):
    """
    Brunton, Botvinick & Brody (2013) Poisson Clicks evidence accumulation in a continuous 48D stream.
    Each trial samples:
      - Stimulus duration T_stim in [min_stim_steps, max_stim_steps]
      - Trial-specific log rate ratio gamma = log(r_R / r_L) from `log_rate_ratios`
      - Independent Poisson-like Bernoulli click trains on Left and Right channels with r_R + r_L = total_rate_per_step
      - A silent working-memory delay of length [delay_min, delay_max] before the Go cue
      - Target = 1 if (#Right > #Left) else 0 (ties broken cleanly by generative rate sign; optional rule inversion)

    Returns (seq, target, t_dec, reset_schedule, meta) where meta carries exact click trains
    for computing psychometric curves and psychophysical reverse-correlation kernels.
    """
    g_pre = int(torch.randint(1, 3, (1,)).item())
    t_stim = int(torch.randint(min_stim_steps, max_stim_steps + 1, (1,)).item())
    t_delay = int(torch.randint(delay_min, delay_max + 1, (1,)).item())

    t_stim_start = g_pre
    t_stim_end = t_stim_start + t_stim
    t_go = t_stim_end + t_delay
    t_dec = t_go + 1
    T_total = t_dec + 1 + iti_len

    # Sample per-agent log rate ratios gamma_m
    gammas = torch.tensor(log_rate_ratios, device=device, dtype=torch.float32)
    g_idx = torch.randint(0, len(log_rate_ratios), (M,), device=device)
    gamma = gammas[g_idx]
    p_right_frac = torch.sigmoid(gamma)
    p_r = (total_rate_per_step * p_right_frac).clamp(0.02, 0.90)
    p_l = (total_rate_per_step * (1.0 - p_right_frac)).clamp(0.02, 0.90)

    # Generate independent Left and Right click trains [t_stim, M]
    clicks_r = (torch.rand(t_stim, M, device=device) < p_r.unsqueeze(0)).float()
    clicks_l = (torch.rand(t_stim, M, device=device) < p_l.unsqueeze(0)).float()

    # Ensure at least 1 net click difference or break exact ties cleanly by generative sign
    n_r = clicks_r.sum(dim=0)
    n_l = clicks_l.sum(dim=0)
    diff = n_r - n_l
    right_wins = torch.where(diff != 0, diff > 0, gamma > 0)
    target = (~right_wins if invert_rule else right_wins).long()

    noise_std = 0.22 * math.sqrt(12.0 / d_in)
    seq = noise_std * torch.randn(T_total, M, d_in, device=device)

    v_l = subspaces["v_left"].unsqueeze(0)
    v_r = subspaces["v_right"].unsqueeze(0)
    U_l = subspaces["U_left"].T
    U_r = subspaces["U_right"].T

    for k in range(t_stim):
        t = t_stim_start + k
        cl = clicks_l[k].unsqueeze(-1)
        cr = clicks_r[k].unsqueeze(-1)
        if cl.any():
            jit_l = subspace_jitter * (torch.randn(M, 4, device=device) @ U_l)
            seq[t] += cl * (v_l * click_amp + jit_l)
        if cr.any():
            jit_r = subspace_jitter * (torch.randn(M, 4, device=device) @ U_r)
            seq[t] += cr * (v_r * click_amp + jit_r)

    jit_g = subspace_jitter * (torch.randn(M, 4, device=device) @ subspaces["U_go"].T)
    seq[t_go] += subspaces["v_go"].unsqueeze(0) * go_amp + jit_g

    if distractor_amp > 0.0:
        V_dist_bank = subspaces["V_dist_bank"]
        n_d = max(1, (t_stim + t_delay) // 6)
        span = t_go - t_stim_start
        if span >= 1:
            d_times = (torch.randperm(span)[: min(n_d, span)] + t_stim_start).tolist()
            for td in d_times:
                d_sign = torch.randint(0, 2, (M,), device=device) * 2.0 - 1.0
                d_idx = torch.randint(0, V_dist_bank.shape[1], (M,), device=device)
                seq[td] += d_sign.unsqueeze(-1) * V_dist_bank[:, d_idx].T * distractor_amp

    reset_schedule = [0.0] * T_total
    meta = {
        "t_stim": t_stim,
        "t_delay": t_delay,
        "clicks_r": clicks_r,
        "clicks_l": clicks_l,
        "diff": diff,
        "gamma": gamma,
    }
    return seq, target, t_dec, reset_schedule, meta
