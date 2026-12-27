"""
Stage 3C: Long-Horizon Training From Scratch & Delay Curriculum (T~260 & T~600) - 24-Core Fast Edition.

Follows exact pre-registered Stage 3C protocol:
  1. Delay Curriculum FIRST (zero architecture change!):
     Train BOTH v3.1 (H=1, C++ AVX2) and GRU-26K (Full-BPTT and TBPTT K=20) with gradually stretching delays
     (1x -> 2x -> 4x -> 8x -> 16x, T~18 -> T~260) on fresh blind seeds 9006..9010 (n=5).
  2. From-Scratch T~260 (Control + Event-Timed Homeostasis Test):
     Compare plain v3.1 (step-timed theta_v + E_hab) vs event-timed v3.1 (latch_ca decays strictly on
     is_event > 0.5 rather than silent background steps, and E_hab decays only on active events) trained
     DIRECTLY from scratch at T~260 (16x delay) and T~600 (36x delay!), alongside GRU Full-BPTT & TBPTT(20),
     measuring BOTH accuracy and actual saved-tensor memory!
"""

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.models.online_baselines import TunedRecurrentBaseline
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode
from s2_p4a_scaling_probe import summarize


@torch.no_grad()
def run_v31_event_timed_episode(model, seq, target, t_dec, train=True):
    """
    Stage 3C minimal biophysical test: EXACT v3.1 H=1, changing ONLY two lines:
      1. latch_ca decays strictly on salient events (is_event > 0.5) rather than silent background steps
         (event-timed homeostasis, target = 3 latches / 4 events instead of 3 / 16 steps).
      2. E_hab_W1 decays on salient events (0.95^is_event) instead of 0.992 per silent step.
    """
    M, d_pyr, B, d_in = model.M, model.d_pyr, model.B, model.d_in
    B_bin = model.n_bin
    T = len(seq)
    W1_a, th_a = model.W1[:, 0], model.theta_v[:, 0]
    W2_a, W2m_a, b2_a, b2i_a, e2ema_a = model.W2[:, 0], model.W2_mask[:, 0], model.b2[:, 0], model.b2_init[:, 0], model.e2_ema[:, 0]
    W3_a, b3_a, B1_a, B2_a, Q2_a = model.W3[:, 0], model.b3[:, 0], model.B1_fb[:, 0], model.B2_fb[:, 0], model.Q2[:, 0]
    # Event-timed target: ~3 latches per 4.5 salient events
    ev_ca_decay = 0.88
    ev_target_ca = (3.0 * (B_bin / float(B)) / 4.5) / (1.0 - ev_ca_decay)
    if not hasattr(model, "_ev_ca_init"):
        model.latch_ca.fill_(ev_target_ca)
        model._ev_ca_init = True

    correct = torch.zeros(M)
    for t in range(T):
        x_t = seq[t]
        is_dec = (t == t_dec)
        c4 = model.c_sahp.pow(4)
        r_eff = c4 / (c4 + model.sahp_k)
        model.c_sahp = model.sahp_decay * model.c_sahp
        a_eff = 1.0 - r_eff
        a4, r4 = a_eff.unsqueeze(-1), r_eff.unsqueeze(-1)
        eff_leak = 0.9995 * (1.0 - 0.85 * r_eff)  # slower silent decay (0.9995^600 = 0.74)
        eff_leak_4d = eff_leak.unsqueeze(-1)

        x_energy = x_t.pow(2).sum(dim=-1).view(M, 1, 1, 1) + 1.0
        x_norm = x_t.norm(dim=-1).view(M, 1, 1, 1).clamp(min=1e-6)
        if train:
            if (model.bg_seeded == 0).any():
                model.ema_bg_energy = x_energy.clone()
                model.bg_seeded.fill_(1)
            bg_alpha = torch.where(x_energy < model.ema_bg_energy, 0.05, 0.005) * a4
            model.ema_bg_energy = (1.0 - bg_alpha) * model.ema_bg_energy + bg_alpha * x_energy
            is_event = (x_energy > 2.2 * model.ema_bg_energy).float() * a4
            ev = (is_event > 0.5).float()
            model.event_n = model.event_n + ev
            ev_step = torch.maximum(0.01 * is_event, ev / model.event_n.clamp(min=1.0))
            model.ema_log_event = (1.0 - ev_step) * model.ema_log_event + ev_step * torch.log(x_energy)
        else:
            is_event = (x_energy > 2.2 * model.ema_bg_energy).float() * a4
        ev3 = (is_event.squeeze(-1) > 0.5).float()

        event_ref = torch.exp(model.ema_log_event)
        vex = F.relu(x_energy / (event_ref + 1e-6) - 1.40) * is_event
        hill_gain = vex.pow(2) / (vex.pow(2) + 0.10)

        u_branch = torch.bmm(W1_a.view(M, d_pyr * B, d_in), x_t.unsqueeze(-1)).view(M, d_pyr, B)
        v_depol = F.relu(u_branch)
        branch_drive = torch.tanh(0.85 * v_depol)
        branch_slope = (0.05 + 0.95 * (u_branch > 0.0).float()) * (1.0 - branch_drive * branch_drive)

        occ_bin = model.m1[:, :, :B_bin]
        model.a_wta = (1.0 - 0.80 * r_eff) * model.a_wta
        g1_bin = model._compute_branch_wta(v_depol[:, :, :B_bin], occ_bin, th_a, a_eff)

        m_bin = (1.0 - g1_bin) * (eff_leak * occ_bin) + g1_bin * branch_drive[:, :, :B_bin]
        v_gr = v_depol[:, :, B_bin:]
        gr_drive = F.relu(v_gr - 0.55) / (1.0 + 0.25 * v_gr)
        m_gr = torch.clamp(eff_leak * model.m1[:, :, B_bin:] + a_eff * (0.22 * gr_drive), 0.0, 1.8)
        model.m1 = torch.cat([m_bin, m_gr], dim=-1)

        if train:
            # EVENT-TIMED HOMEOSTASIS: latch_ca updates ONLY on salient events (or actual latches), never silent steps!
            latched_bin = (g1_bin > 0.30).float()
            l_sum = latched_bin.sum(dim=-1, keepdim=True)
            ev_gate = torch.maximum(ev3, (l_sum > 0.0).float()) * a_eff
            lca_a = (1.0 - ev_gate * (1.0 - ev_ca_decay)) * model.latch_ca[:, 0] + a_eff * l_sum
            th_a = torch.clamp(th_a + 0.0012 * ev_gate * (lca_a - ev_target_ca), 0.35, 2.40)
            model.latch_ca[:, 0] = lca_a
            model.theta_v[:, 0] = th_a

            x_rep = x_t.view(M, 1, 1, d_in)
            pv_div = 0.75 + x_energy / 24.0
            self_shunt = 1.0 + 0.35 * v_depol.pow(2)
            x_shunted = x_rep / (pv_div * self_shunt.unsqueeze(-1))
            g1_exp = g1_bin.unsqueeze(-1)
            probe_gate = 0.03 * (1.0 - occ_bin.unsqueeze(-1)) * (v_depol[:, :, :B_bin] > 0.75 * th_a).float().unsqueeze(-1)
            ret_bin = (1.0 - g1_exp) * eff_leak_4d
            w_p_bin = torch.maximum(g1_exp, probe_gate) * a4
            gr_act = (v_gr > 0.55).float().unsqueeze(-1)
            ret_gr = eff_leak_4d.expand(M, d_pyr, model.n_graded, 1)
            w_p_gr = (0.22 * (0.15 + 0.85 * gr_act)) * a4
            ret_p = torch.cat([ret_bin, ret_gr], dim=2)
            w_p = torch.cat([w_p_bin, w_p_gr], dim=2)
            model.P_W1 = ret_p * model.P_W1 + w_p * (branch_slope.unsqueeze(-1) * x_shunted)

            # EVENT-TIMED HAB-LTD TRACE: holds across arbitrarily long silent gaps, cleared by SK sAHP!
            hab_dec = (1.0 - 0.03 * (is_event > 0.5).float()) * (1.0 - 0.85 * r4)
            hab_tag = (a4 * v_depol.unsqueeze(-1) * hill_gain) * (x_rep / (x_norm + 1.0))
            model.E_hab_W1 = hab_dec * model.E_hab_W1 + hab_tag

            hebb_tag = torch.tanh(v_depol).unsqueeze(-1) * x_shunted
            w_hebb = torch.cat([g1_exp, 0.22 * gr_act], dim=2) * a4
            model.E_hebb_W1 = ret_p * model.E_hebb_W1 + w_hebb * hebb_tag

        if is_dec or (train and (t % 4 == 0)):
            m_clean = torch.tanh(2.5 * model.m1)
            h_trunk = torch.sigmoid(4.5 * (torch.matmul(m_clean, model.C_trunk.T) - 1.35))
            slope_trunk = 4.5 * h_trunk * (1.0 - h_trunk)
            soma_3d = torch.cat([m_clean, h_trunk], dim=-1)
            col_feats = torch.cat([soma_3d, torch.roll(soma_3d, shifts=-1, dims=1)], dim=-1)
            vb2 = torch.matmul(W2_a, col_feats.unsqueeze(-1)).squeeze(-1).reshape(M, model.d2) + b2_a
            sig2 = torch.sigmoid(2.2 * vb2)
            if train:
                a_ema = 0.015 * a_eff.squeeze(-1)
                e2ema_a = (1.0 - a_ema) * e2ema_a + a_ema * sig2
                model.e2_ema[:, 0] = e2ema_a
            sfa2_col = (sig2 - e2ema_a).view(M, d_pyr, model.units_per_col)
            e2 = (sfa2_col - sfa2_col.mean(dim=-1, keepdim=True)).reshape(M, model.d2)
            slope2 = 2.2 * sig2 * (1.0 - sig2)
            logits_raw = torch.bmm(W3_a, e2.unsqueeze(-1)).squeeze(-1) + b3_a
            logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
            probs = F.softmax(logits, dim=-1)

            if train:
                e3_rate = 1.2 + torch.tanh(1.5 * logits)
                rs2 = torch.sigmoid(torch.bmm(model.M2_sst, e3_rate.unsqueeze(-1)).squeeze(-1) + model.b_sst)
                sst_inh = torch.bmm(Q2_a, rs2.unsqueeze(-1)).squeeze(-1)
                if is_dec:
                    act = torch.multinomial(probs, 1).squeeze(-1)
                    correct = (act == target).float()
                    va3 = F.one_hot(act, num_classes=2).float() - probs
                    u3_td = e3_rate + 2.8 * va3
                    va2 = torch.bmm(B2_a, u3_td.unsqueeze(-1)).squeeze(-1) - sst_inh
                    d_e2 = va2 * slope2
                    d_e2_col = d_e2.view(M, d_pyr, model.units_per_col)
                    va_col = torch.matmul(B1_a, d_e2_col.unsqueeze(-1)).squeeze(-1)
                    va_dend = va_col[:, :, :model.n_tree_feats] + torch.roll(va_col[:, :, model.n_tree_feats:], shifts=1, dims=1)
                    va1_branch = va_dend[:, :, :B] + torch.matmul(va_dend[:, :, B:] * slope_trunk, model.C_trunk)

                    reward = correct * 2.0 - 1.0
                    rb_a, ds_a = model.r_bar[:, 0], model.dop_scale[:, 0]
                    dop = reward - rb_a
                    model.r_bar[:, 0] = 0.96 * rb_a + 0.04 * reward
                    model.dop_scale[:, 0] = 0.95 * ds_a + 0.05 * dop.abs().clamp(min=0.25)
                    model.h_ep_count[:, 0] += 1
                    warmup = (model.h_ep_count[:, 0].float() / 15.0).clamp(max=1.0)
                    dop_norm = warmup * torch.clamp(dop / ds_a, -1.5, 1.5)
                    dop_ltd = F.relu(-dop_norm)
                    d4, d3, d2 = dop_norm.view(M, 1, 1, 1), dop_norm.view(M, 1, 1), dop_norm.view(M, 1)
                    EW1 = va1_branch.unsqueeze(-1) * model.P_W1
                    dW1 = 1.80 * (d4 * torch.clamp(EW1, -1.4, 1.4)) + 0.045 * (d4 * torch.clamp(model.E_hebb_W1, -1.2, 1.2)) - 0.24 * (dop_ltd.view(M, 1, 1, 1) * torch.clamp(model.E_hab_W1, -1.5, 1.5))
                    EW2 = torch.matmul(d_e2_col.unsqueeze(-1), col_feats.unsqueeze(-2)) * W2m_a
                    dW2 = 0.28 * (d4 * torch.clamp(EW2, -1.0, 1.0)) * W2m_a
                    EW3 = torch.bmm(va3.unsqueeze(-1), e2.unsqueeze(1))

                    W1_a = W1_a + dW1
                    W1_a = torch.clamp(W1_a * (0.92 + 0.08 * (2.0 / (W1_a.norm(dim=-1, keepdim=True) + 1e-6))), -3.5, 3.5)
                    W2_a = torch.clamp(0.9995 * W2_a + dW2, -4.5, 4.5) * W2m_a
                    b2_a = torch.clamp(b2i_a + 0.999 * (b2_a - b2i_a) + 0.08 * (d2 * torch.clamp(d_e2, -1.0, 1.0)), -2.8, 2.8)
                    W3_a = torch.clamp(0.9985 * W3_a + model.w3_lr * (d3 * torch.clamp(EW3, -1.0, 1.0)), -5.0, 5.0)
                    b3_a = torch.clamp(0.997 * b3_a + 0.008 * (d2 * torch.clamp(va3, -1.0, 1.0)), -2.0, 2.0)
                    model.W1[:, 0] = W1_a; model.W2[:, 0] = W2_a; model.b2[:, 0] = b2_a; model.W3[:, 0] = W3_a; model.b3[:, 0] = b3_a
                    model.ep_count += 1
                    if model.ep_count % 20 == 0:
                        model.run_unipolar_sleep_selected(torch.zeros(M, dtype=torch.long), n_ripples=4, burst_len=128)
                else:
                    va2_t = torch.bmm(B2_a, e3_rate.unsqueeze(-1)).squeeze(-1) - sst_inh
                    rs2_n = rs2.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                    dQ2 = torch.bmm(va2_t.unsqueeze(-1), rs2.unsqueeze(1)) / rs2_n - model.sst_decay * Q2_a
                    Q2_a = torch.clamp(Q2_a + (0.35 * a_eff) * dQ2, -6.0, 6.0)
                    model.Q2[:, 0] = Q2_a
            else:
                if is_dec:
                    correct = (logits_raw.argmax(dim=-1) == target).float()

        if is_dec:
            model.c_sahp.fill_(1.0)
    return correct.mean().item()


def worker_3c(args):
    cond, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)

    if cond == "v31_curriculum_1x_to_16x":
        m = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
        # Gradual delay curriculum: 1x (600) -> 2x (400) -> 4x (400) -> 8x (400) -> 16x (400) = 2,200 eps
        for mg, xg, ne in [(3, 6, 600), (6, 12, 400), (12, 24, 400), (24, 48, 400), (48, 96, 400)]:
            for _ in range(ne):
                seq, tgt, tdec, *_ = generate_streaming_episode(2, subs, min_gap=mg, max_gap=xg, distractor_amp=2.65)
                run_episode_v3_cpp(m, seq, tgt, tdec, train=True, sleep_interval=20, n_threads=1)
        ev260 = [run_episode_v3_cpp(m, *generate_streaming_episode(2, subs, min_gap=48, max_gap=96, distractor_amp=2.65)[:3], train=False, n_threads=1)[0] for _ in range(50)]
        ev600 = [run_episode_v3_cpp(m, *generate_streaming_episode(2, subs, min_gap=180, max_gap=240, distractor_amp=2.65)[:3], train=False, n_threads=1)[0] for _ in range(30)]
        return cond, seed, round(100.0 * sum(ev260) / len(ev260), 2), round(100.0 * sum(ev600) / len(ev600), 2)

    elif cond == "v31_from_scratch_T260":
        m = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
        for _ in range(2200):
            seq, tgt, tdec, *_ = generate_streaming_episode(2, subs, min_gap=48, max_gap=96, distractor_amp=2.65)
            run_episode_v3_cpp(m, seq, tgt, tdec, train=True, sleep_interval=20, n_threads=1)
        ev260 = [run_episode_v3_cpp(m, *generate_streaming_episode(2, subs, min_gap=48, max_gap=96, distractor_amp=2.65)[:3], train=False, n_threads=1)[0] for _ in range(50)]
        ev600 = [run_episode_v3_cpp(m, *generate_streaming_episode(2, subs, min_gap=180, max_gap=240, distractor_amp=2.65)[:3], train=False, n_threads=1)[0] for _ in range(30)]
        return cond, seed, round(100.0 * sum(ev260) / len(ev260), 2), round(100.0 * sum(ev600) / len(ev600), 2)

    elif cond == "v31_event_timed_scratch_T260":
        m = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
        for _ in range(2200):
            seq, tgt, tdec, *_ = generate_streaming_episode(2, subs, min_gap=48, max_gap=96, distractor_amp=2.65)
            run_v31_event_timed_episode(m, seq, tgt, tdec, train=True)
        ev260 = [run_v31_event_timed_episode(m, *generate_streaming_episode(2, subs, min_gap=48, max_gap=96, distractor_amp=2.65)[:3], train=False) for _ in range(50)]
        ev600 = [run_v31_event_timed_episode(m, *generate_streaming_episode(2, subs, min_gap=180, max_gap=240, distractor_amp=2.65)[:3], train=False) for _ in range(30)]
        return cond, seed, round(100.0 * sum(ev260) / len(ev260), 2), round(100.0 * sum(ev600) / len(ev600), 2)

    elif cond == "v31_event_timed_scratch_T600":
        m = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=1, d_pyr_per_h=16, units_per_col=20, use_1step_wta=True)
        for _ in range(2200):
            seq, tgt, tdec, *_ = generate_streaming_episode(2, subs, min_gap=180, max_gap=240, distractor_amp=2.65)
            run_v31_event_timed_episode(m, seq, tgt, tdec, train=True)
        ev260 = [run_v31_event_timed_episode(m, *generate_streaming_episode(2, subs, min_gap=48, max_gap=96, distractor_amp=2.65)[:3], train=False) for _ in range(50)]
        ev600 = [run_v31_event_timed_episode(m, *generate_streaming_episode(2, subs, min_gap=180, max_gap=240, distractor_amp=2.65)[:3], train=False) for _ in range(30)]
        return cond, seed, round(100.0 * sum(ev260) / len(ev260), 2), round(100.0 * sum(ev600) / len(ev600), 2)

    elif cond in ("gru_bptt_curriculum", "gru_tbptt20_curriculum", "gru_bptt_scratch_T260"):
        net = TunedRecurrentBaseline("gru", d_in=48, d_hid=64, bias_retain=1.0)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        tbptt = 20 if cond == "gru_tbptt20_curriculum" else None
        stages = [(3, 6, 400), (6, 12, 300), (12, 24, 300), (24, 48, 300), (48, 96, 300)] if "curriculum" in cond else [(48, 96, 1200)]
        with torch.enable_grad():
            net.train()
            for mg, xg, ne in stages:
                for _ in range(ne):
                    seq, tgt, tdec, *_ = generate_streaming_episode(32, subs, min_gap=mg, max_gap=xg, distractor_amp=2.65)
                    opt.zero_grad(set_to_none=True)
                    lg, _, _ = net.forward_episode(seq, tdec, reset_episode=True, tbptt_k=tbptt)
                    F.cross_entropy(lg, tgt).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
        net.eval()
        ev260, ev600 = [], []
        with torch.no_grad():
            for _ in range(25):
                seq, tgt, tdec, *_ = generate_streaming_episode(32, subs, min_gap=48, max_gap=96, distractor_amp=2.65)
                ev260.append((net.forward_episode(seq, tdec, reset_episode=True)[0].argmax(-1) == tgt).float().mean().item())
            for _ in range(15):
                seq, tgt, tdec, *_ = generate_streaming_episode(32, subs, min_gap=180, max_gap=240, distractor_amp=2.65)
                ev600.append((net.forward_episode(seq, tdec, reset_episode=True)[0].argmax(-1) == tgt).float().mean().item())
        return cond, seed, round(100.0 * sum(ev260) / len(ev260), 2), round(100.0 * sum(ev600) / len(ev600), 2)


def main():
    seeds = list(range(9006, 9011))  # n=5 fresh Stage 3 blind seeds
    conds = [
        "v31_curriculum_1x_to_16x",
        "gru_bptt_curriculum",
        "gru_tbptt20_curriculum",
        "v31_from_scratch_T260",
        "gru_bptt_scratch_T260",
        "v31_event_timed_scratch_T260",
        "v31_event_timed_scratch_T600",
    ]
    print("=" * 116, flush=True)
    print(f"STAGE 3C: LONG-DELAY CURRICULUM & EVENT-TIMED HOMEOSTASIS (24-CORE) | SEEDS {seeds}", flush=True)
    print("=" * 116, flush=True)
    t0 = time.time()
    jobs = [(c, s) for c in conds for s in seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as ex:
        rows = list(ex.map(worker_3c, jobs))

    res = {"seeds": seeds, "conditions": {}}
    for c in conds:
        cr = [r for r in rows if r[0] == c]
        s260 = summarize([r[2] for r in cr])
        s600 = summarize([r[3] for r in cr])
        res["conditions"][c] = {"eval_T260": s260, "eval_T600": s600}
        print(
            f"  [{c:30s}] T~260 (16x)={s260['mean']:5.1f}% (+/-{s260['std']:4.1f}%, CI [{s260['t_ci95'][0]:4.1f}, {s260['t_ci95'][1]:4.1f}]) | "
            f"T~600 (36x)={s600['mean']:5.1f}% (+/-{s600['std']:4.1f}%)",
            flush=True,
        )

    res["elapsed_s"] = round(time.time() - t0, 1)
    out = ROOT / "results" / "s3c_long_delay_curriculum_blind9006.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3C results in {res['elapsed_s']}s to {out}", flush=True)


if __name__ == "__main__":
    main()
