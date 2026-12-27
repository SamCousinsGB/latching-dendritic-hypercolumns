import json
import os
import time
from pathlib import Path
import torch

from .benchmarks.streaming_xor import (
    generate_streaming_episode,
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
    measure_subspace_energy,
)
from .diagnostics import EarlyAbortError, check_dendritic_health
from .models.dendritic_circuit import HierarchicalDendriticCircuit, count_model_budgets
from .models.rflo_baseline import ContinuousGatedRFLOBaseline


def run_dendritic_stream(
    subspaces,
    model=None,
    M=48,
    num_episodes=1500,
    d_in=48,
    min_gap=3,
    max_gap=6,
    ctx_amp=1.25,
    ev_amp=1.25,
    distractor_amp=2.65,
    sleep_interval=20,
    mode="full",
    hp_overrides=None,
    train=True,
    verbose_progress=False,
    return_diagnostics=False,
    log_interval=100,
    fail_fast=False,
    use_external_reset=False,
    device="cpu",
):
    if model is None:
        model = HierarchicalDendriticCircuit(
            M=M,
            d_in=d_in,
            mode=mode,
            hp_overrides=hp_overrides,
            device=device,
        )

    acc_history = []
    subspace_history = []
    baseline_subspaces = None
    probe = None

    for ep in range(num_episodes):
        seq, target, t_dec, reset_sched, cue_times, dist_times, cues = generate_streaming_episode(
            model.M,
            subspaces=subspaces,
            d_in=d_in,
            min_gap=min_gap,
            max_gap=max_gap,
            ctx_amp=ctx_amp,
            ev_amp=ev_amp,
            distractor_amp=distractor_amp,
            device=device,
        )

        is_diag_step = (
            ep in (0, 50)
            or (ep > 0 and ep % log_interval == 0)
            or (return_diagnostics and ep % 250 == 0)
            or ep == num_episodes - 1
        )
        track_health = train and is_diag_step and (
            verbose_progress or return_diagnostics or fail_fast
        )
        dec_slp2 = 0.0
        dec_va1 = 0.0
        dec_ent = 0.0
        ep_latches = torch.zeros(model.M, model.d_pyr, model.B, device=device)

        rec_probe = None
        if return_diagnostics and (ep == num_episodes - 1):
            rec_probe = {
                "cue_times": cue_times,
                "dist_times": dist_times,
                "t_dec": t_dec,
                "cues": [c[0].item() for c in cues],
                "target": target[0].item(),
                "g1": [],
                "m1": [],
                "u_pos": [],
            }
            probe = rec_probe

        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            latched_now, slp2_val, va1_val, ent_val = model.step(
                seq[t_idx],
                neuromod_reset=reset_sched[t_idx] if use_external_reset else None,
                is_decision=is_dec,
                train=train,
                track_health=track_health,
                rec_probe=rec_probe,
            )
            if reset_sched[t_idx] == 0.0:
                ep_latches = ep_latches + latched_now

            if is_dec:
                if track_health and slp2_val is not None:
                    dec_slp2 = slp2_val.item()
                    dec_va1 = va1_val.item()
                    dec_ent = ent_val.item()
                if train:
                    ep_acc = model.apply_dopamine(target, sleep_interval=sleep_interval)
                else:
                    ep_acc = (model.last_act == target).float().mean().item()

        acc_history.append(ep_acc)

        if track_health:
            p_c, p_e, p_d = measure_subspace_energy(model.W1, subspaces)
            p_task = p_c + p_e
            if baseline_subspaces is None:
                baseline_subspaces = (p_task, p_d)
            p_task0, p_dist0 = baseline_subspaces

            latches_per_tree = ep_latches.sum(dim=-1).mean().item()
            th_mean = model.theta_v.mean().item()
            rec_acc = 100.0 * (sum(acc_history[-80:]) / len(acc_history[-80:]))

            if return_diagnostics and (ep % 250 == 0 or ep == num_episodes - 1):
                subspace_history.append((ep, p_c, p_e, p_d))

            status, abort_reason = check_dendritic_health(
                ep=ep,
                rec_acc=rec_acc,
                p_task=p_task,
                p_dist=p_d,
                p_task0=p_task0,
                p_dist0=p_dist0,
                mean_slp2=dec_slp2,
                mean_va1=dec_va1,
                latches_per_tree=latches_per_tree,
                weights_ok=bool(
                    torch.isfinite(model.W1).all()
                    and torch.isfinite(model.W2).all()
                    and torch.isfinite(model.W3).all()
                ),
            )

            should_print = verbose_progress and (
                ep in (0, 50)
                or (ep > 0 and ep % log_interval == 0)
                or ep == num_episodes - 1
            )
            if should_print:
                dt_str = f"{p_task - p_task0:+5.1f}"
                dd_str = f"{p_d - p_dist0:+5.1f}"
                cos_b1, cos_b2 = model.feedback_alignment_scores()
                print(
                    f"    [Ep {ep:4d}/{num_episodes} | {status:4s}] "
                    f"Acc: {rec_acc:5.1f}% | "
                    f"Task: {p_task:4.1f}% ({dt_str}) | "
                    f"Dist: {p_d:4.1f}% ({dd_str}) | "
                    f"Latch: {latches_per_tree:3.1f}/tr (th:{th_mean:.2f}) | "
                    f"slp2:{dec_slp2:.2f} | |va1|:{dec_va1:.3f} | H:{dec_ent:.2f}b | "
                    f"cosB1:{cos_b1:.2f} B2:{cos_b2:.2f}",
                    flush=True,
                )

            if fail_fast and abort_reason is not None:
                raise EarlyAbortError(
                    f"[ABORT @ Ep {ep}/{num_episodes}] {abort_reason}"
                )

    window = min(100, len(acc_history))
    final_acc = sum(acc_history[-window:]) / window
    if return_diagnostics:
        W_norm = model.W1 / (model.W1.norm(dim=-1, keepdim=True) + 1e-6)
        gram = torch.matmul(W_norm, W_norm.transpose(-1, -2))
        B = model.B
        off_diag_abs = (gram.abs().sum(dim=(-1, -2)) - B) / (B * (B - 1))
        mean_abs_cos = off_diag_abs.mean().item()
        cos_b1, cos_b2 = model.feedback_alignment_scores()
        l_active = model.L_lat.masked_select(model.tril_mask.bool())
        probe["sat_stats"] = {
            "W1_max_clamp_%": 100.0 * (model.W1.abs() >= 3.499).float().mean().item(),
            "theta_floor_%": 100.0 * (model.theta_v <= 0.351).float().mean().item(),
            "L_lat_ceil_%": 100.0 * (l_active >= 2.499).float().mean().item(),
            "cos_B1_W2T": cos_b1,
            "cos_B2_W3T": cos_b2,
        }
        return model, final_acc, acc_history, subspace_history, probe, mean_abs_cos
    return model, final_acc


def run_rflo_stream(
    subspaces,
    model=None,
    M=48,
    num_episodes=1500,
    d_in=48,
    min_gap=3,
    max_gap=6,
    distractor_amp=2.65,
    sleep_interval=20,
    use_hab_ltd=False,
    one_step_tbptt=False,
    train=True,
    device="cpu",
):
    if model is None:
        model = ContinuousGatedRFLOBaseline(
            M=M,
            d_in=d_in,
            use_hab_ltd=use_hab_ltd,
            one_step_tbptt=one_step_tbptt,
            device=device,
        )

    acc_hist = []
    for _ in range(num_episodes):
        seq, targ, t_dec, reset_sched, _, _, _ = generate_streaming_episode(
            model.M,
            subspaces=subspaces,
            d_in=d_in,
            min_gap=min_gap,
            max_gap=max_gap,
            distractor_amp=distractor_amp,
            device=device,
        )
        ep_acc = 0.0
        for t_idx in range(len(seq)):
            is_dec = t_idx == t_dec
            model.step(
                seq[t_idx],
                neuromod_reset=reset_sched[t_idx],
                is_decision=is_dec,
                train=train,
            )
            if is_dec:
                if train:
                    ep_acc = model.apply_dopamine(targ, sleep_interval=sleep_interval)
                else:
                    ep_acc = (model.last_act == targ).float().mean().item()
        acc_hist.append(ep_acc)

    window = min(100, len(acc_hist))
    p_c, p_e, p_d = measure_subspace_energy(model.W_in, subspaces)
    return model, sum(acc_hist[-window:]) / window, (p_c, p_e, p_d)


def run_full_suite(
    seed=2026,
    d_in=48,
    B_branches=8,
    K_trunks=24,
    w2_density=0.50,
    M_eval=48,
    T_episodes=1500,
    swap_episodes=900,
    sleep_int=20,
    core_only=False,
    skip_ablations=False,
    fail_fast=True,
    save_json=None,
    device=None,
    num_threads=8,
):
    torch.set_grad_enabled(False)
    torch.manual_seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and num_threads is not None:
        torch.set_num_threads(min(num_threads, os.cpu_count() or num_threads))
    t_start = time.time()

    subspaces = make_random_subspaces(d_in=d_in, device=device, seed=seed)
    dend_params, rflo_params, dend_state = count_model_budgets(
        d_in=d_in, d_pyr=16, B=B_branches, K=K_trunks, w2_density=w2_density
    )

    results = {
        "config": {
            "seed": seed,
            "d_in": d_in,
            "B_branches": B_branches,
            "K_trunks": K_trunks,
            "w2_density": w2_density,
            "M_eval": M_eval,
            "T_episodes": T_episodes,
            "swap_episodes": swap_episodes,
            "sleep_int": sleep_int,
            "device": device,
            "dend_params": dend_params,
            "rflo_params": rflo_params,
            "dend_state": dend_state,
        },
        "exp1": {},
        "exp2_horizons": [],
        "exp3_swap": {},
        "telemetry": {},
    }

    print("=" * 124)
    print(
        "EXPERIMENT 1: CONTINUOUS-STREAM HIERARCHICAL UNIPOLAR DENDRITIC CIRCUIT "
        f"(48D Higher-Rank, B={B_branches}, Trunks={K_trunks}, ZERO Resets)"
    )
    print("=" * 124)
    print(
        f"  Local {int(100 * w2_density)}% 2-tree microcolumns (8x faster), resting-b2 homeostasis, soft-capped train logits,\n"
        "  un-damped volley Hill Hab-LTD (dop<0), deadlock-free WTA ODE, unipolar SWR sleep (R=256).\n"
        f"  Forward Budget -> Dendritic: {dend_params:,} active params (O(1) state={dend_state:,}) | "
        f"Gated RFLO: {rflo_params:,} params."
    )
    print("-" * 124)

    try:
        t_d0 = time.time()
        dend_model, full_acc, acc_hist, sub_hist, probe, mean_abs_cos = run_dendritic_stream(
            subspaces=subspaces,
            M=M_eval,
            num_episodes=T_episodes,
            d_in=d_in,
            sleep_interval=sleep_int,
            mode="full",
            verbose_progress=True,
            return_diagnostics=True,
            log_interval=100,
            fail_fast=fail_fast,
            device=device,
        )
    except EarlyAbortError as err:
        print(f"\n  ! {err}", flush=True)
        print(
            "  ! Running diagnostic trio (No-Hab-LTD, Hab-RFLO, 1-Step TBPTT @ 600 eps) before exit...\n",
            flush=True,
        )
        diag_eps = min(600, T_episodes)
        _, nh_acc = run_dendritic_stream(
            subspaces=subspaces,
            M=M_eval,
            num_episodes=diag_eps,
            d_in=d_in,
            sleep_interval=sleep_int,
            mode="no_hab_ltd",
            verbose_progress=True,
            log_interval=200,
            fail_fast=False,
            device=device,
        )
        _, rh_acc, rh_e = run_rflo_stream(
            subspaces=subspaces,
            M=M_eval,
            num_episodes=diag_eps,
            d_in=d_in,
            sleep_interval=sleep_int,
            use_hab_ltd=True,
            device=device,
        )
        _, tb_acc, tb_e = run_rflo_stream(
            subspaces=subspaces,
            M=M_eval,
            num_episodes=diag_eps,
            d_in=d_in,
            sleep_interval=sleep_int,
            one_step_tbptt=True,
            device=device,
        )
        print(
            f"\n  DIAGNOSTIC SUMMARY (@{diag_eps} eps) -> "
            f"Dend(No-Hab): {100*nh_acc:5.1f}% | Hab-RFLO: {100*rh_acc:5.1f}% (Dist:{rh_e[2]:4.1f}%) | "
            f"1-Step TBPTT: {100*tb_acc:5.1f}% (Dist:{tb_e[2]:4.1f}%)",
            flush=True,
        )
        results["aborted"] = str(err)
        results["diagnostic_trio"] = {
            "no_hab_acc": nh_acc,
            "hab_rflo_acc": rh_acc,
            "hab_rflo_dist": rh_e[2],
            "tbptt_acc": tb_acc,
            "tbptt_dist": tb_e[2],
        }
        if save_json:
            Path(save_json).parent.mkdir(parents=True, exist_ok=True)
            Path(save_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        return results

    t_dend = time.time() - t_d0
    sat = probe["sat_stats"]
    p_c_f, p_e_f, p_d_f = measure_subspace_energy(dend_model.W1, subspaces)
    results["exp1"]["full_dendritic"] = {
        "acc": full_acc,
        "mean_abs_cos": mean_abs_cos,
        "task_energy": p_c_f + p_e_f,
        "dist_energy": p_d_f,
        "elapsed_s": t_dend,
        "subspace_history": sub_hist,
    }
    results["telemetry"]["sat_stats"] = sat
    print("-" * 124)
    print(
        f"  * FULL HIERARCHICAL DENDRITIC STREAM (Zero Resets, Unipolar SWR)    : {100 * full_acc:5.1f}% "
        f"[|cos|:{mean_abs_cos:.2f} | cosB1:{sat['cos_B1_W2T']:.2f} B2:{sat['cos_B2_W3T']:.2f} | {t_dend:.1f}s]",
        flush=True,
    )

    rflo_hab_model = None
    if not core_only:
        t0 = time.time()
        nh_model, nh_acc = run_dendritic_stream(
            subspaces=subspaces,
            M=M_eval,
            num_episodes=T_episodes,
            d_in=d_in,
            sleep_interval=sleep_int,
            mode="no_hab_ltd",
            device=device,
        )
        _, _, nh_dist = measure_subspace_energy(nh_model.W1, subspaces)
        nh_dt = time.time() - t0
        results["exp1"]["no_hab_ltd"] = {"acc": nh_acc, "dist_energy": nh_dist, "elapsed_s": nh_dt}
        print(
            f"  0. Control: Dendritic Stream WITHOUT Hab-LTD (Pure Apical + Hebb)   : {100 * nh_acc:5.1f}% "
            f"[Dist Energy: {nh_dist:4.1f}% | {nh_dt:.1f}s]",
            flush=True,
        )

        t_r0 = time.time()
        rflo_hab_model, rflo_hab_acc, rflo_hab_e = run_rflo_stream(
            subspaces=subspaces,
            M=M_eval,
            num_episodes=T_episodes,
            d_in=d_in,
            sleep_interval=sleep_int,
            use_hab_ltd=True,
            device=device,
        )
        rh_dt = time.time() - t_r0
        results["exp1"]["rflo_hab"] = {
            "acc": rflo_hab_acc,
            "dist_energy": rflo_hab_e[2],
            "elapsed_s": rh_dt,
        }
        print(
            f"  1. Fair Gated RFLO + Identical Hill Hab-LTD (Continuous)            : {100 * rflo_hab_acc:5.1f}% "
            f"[Dist Energy: {rflo_hab_e[2]:4.1f}% | {rh_dt:.1f}s]",
            flush=True,
        )

        t0 = time.time()
        _, rflo_std_acc, rflo_std_e = run_rflo_stream(
            subspaces=subspaces,
            M=M_eval,
            num_episodes=T_episodes,
            d_in=d_in,
            sleep_interval=sleep_int,
            use_hab_ltd=False,
            device=device,
        )
        rs_dt = time.time() - t0
        results["exp1"]["rflo_std"] = {
            "acc": rflo_std_acc,
            "dist_energy": rflo_std_e[2],
            "elapsed_s": rs_dt,
        }
        print(
            f"  2. Standard Gated RFLO / e-prop (Continuous Stream, No Hab-LTD)     : {100 * rflo_std_acc:5.1f}% "
            f"[Dist Energy: {rflo_std_e[2]:4.1f}% | {rs_dt:.1f}s]",
            flush=True,
        )

        t0 = time.time()
        _, tbptt_acc, tbptt_e = run_rflo_stream(
            subspaces=subspaces,
            M=M_eval,
            num_episodes=T_episodes,
            d_in=d_in,
            sleep_interval=sleep_int,
            one_step_tbptt=True,
            device=device,
        )
        tb_dt = time.time() - t0
        results["exp1"]["tbptt_1step"] = {
            "acc": tbptt_acc,
            "dist_energy": tbptt_e[2],
            "elapsed_s": tb_dt,
        }
        print(
            f"  3. Online 1-Step Truncated BPTT (Exact W^T, O(1) Temporal Unroll)   : {100 * tbptt_acc:5.1f}% "
            f"[Dist Energy: {tbptt_e[2]:4.1f}% | {tb_dt:.1f}s]",
            flush=True,
        )

        if not skip_ablations:
            ablation_specs = [
                ("no_trunk", "4. Ablation: Without Oblique Ca2+ Coincidence Trunks (Basal Only)  "),
                ("no_latch", "5. Ablation: Without Dendritic Plateau Write-Protection            "),
                ("no_sst", "6. Ablation: Without Martinotti SST Tonic Apical Cancellation      "),
                ("no_sleep", "7. Ablation: Without Strictly Unipolar Sleep Covariance Alignment  "),
                ("erased_hab", "8. Ablation: Latch-Erased Distractor Habituation Trace             "),
                ("naive_oja", "9. Classical Unsupervised Oja PCA (Captured by 4.5x Distractors)   "),
            ]
            for mode_key, label in ablation_specs:
                t0 = time.time()
                abl_model, abl_acc = run_dendritic_stream(
                    subspaces=subspaces,
                    M=M_eval,
                    num_episodes=T_episodes,
                    d_in=d_in,
                    sleep_interval=sleep_int,
                    mode=mode_key,
                    device=device,
                )
                _, _, abl_dist = measure_subspace_energy(abl_model.W1, subspaces)
                abl_dt = time.time() - t0
                results["exp1"][f"ablation_{mode_key}"] = {
                    "acc": abl_acc,
                    "dist_energy": abl_dist,
                    "elapsed_s": abl_dt,
                }
                print(
                    f"  {label}: {100 * abl_acc:5.1f}% [Dist Energy: {abl_dist:4.1f}% | {abl_dt:.1f}s]",
                    flush=True,
                )

    print("\n" + "=" * 124)
    print(
        "EXPERIMENT 2: ZERO-SHOT LONG-HORIZON O(1) MEMORY SCALING "
        "(No Retraining - The BPTT / Transformer Bottleneck)"
    )
    print("-" * 124)
    print(
        "  Horizon | Gap Range | Avg Steps T | Dendritic Acc (O(1) Mem) | "
        "Hab-RFLO Acc | BPTT Tape Growth | Transformer Attn FLOPs"
    )
    print("-" * 124)
    horizons = [
        (" 1x (Train)", 3, 6),
        (" 3x Stretch", 10, 15),
        (" 8x Stretch", 25, 35),
        ("16x Stretch", 50, 70),
    ]
    base_T = 16.0
    for h_label, g_min, g_max in horizons:
        avg_T = 2.5 + 2.0 * (0.5 * (g_min + g_max)) + 4.5
        _, d_acc = run_dendritic_stream(
            subspaces=subspaces,
            model=dend_model,
            num_episodes=120,
            d_in=d_in,
            min_gap=g_min,
            max_gap=g_max,
            train=False,
            device=device,
        )
        if rflo_hab_model is not None:
            _, r_acc, _ = run_rflo_stream(
                subspaces=subspaces,
                model=rflo_hab_model,
                num_episodes=120,
                d_in=d_in,
                min_gap=g_min,
                max_gap=g_max,
                train=False,
                device=device,
            )
            r_str = f"{100 * r_acc:5.1f}%"
        else:
            r_acc = None
            r_str = "  N/A "
        bptt_mult = avg_T / base_T
        attn_mult = bptt_mult ** 2
        results["exp2_horizons"].append(
            {
                "label": h_label.strip(),
                "gap_range": [g_min, g_max],
                "avg_T": avg_T,
                "dendritic_acc": d_acc,
                "rflo_hab_acc": r_acc,
                "bptt_mult": bptt_mult,
                "attn_mult": attn_mult,
            }
        )
        print(
            f"  {h_label} | {g_min:2d}..{g_max:2d}    |    ~{avg_T:5.1f}   | "
            f"         {100 * d_acc:5.1f}%          |    {r_str}    | "
            f"    {bptt_mult:5.1f}x O(T)    |      {attn_mult:6.1f}x O(T^2)",
            flush=True,
        )

    print("\n" + "=" * 124)
    print(
        "EXPERIMENT 3: ADVERSARIAL MID-LIFETIME SUBSPACE SWAP "
        "(Old Distractors -> New Cues | Old Cues -> 4.5x Distractors | Zero Reset)"
    )
    print("-" * 124)
    swapped_subspaces = make_adversarial_swapped_subspaces(subspaces, device=device)
    _, swap_acc, _, swap_sub_hist, _, _ = run_dendritic_stream(
        subspaces=swapped_subspaces,
        model=dend_model,
        num_episodes=swap_episodes,
        d_in=d_in,
        sleep_interval=sleep_int,
        train=True,
        verbose_progress=True,
        return_diagnostics=True,
        log_interval=150,
        fail_fast=False,
        device=device,
    )
    p_c_s, p_e_s, p_d_s = measure_subspace_energy(dend_model.W1, swapped_subspaces)
    results["exp3_swap"] = {
        "acc": swap_acc,
        "new_task_energy": p_c_s + p_e_s,
        "new_dist_energy": p_d_s,
        "subspace_history": swap_sub_hist,
    }
    print("-" * 124)
    print(
        f"  * POST-SWAP ONLINE RECOVERY (Ep {swap_episodes}, Zero Reset): {100 * swap_acc:5.1f}% | "
        f"New Task Energy: {p_c_s + p_e_s:4.1f}% | New Distractor (Old Task) Suppressed to: {p_d_s:4.1f}%"
    )

    print("\n" + "=" * 124)
    print("EXP 1 TELEMETRY: UNIPOLAR ALIGNMENT, CLAMP SATURATION & CONTINUOUS STREAM TRACE")
    print("-" * 124)
    print(
        f"  Unipolar SWR Alignment -> cos(B1_fb, W2^T): {sat['cos_B1_W2T']:.3f} | "
        f"cos(B2_fb, W3^T): {sat['cos_B2_W3T']:.3f}"
    )
    print(
        f"  Clamp-Boundary Check   -> |W1|==3.5: {sat['W1_max_clamp_%']:.2f}% | "
        f"theta_v==0.35: {sat['theta_floor_%']:.2f}% | L_lat==2.5: {sat['L_lat_ceil_%']:.2f}%"
    )
    print("-" * 124)
    print(
        f"  SINGLE-EPISODE CONTINUOUS TRACE (Animal 0, Pyr 0, Ep {T_episodes}) | "
        f"Cues={probe['cues']} at t={probe['cue_times']} | t_dec={probe['t_dec']} | Target={probe['target']}"
    )
    print(
        "  t  | Sensory Event   | ReLU(W1.x) [b0..b7]                              | "
        "Unipolar Plateau m1 >= 0 [b0..b7]"
    )
    print("-" * 124)
    for t_i in range(len(probe["g1"])):
        if t_i == probe["cue_times"][0]:
            ev = f"CTX      ({probe['cues'][0]:+.0f})"
        elif t_i == probe["cue_times"][1]:
            ev = f"EVID_A   ({probe['cues'][1]:+.0f})"
        elif t_i == probe["cue_times"][2]:
            ev = f"EVID_B   ({probe['cues'][2]:+.0f})"
        elif t_i in probe["dist_times"]:
            ev = "4.5x DISTRACT!"
        elif t_i > probe["t_dec"]:
            ev = "ITI (sAHP rst)"
        else:
            ev = "background    "
        u_s = ", ".join(f"{v:4.2f}" for v in probe["u_pos"][t_i])
        m_s = ", ".join(f"{v:4.2f}" for v in probe["m1"][t_i])
        print(f" {t_i:2d}  | {ev:14s} | [{u_s}] | [{m_s}]")

    total_elapsed = time.time() - t_start
    results["total_elapsed_s"] = total_elapsed
    print(
        f"\nCompleted full zero-reset continuous-stream benchmark suite in "
        f"{total_elapsed:.1f}s on {device.upper()}."
    )

    if save_json:
        out_path = Path(save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved JSON telemetry to {out_path}")

    return results
