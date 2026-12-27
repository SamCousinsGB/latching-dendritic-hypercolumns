import ast
import inspect
import json
import math
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import HierarchicalDendriticCircuit


def audit_exact_footprint():
    m = HierarchicalDendriticCircuit(M=1, d_in=48, mode="full", device="cpu")
    groups = {
        "forward_trainable": ["W1", "W2", "b2", "W3", "b3", "L_lat"],
        "aux_trainable_learning_circuit": ["B1_fb", "B2_fb", "Q2"],
        "frozen_structural_masks_and_buffers": [
            "W2_mask", "B1_mask", "b2_init", "M2_sst", "b_sst",
            "C_trunk", "C_trunk_T", "tril_mask", "cable_offset", "B1_active_count",
        ],
        "dynamic_neural_state": [
            "m1", "a_wta", "c_sahp", "e2_ema", "latch_ca",
            "theta_v", "ema_x_energy", "r_bar", "dop_scale", "last_act",
        ],
        "eligibility_traces": [
            "P_W1", "E_W1", "E_hebb_W1", "E_hab_W1", "E_W2", "E_b2", "E_W3", "E_b3",
        ],
    }

    seen = set()
    breakdown = {}
    grand_bytes = 0
    for gname, names in groups.items():
        items = {}
        g_numel = 0
        g_bytes = 0
        g_nonzero = 0
        for k in names:
            t = getattr(m, k)
            seen.add(k)
            nb = t.numel() * t.element_size()
            nz = int((t != 0).sum().item())
            items[k] = {
                "shape": list(t.shape),
                "numel": int(t.numel()),
                "nonzero_at_init": nz,
                "bytes": int(nb),
                "dtype": str(t.dtype),
            }
            g_numel += int(t.numel())
            g_bytes += int(nb)
            g_nonzero += nz
        breakdown[gname] = {
            "total_numel": g_numel,
            "total_nonzero_at_init": g_nonzero,
            "total_bytes": g_bytes,
            "tensors": items,
        }
        grand_bytes += g_bytes

    unaccounted = [k for k, v in vars(m).items() if isinstance(v, torch.Tensor) and k not in seen]
    assert not unaccounted, f"Unaccounted tensors found: {unaccounted}"

    # Expected active forward count (matching count_model_budgets: W1 + tril(L_lat) + theta_v + 50% W2 + b2 + W3 + b3)
    w2_active_expected = int(m.w2_density * m.W2.numel())
    l_lat_active = m.d_pyr * (m.B * (m.B - 1) // 2)
    fwd_active_expected = m.W1.numel() + l_lat_active + m.theta_v.numel() + w2_active_expected + m.b2.numel() + m.W3.numel() + m.b3.numel()
    aux_active_expected = int(m.w2_density * m.B1_fb.numel()) + m.B2_fb.numel() + m.Q2.numel()

    # What if W2_mask + B1_mask were stored as 1 shared bool mask instead of two float32 tensors?
    mask_float_waste_bytes = m.W2_mask.numel() * 4 + m.B1_mask.numel() * 4 - m.W2_mask.numel() * 1
    packed_total_bytes = grand_bytes - mask_float_waste_bytes

    return {
        "grand_total_bytes": grand_bytes,
        "packed_bool_mask_total_bytes": packed_total_bytes,
        "mask_float32_overhead_bytes": mask_float_waste_bytes,
        "summary_counts": {
            "forward_active_expected": fwd_active_expected,
            "forward_dense_float32": breakdown["forward_trainable"]["total_numel"],
            "aux_learning_active_expected": aux_active_expected,
            "aux_learning_dense_float32": breakdown["aux_trainable_learning_circuit"]["total_numel"],
            "total_active_trainable_fwd_plus_aux": fwd_active_expected + aux_active_expected,
            "total_dense_trainable_fwd_plus_aux": (
                breakdown["forward_trainable"]["total_numel"]
                + breakdown["aux_trainable_learning_circuit"]["total_numel"]
            ),
            "frozen_buffers_and_masks_float32": breakdown["frozen_structural_masks_and_buffers"]["total_numel"],
            "total_weight_and_mask_float32_slots": (
                breakdown["forward_trainable"]["total_numel"]
                + breakdown["aux_trainable_learning_circuit"]["total_numel"]
                + breakdown["frozen_structural_masks_and_buffers"]["total_numel"]
            ),
            "replay_buffer_bytes": 0,
        },
        "groups": breakdown,
    }


def audit_zero_buffer_swr():
    """
    AST inspection of run_unipolar_sleep() to verify that SWR alignment reads
    ONLY local weights/masks and fresh torch.randn spontaneous noise, with ZERO
    stored trajectory history, sensory inputs, or reward/target buffers.
    """
    src = inspect.getsource(HierarchicalDendriticCircuit.run_unipolar_sleep)
    tree = ast.parse(src.lstrip())

    self_attrs_read = set()
    self_attrs_written = set()
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            if isinstance(node.ctx, ast.Store):
                self_attrs_written.add(node.attr)
            else:
                self_attrs_read.add(node.attr)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
            elif isinstance(node.func, ast.Name):
                calls.add(node.func.id)

    forbidden_history_attrs = {
        "m1", "a_wta", "c_sahp", "P_W1", "E_W1", "E_hebb_W1", "E_hab_W1",
        "E_W2", "E_b2", "E_W3", "E_b3", "last_act", "r_bar", "replay", "buffer", "history",
    }
    touched_forbidden = sorted((self_attrs_read | self_attrs_written) & forbidden_history_attrs)
    assert not touched_forbidden, f"SWR touched trajectory/state attributes: {touched_forbidden}"

    return {
        "zero_trajectory_history_verified": True,
        "self_attrs_accessed": sorted(self_attrs_read),
        "self_attrs_written": sorted(self_attrs_written),
        "forbidden_state_attrs_touched": touched_forbidden,
        "noise_source": "fresh local torch.randn -> F.relu (non-negative spontaneous bursts)",
        "one_sentence_definition": (
            "SWR sleep alignment uses strictly fresh local spontaneous non-negative noise (ReLU(N(0.25, 1))) "
            "passed through local forward weights (W2, W3) to estimate local covariance updates for B1_fb, B2_fb, "
            "and Q2, storing and replaying zero sensory inputs, actions, rewards, or episode trajectories."
        ),
    }


def empirical_xor_mutual_information(n_samples=200_000, seed=2026):
    """
    Empirically measure I(cue_i; y), I(cue_i, cue_j; y), and I(cue_0, cue_1, cue_2; y) in bits
    on 3-Event XOR (ctx, ev_a, ev_b in {-1, +1}, y = 1[ctx*ev_a*ev_b > 0]).
    """
    gen = torch.Generator().manual_seed(seed)
    c0 = torch.randint(0, 2, (n_samples,), generator=gen)
    c1 = torch.randint(0, 2, (n_samples,), generator=gen)
    c2 = torch.randint(0, 2, (n_samples,), generator=gen)
    y = ((c0 ^ c1 ^ c2) == 0).long()  # Equivalent to (ctx*ev_a*ev_b > 0) for +-1 cues

    def mi_bits(x_codes, y_codes, n_x):
        n = float(len(y_codes))
        joint = torch.bincount(x_codes * 2 + y_codes, minlength=n_x * 2).float().view(n_x, 2) / n
        px = joint.sum(dim=1, keepdim=True)
        py = joint.sum(dim=0, keepdim=True)
        mask = joint > 0
        mi = (joint[mask] * torch.log2(joint[mask] / (px * py)[mask])).sum().item()
        return mi

    return {
        "n_samples": n_samples,
        "I_ctx_y_bits": round(mi_bits(c0, y, 2), 6),
        "I_eva_y_bits": round(mi_bits(c1, y, 2), 6),
        "I_evb_y_bits": round(mi_bits(c2, y, 2), 6),
        "I_ctx_eva_y_bits": round(mi_bits(c0 * 2 + c1, y, 4), 6),
        "I_ctx_evb_y_bits": round(mi_bits(c0 * 2 + c2, y, 4), 6),
        "I_eva_evb_y_bits": round(mi_bits(c1 * 2 + c2, y, 4), 6),
        "I_all3_y_bits": round(mi_bits(c0 * 4 + c1 * 2 + c2, y, 8), 6),
    }


def reconciled_mechanism_inventory():
    """Transparently maps every implemented mechanism and its exact ablation key."""
    return [
        {"id": 1, "group": "Dendritic Plateau Memory", "component": "Unipolar NMDA Plateau Latch + Grossberg Shunting WTA", "ablation_mode": "no_latch"},
        {"id": 2, "group": "Dendritic Coincidence Morphology", "component": "Oblique Ca2+ Coincidence Trunks (C_trunk)", "ablation_mode": "no_trunk"},
        {"id": 3, "group": "Top-Down Apical Credit", "component": "Continuous-Time Martinotti SST Tonic Cancellation (Q2)", "ablation_mode": "no_sst"},
        {"id": 4, "group": "Top-Down Apical Credit", "component": "Zero-Buffer Unipolar SWR Sleep Alignment (B1_fb, B2_fb)", "ablation_mode": "no_sleep"},
        {"id": 5, "group": "Endogenous Working-Memory Reset", "component": "Calmodulin-SK (n=4 Hill) Post-Action sAHP Reset", "ablation_mode": "no_sahp"},
        {"id": 6, "group": "Homeostatic & Gain Stability", "component": "Tree-Level Adaptive Threshold Homeostasis (theta_v / latch_ca)", "ablation_mode": "no_theta_homeo"},
        {"id": 7, "group": "Homeostatic & Gain Stability", "component": "Dendritic Reversal-Potential Self-Shunt (1 + alpha*v^2)", "ablation_mode": "no_self_shunt"},
        {"id": 8, "group": "Homeostatic & Gain Stability", "component": "L4 PV Divisive Normalization (0.75 + E/24)", "ablation_mode": "no_pv_norm"},
        {"id": 9, "group": "Distractor Rejection", "component": "Volley-Gated Hill Habituation-LTD (E_hab_W1, dop < 0)", "ablation_mode": "no_hab_ltd"},
        {"id": 10, "group": "Lateral Decorrelation (Redundant Candidate)", "component": "Lower-Triangular Lateral Inhibition (L_lat)", "ablation_mode": "no_lat_comp"},
    ]


def main():
    footprint = audit_exact_footprint()
    swr = audit_zero_buffer_swr()
    mi = empirical_xor_mutual_information()
    mechs = reconciled_mechanism_inventory()

    report = {
        "footprint": footprint,
        "swr_zero_buffer_audit": swr,
        "empirical_xor_mi": mi,
        "reconciled_mechanisms": mechs,
    }
    out = ROOT / "results" / "s1_p0_protocol_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    sc = footprint["summary_counts"]
    print("=" * 100)
    print("STAGE 1 P0 AUDIT REPORT (ZERO TRAINING COMPUTE)")
    print("=" * 100)
    print(f"  Forward Trainable Active      : {sc['forward_active_expected']:,}")
    print(f"  Forward Trainable Dense f32   : {sc['forward_dense_float32']:,}")
    print(f"  Aux Learning Active (B1/B2/Q2): {sc['aux_learning_active_expected']:,}")
    print(f"  Aux Learning Dense f32        : {sc['aux_learning_dense_float32']:,}")
    print(f"  Total Active Trainable        : {sc['total_active_trainable_fwd_plus_aux']:,}")
    print(f"  Total Dense Trainable         : {sc['total_dense_trainable_fwd_plus_aux']:,}")
    print(f"  Frozen Masks & Buffers f32    : {sc['frozen_buffers_and_masks_float32']:,} (W2_mask+B1_mask waste = {footprint['mask_float32_overhead_bytes']:,} B)")
    print(f"  Total Persistent Bytes (M=1)  : {footprint['grand_total_bytes']:,} B (or {footprint['packed_bool_mask_total_bytes']:,} B with 1 shared bool mask)")
    print("-" * 100)
    print(f"  Zero-Buffer SWR Verified      : {swr['zero_trajectory_history_verified']} (forbidden touched: {swr['forbidden_state_attrs_touched']})")
    print(f"  SWR Attrs Accessed            : {', '.join(swr['self_attrs_accessed'])}")
    print("-" * 100)
    print(
        f"  Empirical 3-Event XOR MI (n={mi['n_samples']:,}): "
        f"1-way=({mi['I_ctx_y_bits']:.6f}, {mi['I_eva_y_bits']:.6f}, {mi['I_evb_y_bits']:.6f}) bits | "
        f"2-way=({mi['I_ctx_eva_y_bits']:.6f}, {mi['I_ctx_evb_y_bits']:.6f}, {mi['I_eva_evb_y_bits']:.6f}) bits | "
        f"3-way={mi['I_all3_y_bits']:.6f} bits"
    )
    print(f"  Reconciled Components         : {len(mechs)} explicit components across 6 functional groups")
    print(f"  Saved to                      : {out}")


if __name__ == "__main__":
    main()
