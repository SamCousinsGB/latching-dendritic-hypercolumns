import ctypes
import sys
from pathlib import Path
import torch

_CSRC_DIR = Path(__file__).resolve().parents[3] / "csrc"
_LIB = None


def _resolve_lib_path(stem="dendritic_v3_kernel"):
    exts = (".dll", ".so", ".dylib") if sys.platform == "win32" else (".so", ".dylib", ".dll")
    for ext in exts:
        p = _CSRC_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Compiled C++ kernel '{stem}' not found in {_CSRC_DIR} (checked {exts}). See README.md for build commands."
    )


def _get_lib():
    global _LIB
    if _LIB is None:
        lib_path = _resolve_lib_path("dendritic_v3_kernel")
        _LIB = ctypes.CDLL(str(lib_path), winmode=0) if sys.platform == "win32" else ctypes.CDLL(str(lib_path))
        fn = _LIB.dendritic_v3_run_episode
        fn.restype = None
        fn.argtypes = (
            [ctypes.c_int] * 19
            + [ctypes.c_float] * 5
            + [ctypes.c_void_p] * 44
        )
    return _LIB


def run_episode_v3_cpp(model, seq, target, t_dec, train=True, sleep_interval=20, return_dw_stats=False, n_threads=8):
    """Drop-in C++ AVX2/OpenMP accelerator for CorticalHypercolumnNetworkV3 (v3.1/v3.2, d3 <= 32)."""
    assert 1 <= model.d3 <= 32, "C++ kernel supports 1 <= d3 <= 32."
    lib = _get_lib()
    T = int(seq.shape[0])
    seq_c = seq.contiguous()
    tgt_c = target.to(torch.int64).contiguous()
    u_rand = torch.rand(model.M, dtype=torch.float32)
    out_corr = torch.zeros(model.M, dtype=torch.float32)
    learn_out = torch.zeros(model.M, dtype=torch.int64)

    for attr in [
        "cable_offset", "C_trunk", "W1", "W2_mask", "W2", "b2", "b2_init", "e2_ema",
        "W3", "b3", "B1_fb", "B2_fb", "M2_sst", "b_sst", "Q2", "R_sub", "b_route",
        "h_usage", "h_ep_count", "r_filled", "unrouted_episodes", "theta_v", "latch_ca",
        "r_bar", "dop_scale", "ema_bg_energy", "ema_log_event", "bg_seeded", "event_n",
        "m1", "a_wta", "c_sahp", "P_W1", "E_hebb_W1", "E_hab_W1", "last_act", "active_h",
    ]:
        t = getattr(model, attr)
        if not t.is_contiguous():
            setattr(model, attr, t.contiguous())

    dw1_buf = None
    dw2_buf = None
    dw1_ptr = 0
    dw2_ptr = 0
    if return_dw_stats and train:
        dw1_buf = torch.zeros(model.d_pyr, model.B, model.d_in, dtype=torch.float32)
        dw2_buf = torch.zeros(model.d_pyr, model.units_per_col, model.col_feat_dim, dtype=torch.float32)
        dw1_ptr = dw1_buf.data_ptr()
        dw2_ptr = dw2_buf.data_ptr()

    lib.dendritic_v3_run_episode(
        int(model.M), int(model.H), int(T), int(t_dec),
        int(model.d_in), int(model.d_pyr), int(model.B), int(model.K),
        int(model.units_per_col), int(model.d_sst), int(model.n_graded), int(model.r_rank), int(model.d3),
        1 if model.use_1step_wta else 0,
        1 if train else 0,
        1 if model.feedback_signal == "local_vector_err" else 0,
        1 if getattr(model, "event_timed_homeo", False) else 0,
        int(getattr(model, "ablation_flags", 0)) | (0 if getattr(model, "use_sst", True) else 16),
        int(n_threads),
        float(model.w3_lr), float(model.sahp_decay), float(model.sahp_k), float(model.sst_decay),
        float(getattr(model, "graded_readout_gain", 2.5)),
        seq_c.data_ptr(), tgt_c.data_ptr(), u_rand.data_ptr(),
        model.cable_offset.data_ptr(), model.C_trunk.data_ptr(),
        model.W1.data_ptr(), model.W2_mask.data_ptr(), model.W2.data_ptr(),
        model.b2.data_ptr(), model.b2_init.data_ptr(), model.e2_ema.data_ptr(),
        model.W3.data_ptr(), model.b3.data_ptr(),
        model.B1_fb.data_ptr(), model.B2_fb.data_ptr(),
        model.M2_sst.data_ptr(), model.b_sst.data_ptr(), model.Q2.data_ptr(),
        model.R_sub.data_ptr(), model.b_route.data_ptr(), model.h_usage.data_ptr(),
        model.h_ep_count.data_ptr(), model.r_filled.data_ptr(), model.unrouted_episodes.data_ptr(),
        model.theta_v.data_ptr(), model.latch_ca.data_ptr(),
        model.r_bar.data_ptr(), model.dop_scale.data_ptr(),
        model.ema_bg_energy.data_ptr(), model.ema_log_event.data_ptr(),
        model.bg_seeded.data_ptr(), model.event_n.data_ptr(),
        model.m1.data_ptr(), model.a_wta.data_ptr(), model.c_sahp.data_ptr(),
        model.P_W1.data_ptr(), model.E_hebb_W1.data_ptr(), model.E_hab_W1.data_ptr(),
        model.last_act.data_ptr(), model.active_h.data_ptr(), learn_out.data_ptr(), out_corr.data_ptr(),
        dw1_ptr, dw2_ptr,
    )

    if train:
        learn_mask = learn_out > 0
        model.total_hyper_updates += learn_mask.float().mean().item()
        model.total_hyper_slots += model.H
        model.ep_count += 1
        m_idx = torch.arange(model.M)
        ep_h = model.h_ep_count[m_idx, model.active_h]
        due = learn_mask & (ep_h > 0) & ((ep_h % sleep_interval) == 0)
        if due.any():
            model.run_unipolar_sleep_selected(
                model.active_h, n_ripples=4, burst_len=128, m_idx=due.nonzero(as_tuple=False).squeeze(-1)
            )

    dw_stats = (dw1_buf, dw2_buf) if (return_dw_stats and train) else None
    return out_corr.mean().item(), dw_stats
