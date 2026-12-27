import ctypes
import sys
from pathlib import Path
import torch

_CSRC_DIR = Path(__file__).resolve().parents[3] / "csrc"
_LIB = None


def _resolve_lib_path(stem="dendritic_v21_kernel"):
    exts = (".dll", ".so", ".dylib") if sys.platform == "win32" else (".so", ".dylib", ".dll")
    for ext in exts:
        p = _CSRC_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Compiled C++ kernel '{stem}' not found in {_CSRC_DIR} (checked {exts}). See README.md for build commands."
    )


class HyperParamsC(ctypes.Structure):
    _fields_ = [
        ("gate_bias", ctypes.c_float),
        ("gate_volt_gain", ctypes.c_float),
        ("gate_occ_pen", ctypes.c_float),
        ("wta_self_gain", ctypes.c_float),
        ("wta_inh_gain", ctypes.c_float),
        ("plateau_leak", ctypes.c_float),
        ("trunk_theta", ctypes.c_float),
        ("trunk_beta", ctypes.c_float),
        ("theta_step_lr", ctypes.c_float),
        ("lat_lr", ctypes.c_float),
        ("apical_gain", ctypes.c_float),
        ("e_decay", ctypes.c_float),
        ("apical_lr", ctypes.c_float),
        ("hebb_lr", ctypes.c_float),
        ("hab_ltd_lr", ctypes.c_float),
        ("hab_volley_thresh", ctypes.c_float),
        ("hab_volley_k", ctypes.c_float),
        ("hab_event_thresh", ctypes.c_float),
        ("hab_event_k", ctypes.c_float),
        ("grade_gain", ctypes.c_float),
        ("grade_thresh", ctypes.c_float),
        ("grade_scale", ctypes.c_float),
        ("self_shunt_alpha", ctypes.c_float),
        ("dop_ltd_thresh", ctypes.c_float),
        ("sahp_decay", ctypes.c_float),
        ("sahp_k", ctypes.c_float),
        ("w1_target_norm", ctypes.c_float),
        ("sst_lr", ctypes.c_float),
        ("sst_decay", ctypes.c_float),
        ("ca_decay", ctypes.c_float),
        ("target_latch_ca", ctypes.c_float),
    ]


def _load_lib():
    global _LIB
    if _LIB is None:
        lib_path = _resolve_lib_path("dendritic_v21_kernel")
        lib = ctypes.CDLL(str(lib_path), winmode=0) if sys.platform == "win32" else ctypes.CDLL(str(lib_path))
        fn = lib.dendritic_run_episode
        fn.restype = None
        fn.argtypes = (
            [ctypes.c_int] * 10
            + [ctypes.c_uint32]
            + [ctypes.c_int] * 4
            + [ctypes.POINTER(HyperParamsC)]
            + [ctypes.c_void_p] * 40
        )
        _LIB = lib
    return _LIB


def _mode_flags(model):
    m = model.mode
    f = 0
    if m in ("no_latch", "bare"):
        f |= 1 << 0
    if m == "leaky_control":
        f |= 1 << 1
    if m == "no_traces":
        f |= 1 << 2
    if m in ("no_sahp", "bare"):
        f |= 1 << 3
    if m in ("no_hab_ltd", "bare", "leaky_control"):
        f |= 1 << 4
    if m in ("no_theta_homeo", "bare", "leaky_control"):
        f |= 1 << 5
    if m in ("no_sst", "bare"):
        f |= 1 << 6
    if m in ("no_self_shunt", "no_shunt_no_pv", "bare", "leaky_control"):
        f |= 1 << 7
    if m in ("no_pv_norm", "no_shunt_no_pv", "bare", "leaky_control"):
        f |= 1 << 8
    if m in ("no_trunk", "bare", "leaky_control"):
        f |= 1 << 9
    if m in ("no_lat_comp", "bare", "leaky_control"):
        f |= 1 << 10
    if m == "erased_hab":
        f |= 1 << 11
    if getattr(model, "active_event_hab", False):
        f |= 1 << 12
    return f


def _ensure_contiguous(model):
    if getattr(model, "_cpp_ready", False):
        return
    for name in [
        "W1", "L_lat", "W2_mask", "W2", "b2", "b2_init", "e2_ema",
        "W3", "b3", "B1_fb", "B2_fb", "M2_sst", "b_sst", "Q2",
        "theta_v", "latch_ca", "ema_x_energy", "ema_bg_energy", "ema_log_event",
        "m1", "a_wta", "c_sahp", "P_W1", "E_W1", "E_hebb_W1", "E_hab_W1",
        "E_W2", "E_b2", "E_W3", "E_b3", "r_bar", "dop_scale", "last_act",
        "cable_offset", "C_trunk", "tril_mask",
    ]:
        t = getattr(model, name)
        if not t.is_contiguous():
            setattr(model, name, t.contiguous())
    model._cpp_out_corr = torch.empty(model.M, dtype=torch.float32)
    model._cpp_ready = True


def run_episode_cpp(model, seq, target, t_dec, train=True, sleep_interval=20, u_rand=None, n_threads=8):
    """
    Runs a full T-step episode through the deterministic AVX2/OpenMP C++ kernel.
    Operates directly in-place on model's contiguous PyTorch tensors (0 copies).
    """
    lib = _load_lib()
    _ensure_contiguous(model)

    seq_c = seq.contiguous()
    targ_c = target.contiguous()
    if u_rand is None:
        u_rand = torch.rand(model.M, dtype=torch.float32)
    else:
        u_rand = u_rand.contiguous()

    hp = model.hp
    hp_c = HyperParamsC(
        gate_bias=hp["gate_bias"],
        gate_volt_gain=hp["gate_volt_gain"],
        gate_occ_pen=hp["gate_occ_pen"],
        wta_self_gain=hp["wta_self_gain"],
        wta_inh_gain=hp["wta_inh_gain"],
        plateau_leak=hp["plateau_leak"],
        trunk_theta=hp["trunk_theta"],
        trunk_beta=hp["trunk_beta"],
        theta_step_lr=hp["theta_step_lr"],
        lat_lr=hp["lat_lr"],
        apical_gain=hp["apical_gain"],
        e_decay=hp["e_decay"],
        apical_lr=hp["apical_lr"],
        hebb_lr=hp["hebb_lr"],
        hab_ltd_lr=hp["hab_ltd_lr"],
        hab_volley_thresh=hp["hab_volley_thresh"],
        hab_volley_k=hp["hab_volley_k"],
        hab_event_thresh=hp["hab_event_thresh"],
        hab_event_k=hp["hab_event_k"],
        grade_gain=hp["grade_gain"],
        grade_thresh=hp["grade_thresh"],
        grade_scale=hp["grade_scale"],
        self_shunt_alpha=hp["self_shunt_alpha"],
        dop_ltd_thresh=hp["dop_ltd_thresh"],
        sahp_decay=hp["sahp_decay"],
        sahp_k=hp["sahp_k"],
        w1_target_norm=hp["w1_target_norm"],
        sst_lr=hp["sst_lr"],
        sst_decay=hp["sst_decay"],
        ca_decay=model.ca_decay,
        target_latch_ca=model.target_latch_ca,
    )

    flags = _mode_flags(model)
    lib.dendritic_run_episode(
        model.M, len(seq_c), int(t_dec), model.d_in, model.d_pyr, model.B, model.K,
        model.units_per_col, model.d_sst, model.n_graded, flags,
        1 if train else 0, 1 if train else 0, model.ep_count, int(n_threads),
        ctypes.byref(hp_c),
        seq_c.data_ptr(), targ_c.data_ptr(), u_rand.data_ptr(),
        model.cable_offset.data_ptr(), model.C_trunk.data_ptr(), model.tril_mask.data_ptr(),
        model.W1.data_ptr(), model.L_lat.data_ptr(),
        model.W2_mask.data_ptr(), model.W2.data_ptr(),
        model.b2.data_ptr(), model.b2_init.data_ptr(), model.e2_ema.data_ptr(),
        model.W3.data_ptr(), model.b3.data_ptr(),
        model.B1_fb.data_ptr(), model.B2_fb.data_ptr(),
        model.M2_sst.data_ptr(), model.b_sst.data_ptr(), model.Q2.data_ptr(),
        model.theta_v.data_ptr(), model.latch_ca.data_ptr(),
        model.ema_x_energy.data_ptr(), model.ema_bg_energy.data_ptr(), model.ema_log_event.data_ptr(),
        model.m1.data_ptr(), model.a_wta.data_ptr(), model.c_sahp.data_ptr(),
        model.P_W1.data_ptr(), model.E_W1.data_ptr(), model.E_hebb_W1.data_ptr(), model.E_hab_W1.data_ptr(),
        model.E_W2.data_ptr(), model.E_b2.data_ptr(), model.E_W3.data_ptr(), model.E_b3.data_ptr(),
        model.r_bar.data_ptr(), model.dop_scale.data_ptr(), model.last_act.data_ptr(),
        model._cpp_out_corr.data_ptr(),
    )

    if train:
        model.ep_count += 1
        if model.mode not in ("no_sleep", "bare") and (model.ep_count % sleep_interval == 0):
            model.run_unipolar_sleep(n_ripples=4, burst_len=256)
            if not model.B1_fb.is_contiguous():
                model.B1_fb = model.B1_fb.contiguous()
            if not model.B2_fb.is_contiguous():
                model.B2_fb = model.B2_fb.contiguous()
            if not model.Q2.is_contiguous():
                model.Q2 = model.Q2.contiguous()

    return model._cpp_out_corr.mean().item()
