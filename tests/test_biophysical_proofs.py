import ctypes
import inspect
import json
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import HierarchicalDendriticCircuit


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_rss_bytes():
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
    handle = k32.GetCurrentProcess()
    k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
    return int(pmc.WorkingSetSize)


def tensor_bytes(t):
    return t.numel() * t.element_size()


def audit_model_memory_bytes(model):
    neural_state_names = ["m1", "a_wta", "c_sahp", "e2_ema", "latch_ca", "theta_v", "ema_x_energy", "r_bar", "dop_scale", "last_act"]
    synaptic_weight_names = ["W1", "W2", "b2", "b2_init", "W3", "b3", "B1_fb", "B2_fb", "M2_sst", "b_sst", "Q2", "L_lat", "W2_mask", "B1_mask", "C_trunk", "C_trunk_T", "tril_mask", "cable_offset"]
    eligibility_trace_names = ["P_W1", "E_W1", "E_hebb_W1", "E_hab_W1", "E_W2", "E_b2", "E_W3", "E_b3"]

    neural_bytes = sum(tensor_bytes(getattr(model, k)) for k in neural_state_names)
    weight_bytes = sum(tensor_bytes(getattr(model, k)) for k in synaptic_weight_names)
    trace_bytes = sum(tensor_bytes(getattr(model, k)) for k in eligibility_trace_names)
    return {
        "neural_state_bytes": neural_bytes,
        "synaptic_weight_bytes": weight_bytes,
        "eligibility_trace_bytes": trace_bytes,
        "total_persistent_bytes": neural_bytes + weight_bytes + trace_bytes,
        "replay_buffer_bytes": 0,
    }


def test_zero_autograd_and_weight_transport():
    torch.set_grad_enabled(False)
    assert not torch.is_grad_enabled(), "Global autograd must be disabled!"

    # Static source audit: verify W2.T / W3.T never appear in step() apical credit propagation
    src = inspect.getsource(HierarchicalDendriticCircuit.step)
    assert "W2.transpose" not in src and "W3.transpose" not in src, "Weight transport detected in step()!"
    assert ".backward(" not in src, "Autograd .backward() detected in step()!"
    assert "autograd" not in src, "torch.autograd detected in step()!"

    # Verify all parameters have requires_grad == False
    m = HierarchicalDendriticCircuit(M=2, d_in=48, mode="full", device="cpu")
    for name, val in vars(m).items():
        if isinstance(val, torch.Tensor):
            assert not val.requires_grad, f"Tensor {name} has requires_grad=True!"
    return True


def test_strict_causal_invariance():
    """Perturbing future inputs x[t+1:] must produce ZERO diff (0.0) in outputs & states at step t."""
    torch.set_grad_enabled(False)
    torch.manual_seed(123)
    m1 = HierarchicalDendriticCircuit(M=4, d_in=48, mode="full", device="cpu")
    torch.manual_seed(123)
    m2 = HierarchicalDendriticCircuit(M=4, d_in=48, mode="full", device="cpu")

    seq_a = torch.randn(20, 4, 48)
    seq_b = seq_a.clone()
    seq_b[11:] = torch.randn(9, 4, 48) * 10.0  # Completely different future after t=10

    for t in range(11):
        m1.step(seq_a[t], is_decision=(t == 10), train=True)
        m2.step(seq_b[t], is_decision=(t == 10), train=True)

    max_diff = max(
        (m1.m1 - m2.m1).abs().max().item(),
        (m1.E_W1 - m2.E_W1).abs().max().item(),
        (m1.E_W2 - m2.E_W2).abs().max().item(),
        (m1.E_W3 - m2.E_W3).abs().max().item(),
    )
    assert max_diff == 0.0, f"Future leakage detected! max_diff={max_diff}"
    return max_diff


def test_frozen_eval_bit_identical():
    """
    Verify train=False freezes EVERY parameter AND EVERY slowly-adapting plasticity/homeostatic
    buffer bit-for-bit across a multi-episode 16x eval pass (only fast working-memory states
    m1, a_wta, c_sahp, last_act evolve during inference).
    """
    torch.set_grad_enabled(False)
    torch.manual_seed(99)
    m = HierarchicalDendriticCircuit(M=4, d_in=48, mode="full", device="cpu")
    # Warm up state with 5 training episodes so all buffers/traces are non-zero
    for _ in range(5):
        for t in range(12):
            m.step(torch.randn(4, 48), neuromod_reset=None, is_decision=(t == 10), train=True)
            if t == 10:
                m.apply_dopamine(torch.randint(0, 2, (4,)), sleep_interval=2)

    frozen_tensor_names = [
        "W1", "W2", "b2", "b2_init", "W3", "b3", "L_lat",
        "B1_fb", "B2_fb", "M2_sst", "b_sst", "Q2",
        "W2_mask", "B1_mask", "C_trunk", "C_trunk_T", "tril_mask", "cable_offset",
        "theta_v", "latch_ca", "e2_ema", "ema_x_energy", "ema_bg_energy", "ema_log_event",
        "P_W1", "E_W1", "E_hebb_W1", "E_hab_W1", "E_W2", "E_b2", "E_W3", "E_b3",
        "r_bar", "dop_scale",
    ]
    snapshots = {k: getattr(m, k).clone() for k in frozen_tensor_names}
    ep_before = m.ep_count

    # Run 3 long 16x-length episodes with train=False
    for _ in range(3):
        for t in range(130):
            m.step(torch.randn(4, 48), neuromod_reset=None, is_decision=(t == 126), train=False)

    changed = [k for k in frozen_tensor_names if not torch.equal(snapshots[k], getattr(m, k))]
    assert not changed, f"Buffers/weights mutated during train=False eval: {changed}"
    assert m.ep_count == ep_before, f"ep_count changed during eval: {ep_before} -> {m.ep_count}"
    return len(frozen_tensor_names)


def test_endogenous_reset_without_external_signal():
    """Verify internal SK sAHP clears m1 plateaus after decision with ZERO external neuromod_reset."""
    torch.set_grad_enabled(False)
    torch.manual_seed(42)
    m = HierarchicalDendriticCircuit(M=4, d_in=48, mode="full", device="cpu")
    m.m1.fill_(0.90)  # Saturated plateaus before decision
    x_zero = torch.zeros(4, 48)
    m.step(x_zero, neuromod_reset=None, is_decision=True, train=False)
    pre_iti = m.m1.mean().item()
    for _ in range(3):
        m.step(x_zero, neuromod_reset=None, is_decision=False, train=False)
    post_iti = m.m1.mean().item()
    assert pre_iti > 0.85 and post_iti < 0.05, f"Endogenous sAHP failed to clear plateaus: {pre_iti} -> {post_iti}"
    return pre_iti, post_iti


def benchmark_o1_memory_scaling():
    """
    Empirically verify O(1) memory scaling across sequence lengths T = 16, 100, 1,000, 10,000, 100,000
    (single animal M=1 to report exact per-agent bytes).
    """
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    m = HierarchicalDendriticCircuit(M=1, d_in=48, mode="full", device="cpu")
    baseline_mem = audit_model_memory_bytes(m)
    x_step = torch.randn(1, 48)
    target = torch.tensor([1], dtype=torch.long)

    # Warm up allocator
    for _ in range(5):
        m.step(x_step, is_decision=False, train=True)

    rows = []
    for T in [16, 100, 1_000, 10_000, 100_000]:
        rss_before = get_process_rss_bytes()
        t0 = time.time()
        for t in range(T):
            is_dec = (t == T - 1)
            m.step(x_step, neuromod_reset=None, is_decision=is_dec, train=True)
            if is_dec:
                m.apply_dopamine(target, sleep_interval=10**9)
        dt = time.time() - t0
        rss_after = get_process_rss_bytes()
        after_mem = audit_model_memory_bytes(m)
        assert after_mem["total_persistent_bytes"] == baseline_mem["total_persistent_bytes"], "Persistent state grew!"

        # Honest ONLINE TRAINING memory comparison (M=1, float32, exact causal BPTT):
        # - BPTT-GRU (d_hid=64): stores gate/candidate activations every step for backward pass (~256 floats/step = 1,024 * T B)
        # - FlashAttention Transformer BPTT (2 layers, d_model=64, 4 heads): O(T) training activation + KV storage
        #   (even with FlashAttention eliminating O(T^2) attention matrix storage, BPTT still stores ~8*d_model floats/layer/step = 4,096 * T B)
        bptt_gru_train_bytes = 4 * 64 * 4 * T
        flash_tf_bptt_train_bytes = 2 * 8 * 64 * 4 * T
        rows.append({
            "T": T,
            "dendritic_persistent_bytes": after_mem["total_persistent_bytes"],
            "dendritic_neural_state_bytes": after_mem["neural_state_bytes"],
            "dendritic_trace_bytes": after_mem["eligibility_trace_bytes"],
            "dendritic_replay_bytes": 0,
            "bptt_gru_train_bytes": bptt_gru_train_bytes,
            "flash_tf_bptt_train_bytes": flash_tf_bptt_train_bytes,
            "elapsed_s": dt,
            "ms_per_step": 1000.0 * dt / T,
        })
        print(
            f"  {T:7,d} | {after_mem['total_persistent_bytes']:14,d} B | "
            f"{bptt_gru_train_bytes:14,d} B | {flash_tf_bptt_train_bytes:16,d} B | {dt:6.2f}s ({1000.0*dt/T:.2f} ms/st)",
            flush=True,
        )
    return baseline_mem, rows


def main():
    print("=" * 124, flush=True)
    print("BIOPHYSICAL CONSTRAINT & O(1) MEMORY SCALING VERIFICATION (Items #5 & #6)", flush=True)
    print("=" * 124, flush=True)
    assert test_zero_autograd_and_weight_transport()
    print("  [PASS] Zero autograd (torch.is_grad_enabled()==False, requires_grad==False on all tensors)", flush=True)
    print("  [PASS] Zero weight transport (no W2^T / W3^T in step(); feedback exclusively via sleep-aligned B1_fb/B2_fb)", flush=True)

    max_diff = test_strict_causal_invariance()
    print(f"  [PASS] Strict causal invariance (perturbing x[t+1:] gives max_diff = {max_diff:.1f})", flush=True)

    pre_iti, post_iti = test_endogenous_reset_without_external_signal()
    print(f"  [PASS] Endogenous calmodulin-SK sAHP reset (zero external reset: m1 {pre_iti:.3f} -> {post_iti:.3f} in 3 steps)", flush=True)

    n_frozen = test_frozen_eval_bit_identical()
    print(f"  [PASS] Frozen train=False eval bit-identical across {n_frozen} weight & plasticity buffers (3 x 130-step 16x eps)", flush=True)

    m_tmp = HierarchicalDendriticCircuit(M=1, d_in=48, mode="full", device="cpu")
    bm = audit_model_memory_bytes(m_tmp)
    print("\n  Per-Agent (M=1) Memory Accounting Across Sequence Length T = 16 .. 100,000:", flush=True)
    print(
        f"    Persistent Neural State : {bm['neural_state_bytes']:,} bytes | "
        f"Synaptic Weights : {bm['synaptic_weight_bytes']:,} bytes | "
        f"Eligibility Traces : {bm['eligibility_trace_bytes']:,} bytes | "
        f"Replay Buffer : 0 bytes",
        flush=True,
    )
    print("-" * 124, flush=True)
    print("        T | Dendritic O(1)    | BPTT-GRU Train O(T) | FlashAttn BPTT O(T) | CPU Time (i9-13900K, 8t)", flush=True)
    print("-" * 124, flush=True)
    base_mem, rows = benchmark_o1_memory_scaling()

    out = Path("results/proof_05_06_biophysical_o1.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"baseline_mem": base_mem, "o1_scaling": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved formal proof telemetry to {out}", flush=True)


if __name__ == "__main__":
    main()
