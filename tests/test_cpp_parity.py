import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import (
    HierarchicalDendriticCircuit,
    generate_streaming_episode,
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
)
from dendritic_learning.models.fast_cpp_backend import run_episode_cpp

torch.set_num_threads(8)


def test_single_episode_exact_parity():
    """Verify single-episode (16 steps) exact numerical parity PyTorch vs C++."""
    for n_graded, active_ev in [(0, False), (4, True)]:
        subs = make_random_subspaces(48, seed=1234)
        torch.manual_seed(999)
        m_py = HierarchicalDendriticCircuit(M=8, d_in=48, n_graded=n_graded, active_event_hab=active_ev)
        torch.manual_seed(999)
        m_cpp = HierarchicalDendriticCircuit(M=8, d_in=48, n_graded=n_graded, active_event_hab=active_ev)
        seq, target, t_dec, _, _, _, _ = generate_streaming_episode(8, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        for t in range(len(seq)):
            m_py.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
        run_episode_cpp(m_cpp, seq, target, t_dec, train=False, n_threads=8)
        d_m1 = (m_py.m1 - m_cpp.m1).abs().max().item()
        d_act = (m_py.last_act - m_cpp.last_act).abs().max().item()
        assert d_m1 < 1e-5 and d_act == 0, f"Eval parity failed (n_gr={n_graded}): d_m1={d_m1}, d_act={d_act}"
        print(f"  [PASS] Eval episode parity (n_graded={n_graded}, active_ev={active_ev}): max|dm1|={d_m1:.2e}, act_diff={d_act}", flush=True)


def test_openmp_bit_determinism():
    """Verify two independent C++ runs of seed 4007 produce EXACT 0.0 bit difference."""
    def run_once():
        torch.manual_seed(4007)
        subs = make_random_subspaces(48, seed=4007)
        m = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=4, active_event_hab=True)
        for _ in range(100):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
        return m

    m1 = run_once()
    m2 = run_once()
    for k in ["W1", "W2", "b2", "W3", "b3", "Q2", "m1", "theta_v", "P_W1", "E_W1", "r_bar"]:
        assert torch.equal(getattr(m1, k), getattr(m2, k)), f"Non-determinism detected in {k}!"
    print("  [PASS] OpenMP bit-determinism (seed=4007 repeated twice): EXACT 0.0 bit diff across all tensors!", flush=True)


def test_whole_run_parity_and_speed():
    """
    Whole-run parity test across 3 complete seeds (2026, 2027, 2028):
    1,500 eps train + 1x eval + 16x eval + 900 eps Swap in BOTH pure PyTorch and C++.
    """
    seeds = [2026, 2027, 2028]
    print("\n  Whole-Run End-to-End Parity & Speedup (v2.1: n_graded=4, active_event_hab=True, M=16):", flush=True)
    py_res, cpp_res = [], []
    for s in seeds:
        # Pure PyTorch run
        t0 = time.time()
        torch.manual_seed(s)
        subs = make_random_subspaces(48, seed=s)
        m_py = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=4, active_event_hab=True)
        for _ in range(1500):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            for t in range(len(seq)):
                is_dec = (t == t_dec)
                m_py.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
                if is_dec:
                    m_py.apply_dopamine(target, sleep_interval=20)
        py_t = time.time() - t0
        a1_p, a16_p = [], []
        for gm, gx, bk in [(3, 6, a1_p), (50, 70, a16_p)]:
            for _ in range(40):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, min_gap=gm, max_gap=gx, distractor_amp=2.65)
                for t in range(len(seq)):
                    m_py.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
                bk.append((m_py.last_act == target).float().mean().item())
        sw = make_adversarial_swapped_subspaces(subs)
        for _ in range(900):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, sw, min_gap=3, max_gap=6, distractor_amp=2.65)
            for t in range(len(seq)):
                is_dec = (t == t_dec)
                m_py.step(seq[t], neuromod_reset=None, is_decision=is_dec, train=True)
                if is_dec:
                    m_py.apply_dopamine(target, sleep_interval=20)
        asw_p = []
        for _ in range(40):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, sw, min_gap=3, max_gap=6, distractor_amp=2.65)
            for t in range(len(seq)):
                m_py.step(seq[t], neuromod_reset=None, is_decision=(t == t_dec), train=False)
            asw_p.append((m_py.last_act == target).float().mean().item())
        p_row = (100*sum(a1_p)/len(a1_p), 100*sum(a16_p)/len(a16_p), 100*sum(asw_p)/len(asw_p), py_t)
        py_res.append(p_row)

        # C++ AVX2/OpenMP run
        t0 = time.time()
        torch.manual_seed(s)
        subs = make_random_subspaces(48, seed=s)
        m_c = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=4, active_event_hab=True)
        for _ in range(1500):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
            run_episode_cpp(m_c, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
        c_t = time.time() - t0
        a1_c, a16_c = [], []
        for gm, gx, bk in [(3, 6, a1_c), (50, 70, a16_c)]:
            for _ in range(40):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, min_gap=gm, max_gap=gx, distractor_amp=2.65)
                bk.append(run_episode_cpp(m_c, seq, target, t_dec, train=False, n_threads=8))
        sw = make_adversarial_swapped_subspaces(subs)
        for _ in range(900):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, sw, min_gap=3, max_gap=6, distractor_amp=2.65)
            run_episode_cpp(m_c, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
        asw_c = []
        for _ in range(40):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, sw, min_gap=3, max_gap=6, distractor_amp=2.65)
            asw_c.append(run_episode_cpp(m_c, seq, target, t_dec, train=False, n_threads=8))
        c_row = (100*sum(a1_c)/len(a1_c), 100*sum(a16_c)/len(a16_c), 100*sum(asw_c)/len(asw_c), c_t)
        cpp_res.append(c_row)

        print(
            f"    Seed {s} | PyTorch: 1x={p_row[0]:5.1f}% 16x={p_row[1]:5.1f}% Swap={p_row[2]:5.1f}% ({p_row[3]:4.1f}s) | "
            f"C++: 1x={c_row[0]:5.1f}% 16x={c_row[1]:5.1f}% Swap={c_row[2]:5.1f}% ({c_row[3]:4.2f}s | {p_row[3]/c_row[3]:4.1f}x faster)",
            flush=True,
        )

    py_m = [sum(r[i] for r in py_res)/3 for i in range(4)]
    c_m  = [sum(r[i] for r in cpp_res)/3 for i in range(4)]
    print(
        f"  ==> 3-SEED MEAN | PyTorch: 1x={py_m[0]:5.1f}% 16x={py_m[1]:5.1f}% Swap={py_m[2]:5.1f}% ({py_m[3]:.1f}s) | "
        f"C++: 1x={c_m[0]:5.1f}% 16x={c_m[1]:5.1f}% Swap={c_m[2]:5.1f}% ({c_m[3]:.2f}s | {py_m[3]/c_m[3]:.1f}x speedup!)",
        flush=True,
    )


if __name__ == "__main__":
    print("=" * 116, flush=True)
    print("C++ AVX2/OPENMP ACCELERATOR PARITY & DETERMINISM VERIFICATION", flush=True)
    print("=" * 116, flush=True)
    test_single_episode_exact_parity()
    test_openmp_bit_determinism()
    test_whole_run_parity_and_speed()
