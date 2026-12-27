"""Unit test confirming v3.3 == v3.2 minus Martinotti SST cancellation (nothing else changed)."""
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.models.fast_v3_cpp import run_episode_v3_cpp
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode


def test_v33_is_exact_v32_minus_sst():
    # 1. Exact init bit-identity on H=1 (all forward/feedback weights bit-identical between v3.2 and v3.3; only Q2 differs)
    torch.manual_seed(12345)
    m_v32_1 = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=True)
    torch.manual_seed(12345)
    m_v33_1 = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=1, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    for attr in ["W1", "W2", "b2", "W3", "b3", "B1_fb", "B2_fb", "R_sub", "theta_v"]:
        diff = float((getattr(m_v32_1, attr) - getattr(m_v33_1, attr)).abs().max().item())
        assert diff == 0.0, f"H=1 init mismatch on {attr}: {diff}"
    assert float(m_v33_1.Q2.abs().max().item()) == 0.0, "v3.3 Q2 must stay zero after init sleep!"
    assert float(m_v32_1.Q2.abs().max().item()) > 0.0, "v3.2 Q2 must be non-zero after init sleep!"

    # 2. Multi-column H=4: copy identical initial weights into v3.2(ablation_flags=16) and v3.3(use_sst=False),
    #    run 45 training episodes (covering 2 SWR sleep triggers) in C++ and verify bit-identical trajectories (0.0 diff)!
    torch.manual_seed(12345)
    m_v33 = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=4, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    torch.manual_seed(12345)
    m_v32_nosst = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=4, use_1step_wta=True, graded_readout_gain=0.80, use_sst=True)
    m_v32_nosst.ablation_flags = 16
    for attr in ["W1", "W2", "W2_mask", "b2", "b2_init", "e2_ema", "W3", "b3", "B1_fb", "B1_mask", "B2_fb", "R_sub", "theta_v"]:
        getattr(m_v32_nosst, attr).copy_(getattr(m_v33, attr))
    m_v32_nosst.Q2.zero_()
    torch.manual_seed(12345)
    m_v33_py = CorticalHypercolumnNetworkV3(M=2, d_in=48, n_hyper=4, use_1step_wta=True, graded_readout_gain=0.80, use_sst=False)
    subs = make_random_subspaces(48, seed=12345)
    for ep in range(45):
        torch.manual_seed(50000 + ep)
        seq, tgt, td, *_ = generate_streaming_episode(2, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        torch.manual_seed(70000 + ep)
        a_abl, _ = run_episode_v3_cpp(m_v32_nosst, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        torch.manual_seed(70000 + ep)
        a_v33, _ = run_episode_v3_cpp(m_v33, seq, tgt, td, train=True, sleep_interval=20, n_threads=1)
        assert a_abl == a_v33, f"Episode {ep} acc mismatch: {a_abl} vs {a_v33}"

    for attr in ["W1", "W2", "b2", "W3", "b3", "B1_fb", "B2_fb", "R_sub", "theta_v", "m1", "Q2"]:
        diff = float((getattr(m_v32_nosst, attr) - getattr(m_v33, attr)).abs().max().item())
        assert diff == 0.0, f"Post-train mismatch on {attr}: {diff}"
    assert float(m_v33.Q2.abs().max().item()) == 0.0, "v3.3 Q2 must remain strictly zero after training & sleep!"

    # 3. Verify PyTorch vs C++ parity for v3.3 (eval mode)
    seq, tgt, td, *_ = generate_streaming_episode(2, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
    m_v33_py.W1.copy_(m_v33.W1); m_v33_py.W2.copy_(m_v33.W2); m_v33_py.b2.copy_(m_v33.b2)
    m_v33_py.W3.copy_(m_v33.W3); m_v33_py.b3.copy_(m_v33.b3); m_v33_py.R_sub.copy_(m_v33.R_sub)
    m_v33_py.theta_v.copy_(m_v33.theta_v); m_v33_py.m1.copy_(m_v33.m1); m_v33_py.a_wta.copy_(m_v33.a_wta)
    m_v33_py.c_sahp.copy_(m_v33.c_sahp); m_v33_py.ema_bg_energy.copy_(m_v33.ema_bg_energy)
    m_v33_py.ema_log_event.copy_(m_v33.ema_log_event); m_v33_py.e2_ema.copy_(m_v33.e2_ema)
    c_py, _ = m_v33_py.run_episode(seq, tgt, td, train=False)
    c_cp, _ = run_episode_v3_cpp(m_v33, seq, tgt, td, train=False, n_threads=1)
    assert c_py == c_cp, f"v3.3 PyTorch vs C++ eval diff: {c_py} vs {c_cp}"
    dm1 = float((m_v33_py.m1 - m_v33.m1).abs().max().item())
    assert dm1 < 1e-5, f"v3.3 PyTorch vs C++ m1 diff: {dm1}"
    print(f"PASS: v3.3 == v3.2 minus SST verified (init_diff=0.0, post_train_diff=0.0, Q2_max=0.0, py_vs_cpp_m1={dm1:.2e})")


if __name__ == "__main__":
    test_v33_is_exact_v32_minus_sst()
