import json
import math
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import (
    HierarchicalDendriticCircuit,
    make_random_subspaces,
    generate_streaming_episode,
)
from dendritic_learning.models.fast_cpp_backend import run_episode_cpp

torch.set_num_threads(8)


def t_crit_95(n):
    return {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 10: 2.262, 20: 2.093}.get(n, 1.96)


def summarize(vals):
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / max(1, n)
    var = sum((x - mean) ** 2 for x in s) / max(1, n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    se = sd / math.sqrt(max(1, n))
    tc = t_crit_95(n)
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {
        "n": n, "mean": round(mean, 2), "std": round(sd, 2),
        "t_ci95": [round(mean - tc * se, 2), round(mean + tc * se, 2)],
        "median": round(med, 2), "per_seed": [round(x, 2) for x in vals],
    }


@torch.no_grad()
def quantize_tensor_inplace(t, bits, max_abs=None, noise_rel=0.0):
    """Symmetric uniform fake-quantization to `bits` signed integer levels + optional multiplicative/additive analog noise."""
    if bits is not None:
        qmax = float((1 << (bits - 1)) - 1)
        scale = (max_abs if max_abs is not None else t.abs().max().clamp(min=1e-6).item()) / qmax
        if scale > 0.0:
            t.copy_(torch.clamp(torch.round(t / scale), -qmax, qmax) * scale)
    if noise_rel > 0.0:
        rms = t.pow(2).mean().sqrt().clamp(min=1e-6).item()
        t.add_(torch.randn_like(t) * (noise_rel * rms))


@torch.no_grad()
def quantize_model_weights(m, bits, noise_rel=0.0):
    quantize_tensor_inplace(m.W1, bits, max_abs=3.5, noise_rel=noise_rel)
    quantize_tensor_inplace(m.W2, bits, max_abs=4.5, noise_rel=noise_rel)
    m.W2.mul_(m.W2_mask)
    quantize_tensor_inplace(m.b2, bits, max_abs=2.8, noise_rel=noise_rel)
    quantize_tensor_inplace(m.W3, bits, max_abs=5.0, noise_rel=noise_rel)
    quantize_tensor_inplace(m.b3, bits, max_abs=2.0, noise_rel=noise_rel)
    quantize_tensor_inplace(m.B1_fb, bits, max_abs=3.0, noise_rel=noise_rel)
    m.B1_fb.mul_(m.B1_mask)
    quantize_tensor_inplace(m.B2_fb, bits, max_abs=3.0, noise_rel=noise_rel)
    quantize_tensor_inplace(m.Q2, bits, max_abs=6.0, noise_rel=noise_rel)


@torch.no_grad()
def quantize_model_traces(m, bits, noise_rel=0.0):
    for attr in ("P_W1", "E_W1", "E_hebb_W1", "E_hab_W1", "E_W2", "E_W3"):
        quantize_tensor_inplace(getattr(m, attr), bits, max_abs=None, noise_rel=noise_rel)


def eval_v21(m, subs, M=16, n_eval=40):
    e1 = [
        run_episode_cpp(m, *generate_streaming_episode(M, subs, min_gap=3, max_gap=6, distractor_amp=2.65)[:3], train=False, n_threads=8)
        for _ in range(n_eval)
    ]
    e16 = [
        run_episode_cpp(m, *generate_streaming_episode(M, subs, min_gap=48, max_gap=96, distractor_amp=2.65)[:3], train=False, n_threads=8)
        for _ in range(n_eval)
    ]
    return 100.0 * sum(e1) / len(e1), 100.0 * sum(e16) / len(e16)


def main():
    proto = json.loads((ROOT / "configs" / "protocol_v21.json").read_text(encoding="utf-8"))
    n_graded = int(proto.get("locked_v21_n_graded", 2))
    seeds10 = proto["seed_partition"]["final_blind_eval_seeds"][:10]  # 4001..4010
    out_path = ROOT / "results" / "s1_quantization_robustness_blind4001.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 116, flush=True)
    print("STAGE 1 HARDWARE REALISM: QUANTIZATION & ANALOG-NOISE ROBUSTNESS (FROZEN v2.1 6+2, 10 BLIND SEEDS 4001..4010)", flush=True)
    print("=" * 116, flush=True)

    results = {"blind_seeds": seeds10, "n_graded": n_graded, "post_training_quant": {}, "online_quant_training": {}}

    # 1. Post-training quantization + analog device mismatch on trained fp32 v2.1 models
    ptq_configs = [
        ("fp32_clean", None, 0.0),
        ("int8_clean", 8, 0.0),
        ("int6_clean", 6, 0.0),
        ("int4_clean", 4, 0.0),
        ("int8_noise2pct", 8, 0.02),
        ("int6_noise2pct", 6, 0.02),
        ("int6_noise5pct", 6, 0.05),
    ]
    ptq_acc = {k: ([], []) for k, _, _ in ptq_configs}

    t0 = time.time()
    for s in seeds10:
        torch.manual_seed(s)
        subs = make_random_subspaces(48, seed=s)
        base = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=n_graded, active_event_hab=True, mode="full")
        for _ in range(1500):
            seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, distractor_amp=2.65)
            run_episode_cpp(base, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)

        saved = {
            k: getattr(base, k).clone()
            for k in ("W1", "W2", "b2", "W3", "b3", "B1_fb", "B2_fb", "Q2", "m1", "a_wta", "c_sahp")
        }
        for name, bits, nrel in ptq_configs:
            for k, v in saved.items():
                getattr(base, k).copy_(v)
            if bits is not None or nrel > 0.0:
                quantize_model_weights(base, bits, noise_rel=nrel)
            a1, a16 = eval_v21(base, subs, M=16, n_eval=40)
            ptq_acc[name][0].append(a1)
            ptq_acc[name][1].append(a16)

    print(f"\n--- POST-TRAINING QUANTIZATION & ANALOG MISMATCH ({time.time()-t0:.0f}s) ---", flush=True)
    for name, _, _ in ptq_configs:
        results["post_training_quant"][name] = {
            "1x": summarize(ptq_acc[name][0]),
            "16x": summarize(ptq_acc[name][1]),
        }
        r1 = results["post_training_quant"][name]["1x"]
        r16 = results["post_training_quant"][name]["16x"]
        print(f"  [PTQ] {name:18s} | 1x: {r1['mean']:5.1f}% +/- {r1['std']:4.1f}% (med {r1['median']:5.1f}%) | 16x: {r16['mean']:5.1f}% +/- {r16['std']:4.1f}%", flush=True)

    # 2. Online quantized training (quantizing both weights AND eligibility traces every episode + analog noise!)
    qtrain_configs = [
        ("qtrain_int8_w_and_traces", 8, 0.0),
        ("qtrain_int6_w_and_traces", 6, 0.0),
        ("qtrain_int8_noise2pct", 8, 0.02),
        ("qtrain_int6_noise2pct", 6, 0.02),
    ]
    print("\n--- ONLINE QUANTIZED LEARNING (WEIGHTS + ELIGIBILITY TRACES QUANTIZED EVERY EPISODE) ---", flush=True)
    for name, bits, nrel in qtrain_configs:
        t1 = time.time()
        a1s, a16s = [], []
        for s in seeds10:
            torch.manual_seed(s)
            subs = make_random_subspaces(48, seed=s)
            m = HierarchicalDendriticCircuit(M=16, d_in=48, n_graded=n_graded, active_event_hab=True, mode="full")
            quantize_model_weights(m, bits, noise_rel=0.0)
            for _ in range(1500):
                seq, target, t_dec, _, _, _, _ = generate_streaming_episode(16, subs, distractor_amp=2.65)
                run_episode_cpp(m, seq, target, t_dec, train=True, sleep_interval=20, n_threads=8)
                quantize_model_weights(m, bits, noise_rel=nrel)
                quantize_model_traces(m, bits, noise_rel=0.0)
            a1, a16 = eval_v21(m, subs, M=16, n_eval=40)
            a1s.append(a1); a16s.append(a16)
        results["online_quant_training"][name] = {"1x": summarize(a1s), "16x": summarize(a16s)}
        r1 = results["online_quant_training"][name]["1x"]
        r16 = results["online_quant_training"][name]["16x"]
        print(f"  [QTrain] {name:26s} | 1x: {r1['mean']:5.1f}% +/- {r1['std']:4.1f}% (med {r1['median']:5.1f}%) | 16x: {r16['mean']:5.1f}% +/- {r16['std']:4.1f}% ({time.time()-t1:.0f}s)", flush=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved quantization robustness results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
