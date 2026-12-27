import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning import (
    ContinuousGatedRFLOBaseline,
    generate_streaming_episode,
    make_random_subspaces,
    run_rflo_stream,
)
from dendritic_learning.models.surrogate_dendritic import SurrogateDendriticNet
from dendritic_learning.models.online_baselines import (
    EPropALIFBaseline,
    SnAp1GRUBaseline,
    TunedRecurrentBaseline,
    train_ppo_recurrent,
)

torch.set_num_threads(8)


def ep_fn_1x(M, subs):
    return generate_streaming_episode(M, subs, d_in=48, min_gap=3, max_gap=6, distractor_amp=2.65)


def ep_fn_16x(M, subs):
    return generate_streaming_episode(M, subs, d_in=48, min_gap=50, max_gap=70, distractor_amp=2.65)


@torch.no_grad()
def eval_torch_model(net, subs, ep_fn, is_dendritic=False, reset_ep=True, n_eval=40):
    net.eval()
    st = None
    accs = []
    for _ in range(n_eval):
        seq, target, t_dec, _, _, _, _ = ep_fn(48, subs)
        if is_dendritic:
            lg, _, st = net.forward_episode(seq, t_dec, state=st, reset_episode=reset_ep)
        else:
            lg, _, st = net.forward_episode(seq, t_dec, h_prev=st, reset_episode=reset_ep)
        accs.append((lg.argmax(-1) == target).float().mean().item())
    return 100.0 * sum(accs) / len(accs)


def run_surrogate_dend(seed, loss_mode="supervised", lr=3e-3, neps=1500):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    net = SurrogateDendriticNet(d_in=48)
    t0 = time.time()
    if loss_mode == "supervised":
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        st = None
        with torch.enable_grad():
            net.train()
            for ep in range(neps):
                seq, target, t_dec, _, _, _, _ = ep_fn_1x(48, subs)
                opt.zero_grad(set_to_none=True)
                lg, _, st = net.forward_episode(seq, t_dec, state=st, reset_episode=False)
                loss = F.cross_entropy(lg, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
    else:
        # PPO over SurrogateDendriticNet (1-bit scalar reward)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        st = None
        ep = 0
        with torch.enable_grad():
            net.train()
            while ep < neps:
                b_seqs, b_tdecs, b_acts, b_lps, b_rews, b_vals, b_st = [], [], [], [], [], [], []
                n_roll = min(4, neps - ep)
                for _ in range(n_roll):
                    seq, target, t_dec, _, _, _, _ = ep_fn_1x(48, subs)
                    with torch.no_grad():
                        st_in = None if st is None else tuple(s.clone() for s in st)
                        lg, val, st = net.forward_episode(seq, t_dec, state=st_in, reset_episode=False)
                        dist = torch.distributions.Categorical(logits=lg)
                        act = dist.sample()
                        lp = dist.log_prob(act)
                        rew = (act == target).float() * 2.0 - 1.0
                    b_seqs.append(seq); b_tdecs.append(t_dec); b_acts.append(act)
                    b_lps.append(lp); b_rews.append(rew); b_vals.append(val); b_st.append(st_in)
                    ep += 1
                adv_all = torch.cat(b_rews) - torch.cat(b_vals)
                adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-6)
                adv_chunks = adv_all.split(48)
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    tot = 0.0
                    for k in range(n_roll):
                        lg, val, _ = net.forward_episode(b_seqs[k], b_tdecs[k], state=b_st[k], reset_episode=False)
                        dist = torch.distributions.Categorical(logits=lg)
                        ratio = torch.exp(dist.log_prob(b_acts[k]) - b_lps[k])
                        s1 = ratio * adv_chunks[k]
                        s2 = torch.clamp(ratio, 0.8, 1.2) * adv_chunks[k]
                        tot = tot + (-torch.minimum(s1, s2).mean() + 0.5 * F.mse_loss(val, b_rews[k]) - 0.02 * dist.entropy().mean()) / n_roll
                    tot.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()

    a1 = eval_torch_model(net, subs, ep_fn_1x, is_dendritic=True, reset_ep=False)
    a16 = eval_torch_model(net, subs, ep_fn_16x, is_dendritic=True, reset_ep=False)
    return a1, a16, time.time() - t0, net.count_active_forward_params()


def run_online_model(cls_name, seed, loss_mode="rl", lr=3e-3, d_hid=128, neps=1500, reset_ep=True, feedback_mode="symmetric"):
    torch.manual_seed(seed)
    subs = make_random_subspaces(48, seed=seed)
    M = 16
    if cls_name == "eprop":
        m = EPropALIFBaseline(M=M, d_in=48, d_rec=d_hid, feedback_mode=feedback_mode, loss_mode=loss_mode, lr=lr)
    else:
        m = SnAp1GRUBaseline(M=M, d_in=48, d_hid=d_hid, loss_mode=loss_mode, lr=lr)

    t0 = time.time()
    for _ in range(neps):
        if reset_ep:
            m.reset_state()
        seq, target, t_dec, _, _, _, _ = ep_fn_1x(M, subs)
        for t in range(len(seq)):
            is_dec = (t == t_dec)
            m.step(seq[t], is_decision=is_dec, train=True)
            if is_dec:
                m.apply_update(target)

    # Eval 1x & 16x
    ev1, ev16 = [], []
    for _ in range(60):
        if reset_ep:
            m.reset_state()
        seq, target, t_dec, _, _, _, _ = ep_fn_1x(M, subs)
        for t in range(len(seq)):
            m.step(seq[t], is_decision=(t == t_dec), train=False)
        ev1.append((m.last_act == target).float().mean().item())
    for _ in range(60):
        if reset_ep:
            m.reset_state()
        seq, target, t_dec, _, _, _, _ = ep_fn_16x(M, subs)
        for t in range(len(seq)):
            m.step(seq[t], is_decision=(t == t_dec), train=False)
        ev16.append((m.last_act == target).float().mean().item())
    return 100.0 * sum(ev1) / len(ev1), 100.0 * sum(ev16) / len(ev16), time.time() - t0, m.count_params()


def main():
    dev_seeds = [2026, 2027]
    print("=" * 112, flush=True)
    print("STAGE 1 P1 DEV TUNING (STRICTLY ON TUNING SEEDS 2026..2027)", flush=True)
    print("=" * 112, flush=True)

    # 1. Surrogate Dendritic + BPTT (CE & PPO)
    for lm, lr in [("supervised", 5e-3), ("ppo", 5e-3)]:
        res = [run_surrogate_dend(s, loss_mode=lm, lr=lr, neps=1500) for s in dev_seeds]
        a1 = sum(r[0] for r in res) / len(res)
        a16 = sum(r[1] for r in res) / len(res)
        print(f"  SurrogateDend ({lm:10s}, lr={lr:<5g}, P={res[0][3]:,d}) -> 1x: {a1:5.1f}% | 16x: {a16:5.1f}% ({res[0][2]:.1f}s/sd)", flush=True)

    # 2. Tuned GRU/LSTM: Full BPTT, TBPTT(K=4), TBPTT(K=20), PPO
    for name, kind, d_hid, b_ret, lr, k_tb in [
        ("GRU-26K Full-BPTT CE", "gru", 64, 1.0, 1e-2, None),
        ("GRU-26K TBPTT(K=4) CE", "gru", 64, 1.0, 1e-2, 4),
        ("GRU-26K TBPTT(K=20) CE", "gru", 64, 1.0, 1e-2, 20),
        ("LSTM-108K Full-BPTT CE", "lstm", 128, 2.0, 3e-3, None),
    ]:
        r1, r16 = [], []
        t0 = time.time()
        for s in dev_seeds:
            torch.manual_seed(s)
            subs = make_random_subspaces(48, seed=s)
            net = TunedRecurrentBaseline(kind=kind, d_in=48, d_hid=d_hid, bias_retain=b_ret)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            with torch.enable_grad():
                for _ in range(1500):
                    seq, target, t_dec, _, _, _, _ = ep_fn_1x(48, subs)
                    opt.zero_grad(set_to_none=True)
                    lg, _, _ = net.forward_episode(seq, t_dec, tbptt_k=k_tb, reset_episode=True)
                    loss = F.cross_entropy(lg, target)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
            r1.append(eval_torch_model(net, subs, ep_fn_1x, reset_ep=True))
            r16.append(eval_torch_model(net, subs, ep_fn_16x, reset_ep=True))
        print(f"  {name:26s} (P={net.count_params():6,d}) -> 1x: {sum(r1)/2:5.1f}% | 16x: {sum(r16)/2:5.1f}% ({(time.time()-t0)/2:.1f}s/sd)", flush=True)

    # 3. PPO-GRU & PPO-LSTM (1-bit scalar reward)
    for name, kind, d_hid, b_ret, lr in [
        ("PPO-GRU-26K (lr=3e-3)", "gru", 64, 1.0, 3e-3),
        ("PPO-GRU-26K (lr=1e-2)", "gru", 64, 1.0, 1e-2),
        ("PPO-LSTM-108K (lr=3e-3)", "lstm", 128, 2.0, 3e-3),
    ]:
        r1, r16 = [], []
        t0 = time.time()
        for s in dev_seeds:
            torch.manual_seed(s)
            subs = make_random_subspaces(48, seed=s)
            net = TunedRecurrentBaseline(kind=kind, d_in=48, d_hid=d_hid, bias_retain=b_ret)
            train_ppo_recurrent(net, subs, ep_fn_1x, M=48, num_episodes=1500, lr=lr, reset_episode=True)
            r1.append(eval_torch_model(net, subs, ep_fn_1x, reset_ep=True))
            r16.append(eval_torch_model(net, subs, ep_fn_16x, reset_ep=True))
        print(f"  {name:26s} (P={net.count_params(True):6,d}) -> 1x: {sum(r1)/2:5.1f}% | 16x: {sum(r16)/2:5.1f}% ({(time.time()-t0)/2:.1f}s/sd)", flush=True)

    # 4. e-prop ALIF (Sym/Rand, RL & Sup) & SnAp-1 GRU (RL & Sup)
    for cls_n, lm, lr, dh, fb in [
        ("eprop", "rl", 3e-3, 160, "symmetric"),
        ("eprop", "rl", 1e-2, 160, "symmetric"),
        ("eprop", "supervised", 3e-3, 160, "symmetric"),
        ("eprop", "rl", 3e-3, 160, "random"),
        ("snap1", "rl", 3e-3, 64, "na"),
        ("snap1", "rl", 1e-2, 64, "na"),
        ("snap1", "supervised", 3e-3, 64, "na"),
        ("snap1", "supervised", 1e-2, 64, "na"),
    ]:
        res = [run_online_model(cls_n, s, loss_mode=lm, lr=lr, d_hid=dh, neps=1500, feedback_mode=fb) for s in dev_seeds]
        a1 = sum(r[0] for r in res) / 2
        a16 = sum(r[1] for r in res) / 2
        print(f"  {cls_n:5s}-{fb[:3]} ({lm:10s}, lr={lr:<5g}, P={res[0][3]:6,d}) -> 1x: {a1:5.1f}% | 16x: {a16:5.1f}% ({res[0][2]:.1f}s/sd)", flush=True)

    # 5. Generic RNN + Same 3-Factor Rule (ContinuousGatedRFLOBaseline + Hab-LTD)
    r1, r16 = [], []
    t0 = time.time()
    for s in dev_seeds:
        torch.manual_seed(s)
        subs = make_random_subspaces(48, seed=s)
        m, _ , _ = run_rflo_stream(subs, M=16, num_episodes=1500, use_hab_ltd=True, train=True)
        _, a1, _ = run_rflo_stream(subs, model=m, num_episodes=60, min_gap=3, max_gap=6, train=False)
        _, a16, _ = run_rflo_stream(subs, model=m, num_episodes=60, min_gap=50, max_gap=70, train=False)
        r1.append(100.0 * a1); r16.append(100.0 * a16)
    print(f"  RNN+3Factor (RFLO+Hab, P=44,930)     -> 1x: {sum(r1)/2:5.1f}% | 16x: {sum(r16)/2:5.1f}% ({(time.time()-t0)/2:.1f}s/sd)", flush=True)


if __name__ == "__main__":
    main()
