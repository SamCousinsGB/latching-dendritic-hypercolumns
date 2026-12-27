import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. TUNED BPTT / TBPTT(K) / CONTINUAL-BACKPROP GRU & LSTM BASELINES
# ==============================================================================
class TunedRecurrentBaseline(nn.Module):
    """
    Properly initialized GRU / LSTM baseline (orthogonal W_hh, positive retain-gate bias,
    GELU readout MLP) supporting:
      - Full BPTT (tbptt_k=None)
      - Truncated BPTT (tbptt_k=4 < gap or tbptt_k=20 > gap)
      - Optional Continual Backprop (Dohare et al., 2024) selective unit reinitialization
    """

    def __init__(
        self,
        kind="gru",
        d_in=48,
        d_hid=64,
        d_out=2,
        bias_retain=1.0,
        use_cbp=False,
        cbp_replacement_rate=0.005,
        cbp_maturity=100,
        use_layernorm=False,
    ):
        super().__init__()
        self.kind = kind
        self.d_in = d_in
        self.d_hid = d_hid
        self.d_out = d_out
        self.use_cbp = use_cbp
        self.cbp_replacement_rate = cbp_replacement_rate
        self.cbp_maturity = cbp_maturity
        self.use_layernorm = use_layernorm

        if kind == "gru":
            self.rnn = nn.GRU(d_in, d_hid, num_layers=1, batch_first=False)
        elif kind == "lstm":
            self.rnn = nn.LSTM(d_in, d_hid, num_layers=1, batch_first=False)
        else:
            raise ValueError(kind)

        nn.init.orthogonal_(self.rnn.weight_hh_l0)
        with torch.no_grad():
            # PyTorch GRU (r, z, n) and LSTM (i, f, g, o) both keep memory on slice [d_hid:2*d_hid]
            self.rnn.bias_ih_l0[d_hid : 2 * d_hid].fill_(bias_retain)
            self.rnn.bias_hh_l0[d_hid : 2 * d_hid].fill_(0.0)

        self.fc1 = nn.Linear(d_hid, d_hid)
        self.ln_h = nn.LayerNorm(d_hid) if use_layernorm else nn.Identity()
        self.ln_mlp = nn.LayerNorm(d_hid) if use_layernorm else nn.Identity()
        self.fc2 = nn.Linear(d_hid, d_out)
        self.critic = nn.Linear(d_hid, 1)

        # Snapshot initial parameters for L2 Init (Kumar et al., 2023, arXiv:2308.11958)
        self._init_snapshot = [p.detach().clone() for p in self.parameters()]

        # Continual Backprop (Dohare et al., 2024) utility & age buffers for readout MLP hidden units
        self.register_buffer("cbp_age", torch.zeros(d_hid))
        self.register_buffer("cbp_util", torch.zeros(d_hid))
        self.register_buffer("cbp_mean_act", torch.zeros(d_hid))
        self._cbp_accum = 0.0

    def l2_init_penalty(self, lam=1e-3):
        """Kumar et al. (2023) L2 Init regenerative regularization: 0.5 * lam * ||theta - theta_0||^2."""
        pen = 0.0
        for p, p0 in zip(self.parameters(), self._init_snapshot):
            pen = pen + (p - p0.to(p.device)).pow(2).sum()
        return 0.5 * lam * pen

    def count_params(self, include_critic=False):
        total = sum(p.numel() for p in self.rnn.parameters())
        total += sum(p.numel() for p in self.fc1.parameters())
        total += sum(p.numel() for p in self.fc2.parameters())
        if include_critic:
            total += sum(p.numel() for p in self.critic.parameters())
        return total

    def _detach_h(self, h):
        if h is None:
            return None
        if isinstance(h, tuple):
            return (h[0].detach(), h[1].detach())
        return h.detach()

    def forward_episode(self, seq, t_dec, h_prev=None, tbptt_k=None, reset_episode=True):
        """
        Runs sequence [T, B, d_in]. If tbptt_k is set, detaches hidden state every K steps
        before t_dec so gradients flow at most K steps backward (exact Truncated BPTT).
        """
        h = None if reset_episode else self._detach_h(h_prev)
        x_pre = seq[: t_dec + 1]
        T_pre = x_pre.shape[0]

        if tbptt_k is None or tbptt_k >= T_pre:
            out_pre, h_dec = self.rnn(x_pre, h)
            h_feat = out_pre[t_dec]
        else:
            # Split pre-decision sequence so the final chunk ending at t_dec has length <= tbptt_k
            start = 0
            rem = T_pre % tbptt_k
            first_end = rem if rem > 0 else tbptt_k
            cur = h
            while start < T_pre:
                end = first_end if start == 0 else min(T_pre, start + tbptt_k)
                cur = self._detach_h(cur)
                out_chunk, cur = self.rnn(x_pre[start:end], cur)
                start = end
            h_dec = cur
            h_feat = out_chunk[-1]

        h_feat = self.ln_h(h_feat)
        hid_mlp = F.gelu(self.ln_mlp(self.fc1(h_feat)))
        logits = self.fc2(hid_mlp)
        value = self.critic(hid_mlp).squeeze(-1)

        if self.use_cbp and self.training:
            with torch.no_grad():
                act_abs = hid_mlp.abs().mean(dim=0)
                w_out_norm = self.fc2.weight.abs().sum(dim=0)
                w_in_norm = self.fc1.weight.abs().sum(dim=1) + 1e-6
                inst_util = act_abs * w_out_norm / w_in_norm
                self.cbp_age += 1.0
                self.cbp_util = 0.99 * self.cbp_util + 0.01 * inst_util
                self.cbp_mean_act = 0.99 * self.cbp_mean_act + 0.01 * hid_mlp.mean(dim=0)

        if t_dec + 1 < len(seq) and not reset_episode:
            with torch.no_grad():
                _, h_end = self.rnn(seq[t_dec + 1 :], self._detach_h(h_dec))
        else:
            h_end = self._detach_h(h_dec)

        return logits, value, self._detach_h(h_end)

    @torch.no_grad()
    def apply_cbp_step(self, opt=None):
        """Dohare et al. (2024) selective low-utility unit replacement."""
        if not self.use_cbp:
            return 0
        eligible = (self.cbp_age >= self.cbp_maturity).nonzero(as_tuple=False).squeeze(-1)
        if eligible.numel() == 0:
            return 0
        self._cbp_accum += self.cbp_replacement_rate * eligible.numel()
        n_rep = int(self._cbp_accum)
        if n_rep <= 0:
            return 0
        self._cbp_accum -= n_rep
        n_rep = min(n_rep, eligible.numel())

        # Bias-corrected utility
        bc_util = self.cbp_util[eligible] / (1.0 - (0.99 ** self.cbp_age[eligible])).clamp(min=1e-6)
        worst_idx = eligible[torch.topk(bc_util, k=n_rep, largest=False).indices]

        bound = 1.0 / math.sqrt(self.d_hid)
        for idx in worst_idx.tolist():
            # Transfer bias contribution to preserve output before zeroing outgoing weight
            self.fc2.bias.add_(self.fc2.weight[:, idx] * self.cbp_mean_act[idx])
            self.fc1.weight[idx].uniform_(-bound, bound)
            self.fc1.bias[idx].zero_()
            self.fc2.weight[:, idx].zero_()
            self.cbp_age[idx] = 0.0
            self.cbp_util[idx] = 0.0
            self.cbp_mean_act[idx] = 0.0
            if opt is not None:
                for p, dim0 in [(self.fc1.weight, True), (self.fc1.bias, True), (self.fc2.weight, False)]:
                    st = opt.state.get(p)
                    if st and "exp_avg" in st:
                        if dim0:
                            st["exp_avg"][idx].zero_()
                            st["exp_avg_sq"][idx].zero_()
                        else:
                            st["exp_avg"][:, idx].zero_()
                            st["exp_avg_sq"][:, idx].zero_()
        return n_rep


# ==============================================================================
# 2. NAMED RL BASELINE: PPO-GRU (Schulman et al., 2017)
# ==============================================================================
def train_ppo_recurrent(
    net,
    subspaces,
    episode_fn,
    M=48,
    num_episodes=1500,
    rollout_episodes=4,
    ppo_epochs=4,
    lr=3e-3,
    clip_eps=0.2,
    vf_coef=0.5,
    ent_coef=0.02,
    reset_episode=True,
    log_every=250,
    device="cpu",
):
    """
    Recurrent PPO with separate Actor/Critic heads, standardized advantages,
    clipped surrogate objective, entropy bonus, and explicit rollout buffer.
    Because each episode delivers terminal scalar reward r in {-1, +1} at t_dec,
    episode-level GAE reduces cleanly to R_t - V(h_t) with zero discount loss.
    """
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    curve = []
    acc_hist = []
    h_state = None
    ep = 0

    with torch.enable_grad():
        net.train()
        while ep < num_episodes:
            batch_seqs = []
            batch_tdecs = []
            batch_acts = []
            batch_old_lp = []
            batch_rews = []
            batch_vals = []
            batch_h0 = []

            n_roll = min(rollout_episodes, num_episodes - ep)
            for _ in range(n_roll):
                seq, target, t_dec, _, _, _, _ = episode_fn(M, subspaces)
                with torch.no_grad():
                    h_in = None if (reset_episode or h_state is None) else (
                        (h_state[0].clone(), h_state[1].clone()) if isinstance(h_state, tuple) else h_state.clone()
                    )
                    lg, val, h_state = net.forward_episode(seq, t_dec, h_prev=h_in, reset_episode=reset_episode)
                    dist = torch.distributions.Categorical(logits=lg)
                    act = dist.sample()
                    lp = dist.log_prob(act)
                    corr = (act == target).float()
                    rew = corr * 2.0 - 1.0
                    acc_hist.append(corr.mean().item())

                batch_seqs.append(seq)
                batch_tdecs.append(t_dec)
                batch_acts.append(act)
                batch_old_lp.append(lp)
                batch_rews.append(rew)
                batch_vals.append(val)
                batch_h0.append(h_in)
                ep += 1
                if ep % log_every == 0 or ep == num_episodes:
                    w = min(80, len(acc_hist))
                    curve.append((ep, round(100.0 * sum(acc_hist[-w:]) / w, 2)))

            # Compute normalized advantages across the collected rollout batch
            rews_all = torch.cat(batch_rews, dim=0)
            vals_all = torch.cat(batch_vals, dim=0)
            adv_all = rews_all - vals_all
            adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-6)
            adv_chunks = adv_all.split(M, dim=0)

            for _ in range(ppo_epochs):
                opt.zero_grad(set_to_none=True)
                total_loss = 0.0
                for k in range(n_roll):
                    lg, val, _ = net.forward_episode(
                        batch_seqs[k], batch_tdecs[k], h_prev=batch_h0[k], reset_episode=reset_episode
                    )
                    dist = torch.distributions.Categorical(logits=lg)
                    new_lp = dist.log_prob(batch_acts[k])
                    ratio = torch.exp(new_lp - batch_old_lp[k])
                    adv_k = adv_chunks[k]
                    surr1 = ratio * adv_k
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_k
                    pi_loss = -torch.minimum(surr1, surr2).mean()
                    v_loss = F.mse_loss(val, batch_rews[k])
                    ent_loss = -dist.entropy().mean()
                    total_loss = total_loss + (pi_loss + vf_coef * v_loss + ent_coef * ent_loss) / n_roll
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    return net, curve, acc_hist


# ==============================================================================
# 3. NAMED O(1) BIO-ONLINE BASELINE: e-prop ALIF (Bellec et al., 2020)
# ==============================================================================
class EPropALIFBaseline:
    """
    Canonical Adaptive Leaky Integrate-and-Fire (ALIF) recurrent spiking network
    trained with strictly causal O(1)-in-T eligibility propagation (e-prop; Bellec et al., 2020).
    Supports:
      - feedback_mode='random' (strictly zero weight transport) or 'symmetric' (strongest e-prop upper bound)
      - loss_mode='rl' (fair 1-bit scalar reward) or 'supervised' (exact CE reference)
    Vectorized over M independent environments/animals.
    """

    def __init__(
        self,
        M=16,
        d_in=48,
        d_rec=128,
        d_out=2,
        feedback_mode="symmetric",
        loss_mode="rl",
        lr=3e-3,
        alpha=0.90,
        rho=0.96,
        beta_a=0.18,
        v_th=0.60,
        gamma_pd=0.30,
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_rec = d_rec
        self.d_out = d_out
        self.feedback_mode = feedback_mode
        self.loss_mode = loss_mode
        self.lr = lr
        self.alpha = alpha
        self.rho = rho
        self.beta_a = beta_a
        self.v_th = v_th
        self.gamma_pd = gamma_pd
        self.device = device

        # Weights [M, ...] (each animal in M learns independently for RL, or shares if desired)
        self.W_in = torch.randn(M, d_rec, d_in, device=device) * (0.6 / math.sqrt(d_in))
        self.W_rec = torch.randn(M, d_rec, d_rec, device=device) * (0.35 / math.sqrt(d_rec))
        self.W_rec *= (1.0 - torch.eye(d_rec, device=device)).unsqueeze(0)
        self.W_out = torch.randn(M, d_out, d_rec, device=device) * (0.25 / math.sqrt(d_rec))
        self.b_out = torch.zeros(M, d_out, device=device)
        self.B_fb = torch.randn(M, d_rec, d_out, device=device) * (0.5 / math.sqrt(d_out))

        # Persistent neural & O(1) eligibility states
        self.v = torch.zeros(M, d_rec, device=device)
        self.z = torch.zeros(M, d_rec, device=device)
        self.a = torch.zeros(M, d_rec, device=device)
        self.z_bar = torch.zeros(M, d_rec, device=device)

        self.eps_v_in = torch.zeros(M, 1, d_in, device=device)
        self.eps_v_rec = torch.zeros(M, 1, d_rec, device=device)
        self.eps_a_in = torch.zeros(M, d_rec, d_in, device=device)
        self.eps_a_rec = torch.zeros(M, d_rec, d_rec, device=device)
        self.e_in = torch.zeros(M, d_rec, d_in, device=device)
        self.e_rec = torch.zeros(M, d_rec, d_rec, device=device)

        # Adam-like per-synapse RMS scaling (local diagonal second moment)
        self.v_in_rms = torch.full_like(self.W_in, 1e-4)
        self.v_rec_rms = torch.full_like(self.W_rec, 1e-4)
        self.v_out_rms = torch.full_like(self.W_out, 1e-4)

        self.r_bar = torch.zeros(M, device=device)
        self.dop_scale = torch.ones(M, device=device)
        self.last_act = torch.zeros(M, dtype=torch.long, device=device)
        self.last_probs = torch.full((M, d_out), 0.5, device=device)
        self.ep_count = 0

    def count_params(self):
        return (self.d_rec * self.d_in) + (self.d_rec * self.d_rec) + (self.d_out * self.d_rec) + self.d_out

    def reset_state(self):
        self.v.zero_()
        self.z.zero_()
        self.a.zero_()
        self.z_bar.zero_()
        self.eps_v_in.zero_()
        self.eps_v_rec.zero_()
        self.eps_a_in.zero_()
        self.eps_a_rec.zero_()
        self.e_in.zero_()
        self.e_rec.zero_()

    def step(self, x_t, is_decision=False, train=True):
        # ALIF membrane & adaptive threshold update
        z_prev = self.z
        a_next = self.rho * self.a + z_prev
        A_t = self.v_th + self.beta_a * a_next

        i_in = torch.bmm(self.W_in, x_t.unsqueeze(-1)).squeeze(-1)
        i_rec = torch.bmm(self.W_rec, z_prev.unsqueeze(-1)).squeeze(-1)
        v_next = self.alpha * self.v + i_in + i_rec - z_prev * self.v_th
        z_next = (v_next >= A_t).float()

        # Pseudo-derivative psi_j(t)
        psi = self.gamma_pd * F.relu(1.0 - (v_next - A_t).abs() / self.v_th)

        if train:
            # Exact e-prop eligibility vectors (Bellec et al., 2020, Eq. 13-17)
            self.eps_v_in = self.alpha * self.eps_v_in + x_t.unsqueeze(1)
            self.eps_v_rec = self.alpha * self.eps_v_rec + z_prev.unsqueeze(1)

            psi_u = psi.unsqueeze(-1)
            self.e_in = psi_u * (self.eps_v_in - self.beta_a * self.eps_a_in)
            self.e_rec = psi_u * (self.eps_v_rec - self.beta_a * self.eps_a_rec)

            self.eps_a_in = psi_u * self.eps_v_in + (self.rho - psi_u * self.beta_a) * self.eps_a_in
            self.eps_a_rec = psi_u * self.eps_v_rec + (self.rho - psi_u * self.beta_a) * self.eps_a_rec

        self.v = v_next
        self.z = z_next
        self.a = a_next
        self.z_bar = 0.85 * self.z_bar + 0.15 * z_next

        logits = torch.bmm(self.W_out, self.z_bar.unsqueeze(-1)).squeeze(-1) + self.b_out
        probs = F.softmax(logits, dim=-1)
        if is_decision:
            self.last_probs = probs
            self.last_act = torch.multinomial(probs, 1).squeeze(-1) if (train and self.loss_mode == "rl") else logits.argmax(dim=-1)
        return logits

    def apply_update(self, target):
        corr = (self.last_act == target).float()
        if self.loss_mode == "supervised":
            y_oh = F.one_hot(target, self.d_out).float()
            err_out = y_oh - self.last_probs  # [M, d_out]
            mod = torch.ones(self.M, 1, 1, device=self.device)
        else:
            rew = corr * 2.0 - 1.0
            dop = rew - self.r_bar
            self.r_bar = 0.96 * self.r_bar + 0.04 * rew
            self.dop_scale = 0.95 * self.dop_scale + 0.05 * dop.abs().clamp(min=0.25)
            mod = torch.clamp(dop / self.dop_scale, -1.5, 1.5).view(self.M, 1, 1)
            a_oh = F.one_hot(self.last_act, self.d_out).float()
            err_out = a_oh - self.last_probs

        fb_mat = self.W_out.transpose(-1, -2) if self.feedback_mode == "symmetric" else self.B_fb
        L_j = torch.bmm(fb_mat, err_out.unsqueeze(-1))  # [M, d_rec, 1]

        g_out = mod * torch.bmm(err_out.unsqueeze(-1), self.z_bar.unsqueeze(1))
        g_b = mod.squeeze(-1) * err_out
        g_in = mod * (L_j * self.e_in)
        g_rec = mod * (L_j * self.e_rec)

        # Local diagonal RMSprop stabilization
        self.v_out_rms = 0.99 * self.v_out_rms + 0.01 * g_out.pow(2)
        self.v_in_rms = 0.99 * self.v_in_rms + 0.01 * g_in.pow(2)
        self.v_rec_rms = 0.99 * self.v_rec_rms + 0.01 * g_rec.pow(2)

        self.W_out = torch.clamp(self.W_out + self.lr * g_out / (self.v_out_rms.sqrt() + 1e-4), -4.0, 4.0)
        self.b_out = torch.clamp(self.b_out + self.lr * g_b, -2.0, 2.0)
        self.W_in = torch.clamp(self.W_in + self.lr * g_in / (self.v_in_rms.sqrt() + 1e-4), -3.5, 3.5)
        self.W_rec = torch.clamp(self.W_rec + self.lr * g_rec / (self.v_rec_rms.sqrt() + 1e-4), -2.5, 2.5)
        self.W_rec *= (1.0 - torch.eye(self.d_rec, device=self.device)).unsqueeze(0)
        self.ep_count += 1
        return corr.mean().item()


# ==============================================================================
# 4. NAMED O(1) RTRL APPROXIMATION: SnAp-1 GRU (Menick et al., 2021)
# ==============================================================================
class SnAp1GRUBaseline:
    """
    Sparse n-step Approximation to RTRL (SnAp-1; Menick et al., 2021) applied to a
    gated recurrent cell (GRU with diagonal immediate Jacobian diag(dh_t / dh_{t-1})).
    Maintains strictly causal O(1)-in-T sensitivity traces J_theta for every recurrent
    weight in O(P) memory (zero BPTT unroll, zero history storage).
    """

    def __init__(
        self,
        M=16,
        d_in=48,
        d_hid=64,
        d_out=2,
        loss_mode="rl",
        lr=2.5e-3,
        bias_retain=1.5,
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_hid = d_hid
        self.d_out = d_out
        self.loss_mode = loss_mode
        self.lr = lr
        self.device = device

        # GRU update gate z (1=retain) + candidate n; exact diagonal Jacobian diag(dh_t/dh_{t-1})
        self.W_zx = torch.randn(M, d_hid, d_in, device=device) * (0.5 / math.sqrt(d_in))
        self.W_zh = torch.randn(M, d_hid, d_hid, device=device) * (0.4 / math.sqrt(d_hid))
        self.b_z = torch.full((M, d_hid), bias_retain, device=device)

        self.W_nx = torch.randn(M, d_hid, d_in, device=device) * (0.7 / math.sqrt(d_in))
        self.W_nh = torch.randn(M, d_hid, d_hid, device=device) * (0.4 / math.sqrt(d_hid))
        self.b_n = torch.zeros(M, d_hid, device=device)

        # Readout MLP with quadratic interaction features [h, h*roll(h)] so parity is linearly separable
        self.shifts = [1, 2, 4]
        self.d_feat = d_hid * (1 + len(self.shifts))
        self.W_ro1 = torch.randn(M, d_hid, self.d_feat, device=device) * (1.2 / math.sqrt(self.d_feat))
        self.b_ro1 = torch.zeros(M, d_hid, device=device)
        self.W_out = torch.randn(M, d_out, d_hid, device=device) * (0.3 / math.sqrt(d_hid))
        self.b_out = torch.zeros(M, d_out, device=device)

        self.h = torch.zeros(M, d_hid, device=device)
        # SnAp-1 diagonal influence traces dh_i / dW_{i,j} (strictly O(P) memory, O(1) in T)
        self.J_zx = torch.zeros_like(self.W_zx)
        self.J_zh = torch.zeros_like(self.W_zh)
        self.J_nx = torch.zeros_like(self.W_nx)
        self.J_nh = torch.zeros_like(self.W_nh)

        # Diagonal RMSprop accumulators
        self.rms = {k: torch.full_like(getattr(self, k), 1e-4) for k in
                    ["W_zx", "W_zh", "W_nx", "W_nh", "W_ro1", "W_out"]}

        self.r_bar = torch.zeros(M, device=device)
        self.dop_scale = torch.ones(M, device=device)
        self.last_act = torch.zeros(M, dtype=torch.long, device=device)
        self.last_probs = torch.full((M, d_out), 0.5, device=device)
        self._dec_cache = None

    def count_params(self):
        return (
            2 * (self.d_hid * self.d_in + self.d_hid * self.d_hid + self.d_hid)
            + self.d_hid * self.d_feat + self.d_hid
            + self.d_out * self.d_hid + self.d_out
        )

    def reset_state(self):
        self.h.zero_()
        self.J_zx.zero_()
        self.J_zh.zero_()
        self.J_nx.zero_()
        self.J_nh.zero_()

    def step(self, x_t, is_decision=False, train=True):
        h_prev = self.h
        z_pre = (
            torch.bmm(self.W_zx, x_t.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(self.W_zh, h_prev.unsqueeze(-1)).squeeze(-1)
            + self.b_z
        )
        z = torch.sigmoid(z_pre)
        dz = z * (1.0 - z)

        n_pre = (
            torch.bmm(self.W_nx, x_t.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(self.W_nh, h_prev.unsqueeze(-1)).squeeze(-1)
            + self.b_n
        )
        n = torch.tanh(n_pre)
        dn = 1.0 - n * n

        # h_t = z * h_{t-1} + (1 - z) * n
        self.h = z * h_prev + (1.0 - z) * n

        if train:
            # Exact diagonal immediate Jacobian diag(dh_t / dh_{t-1}) for SnAp-1:
            # dh_i/dh_i = z_i + (h_{t-1,i} - n_i) * dz_i * W_zh[i,i] + (1 - z_i) * dn_i * W_nh[i,i]
            w_zh_diag = torch.diagonal(self.W_zh, dim1=-2, dim2=-1)
            w_nh_diag = torch.diagonal(self.W_nh, dim1=-2, dim2=-1)
            diag_jac = (
                z
                + (h_prev - n) * dz * w_zh_diag
                + (1.0 - z) * dn * w_nh_diag
            ).clamp(-1.0, 1.0).unsqueeze(-1)

            imm_z = ((h_prev - n) * dz).unsqueeze(-1)
            imm_n = ((1.0 - z) * dn).unsqueeze(-1)

            self.J_zx = diag_jac * self.J_zx + imm_z * x_t.unsqueeze(1)
            self.J_zh = diag_jac * self.J_zh + imm_z * h_prev.unsqueeze(1)
            self.J_nx = diag_jac * self.J_nx + imm_n * x_t.unsqueeze(1)
            self.J_nh = diag_jac * self.J_nh + imm_n * h_prev.unsqueeze(1)

        rolled = [torch.roll(self.h, shifts=s, dims=-1) for s in self.shifts]
        feats = torch.cat([self.h] + [self.h * r for r in rolled], dim=-1)
        ro_pre = torch.bmm(self.W_ro1, feats.unsqueeze(-1)).squeeze(-1) + self.b_ro1
        ro_act = torch.tanh(ro_pre)
        ro_slope = 1.0 - ro_act * ro_act
        logits = torch.bmm(self.W_out, ro_act.unsqueeze(-1)).squeeze(-1) + self.b_out
        probs = F.softmax(logits, dim=-1)

        if is_decision:
            self.last_probs = probs
            self.last_act = torch.multinomial(probs, 1).squeeze(-1) if (train and self.loss_mode == "rl") else logits.argmax(dim=-1)
            if train:
                self._dec_cache = (feats, rolled, ro_act, ro_slope)
        return logits

    def apply_update(self, target):
        corr = (self.last_act == target).float()
        if self.loss_mode == "supervised":
            err_out = F.one_hot(target, self.d_out).float() - self.last_probs
            mod = torch.ones(self.M, 1, 1, device=self.device)
        else:
            rew = corr * 2.0 - 1.0
            dop = rew - self.r_bar
            self.r_bar = 0.96 * self.r_bar + 0.04 * rew
            self.dop_scale = 0.95 * self.dop_scale + 0.05 * dop.abs().clamp(min=0.25)
            mod = torch.clamp(dop / self.dop_scale, -1.5, 1.5).view(self.M, 1, 1)
            err_out = F.one_hot(self.last_act, self.d_out).float() - self.last_probs

        feats, rolled, ro_act, ro_slope = self._dec_cache
        d_ro = torch.bmm(self.W_out.transpose(-1, -2), err_out.unsqueeze(-1)).squeeze(-1) * ro_slope
        d_feat = torch.bmm(self.W_ro1.transpose(-1, -2), d_ro.unsqueeze(-1)).squeeze(-1)

        dh = d_feat[:, : self.d_hid].clone()
        for idx_s, s in enumerate(self.shifts):
            df_q = d_feat[:, (idx_s + 1) * self.d_hid : (idx_s + 2) * self.d_hid]
            dh = dh + df_q * rolled[idx_s] + torch.roll(df_q * self.h, shifts=-s, dims=-1)
        dh_u = dh.unsqueeze(-1)

        grads = {
            "W_out": mod * torch.bmm(err_out.unsqueeze(-1), ro_act.unsqueeze(1)),
            "W_ro1": mod * torch.bmm(d_ro.unsqueeze(-1), feats.unsqueeze(1)),
            "W_zx": mod * (dh_u * self.J_zx),
            "W_zh": mod * (dh_u * self.J_zh),
            "W_nx": mod * (dh_u * self.J_nx),
            "W_nh": mod * (dh_u * self.J_nh),
        }
        for k, g in grads.items():
            g_c = torch.clamp(g, -1.5, 1.5)
            self.rms[k] = 0.99 * self.rms[k] + 0.01 * g_c.pow(2)
            w = getattr(self, k)
            setattr(self, k, torch.clamp(w + self.lr * g_c / (self.rms[k].sqrt() + 1e-4), -4.0, 4.0))

        self.b_out = torch.clamp(self.b_out + self.lr * (mod.squeeze(-1) * err_out), -2.0, 2.0)
        self.b_ro1 = torch.clamp(self.b_ro1 + self.lr * (mod.squeeze(-1) * d_ro), -2.5, 2.5)
        return corr.mean().item()
