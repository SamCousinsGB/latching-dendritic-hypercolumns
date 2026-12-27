import math
import torch
import torch.nn.functional as F


class ContinuousGatedRFLOBaseline:
    def __init__(
        self,
        M=48,
        d_in=48,
        use_hab_ltd=False,
        one_step_tbptt=False,
        device="cpu",
    ):
        self.M = M
        self.d_in = d_in
        self.d_hid = 48
        self.d_mlp = 128
        self.d_out = 2
        self.d_sst = 16
        self.shifts = [1, 2, 4, 8]
        self.d_feat = self.d_hid * (1 + len(self.shifts))
        self.use_hab_ltd = use_hab_ltd
        self.one_step_tbptt = one_step_tbptt
        self.device = device
        self.w_in_target_norm = 2.00

        W_in = torch.randn(M, self.d_hid, d_in, device=device)
        self.W_in = self.w_in_target_norm * W_in / (W_in.norm(dim=-1, keepdim=True) + 1e-6)
        self.W_rec = torch.randn(M, self.d_hid, self.d_hid, device=device) * (
            0.75 / math.sqrt(self.d_hid)
        )
        self.b_hid = (
            torch.linspace(-0.8, 0.8, self.d_hid, device=device)
            .unsqueeze(0)
            .expand(M, -1)
            .clone()
        )

        self.W_z_in = torch.randn(M, self.d_hid, d_in, device=device) / math.sqrt(d_in)
        self.W_z_rec = torch.randn(M, self.d_hid, self.d_hid, device=device) * (
            0.5 / math.sqrt(self.d_hid)
        )
        self.b_z = torch.full((M, self.d_hid), -2.2, device=device)

        self.W_ro1 = torch.randn(M, self.d_mlp, self.d_feat, device=device) * (
            2.20 / math.sqrt(self.d_feat)
        )
        self.b_ro1 = (
            torch.linspace(-1.40, -0.30, self.d_mlp, device=device)
            .unsqueeze(0)
            .expand(M, -1)
            .clone()
        )
        self.b_ro1_init = self.b_ro1.clone()
        self.e_ro1_ema = torch.sigmoid(2.2 * self.b_ro1).clone()

        self.W_out = torch.randn(M, self.d_out, self.d_mlp, device=device) * (
            0.25 / math.sqrt(self.d_mlp)
        )
        self.b_out = torch.zeros(M, self.d_out, device=device)

        self.B_fb_ro1 = torch.randn(M, self.d_mlp, self.d_out, device=device) * (
            0.45 / math.sqrt(self.d_out)
        )
        self.B_fb_hid = torch.randn(M, self.d_feat, self.d_mlp, device=device) / math.sqrt(
            self.d_mlp
        )

        self.M_sst = torch.randn(M, self.d_sst, self.d_out, device=device) * (
            1.2 / math.sqrt(self.d_out)
        )
        self.b_sst = torch.linspace(-0.8, 0.8, self.d_sst, device=device).unsqueeze(0).expand(M, -1)
        self.Q_sst = torch.zeros(M, self.d_mlp, self.d_sst, device=device)

        self.ema_x_energy = torch.full((M, 1, 1), 8.0, device=device)

        self.h = torch.zeros(M, self.d_hid, device=device)
        self.p_in = torch.zeros_like(self.W_in)
        self.p_rec = torch.zeros_like(self.W_rec)
        self.p_z_in = torch.zeros_like(self.W_z_in)
        self.p_z_rec = torch.zeros_like(self.W_z_rec)

        self.E_in = torch.zeros_like(self.W_in)
        self.E_rec = torch.zeros_like(self.W_rec)
        self.E_z_in = torch.zeros_like(self.W_z_in)
        self.E_z_rec = torch.zeros_like(self.W_z_rec)
        self.E_ro1 = torch.zeros_like(self.W_ro1)
        self.E_b_ro1 = torch.zeros_like(self.b_ro1)
        self.E_out = torch.zeros_like(self.W_out)
        self.E_b_out = torch.zeros_like(self.b_out)

        self.E_hab_in = torch.zeros_like(self.W_in)

        self.r_bar = torch.zeros(M, device=device)
        self.dop_scale = torch.ones(M, device=device)
        self.last_act = torch.zeros(M, dtype=torch.long, device=device)
        self.ep_count = 0

        if not self.one_step_tbptt:
            self.run_unipolar_sleep(n_ripples=16, burst_len=256)

    def run_unipolar_sleep(self, n_ripples=4, burst_len=256):
        R = burst_len
        inv_r = 1.0 / float(R - 1)
        target_ro1_rms = 0.45 / math.sqrt(self.d_out)
        target_hid_rms = 2.20 / math.sqrt(self.d_feat)

        for _ in range(n_ripples):
            n_m = F.relu(torch.randn(1, self.d_mlp, R, device=self.device) + 0.25)
            n_m_ac = n_m - n_m.mean(dim=-1, keepdim=True)
            o_m = torch.bmm(self.W_out, n_m.expand(self.M, -1, -1))
            o_m_ac = o_m - o_m.mean(dim=-1, keepdim=True)
            cov_ro1 = torch.bmm(n_m_ac.expand(self.M, -1, -1), o_m_ac.transpose(-1, -2)) * inv_r
            rms_ro1 = cov_ro1.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
            self.B_fb_ro1.mul_(0.65).add_(
                cov_ro1 * (0.35 * target_ro1_rms / rms_ro1)
            ).clamp_(-3.0, 3.0)

            n_f = F.relu(torch.randn(1, self.d_feat, R, device=self.device) + 0.25)
            n_f_ac = n_f - n_f.mean(dim=-1, keepdim=True)
            o_f = torch.bmm(self.W_ro1, n_f.expand(self.M, -1, -1))
            o_f_ac = o_f - o_f.mean(dim=-1, keepdim=True)
            cov_hid = torch.bmm(n_f_ac.expand(self.M, -1, -1), o_f_ac.transpose(-1, -2)) * inv_r
            rms_hid = cov_hid.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
            self.B_fb_hid.mul_(0.65).add_(
                cov_hid * (0.35 * target_hid_rms / rms_hid)
            ).clamp_(-3.0, 3.0)

        for _ in range(n_ripples * 3):
            spont_logits = torch.randn(self.M, self.d_out, device=self.device) * 1.1 + self.b_out
            e_s = 1.2 + torch.tanh(1.5 * spont_logits)
            rs_s = torch.sigmoid(
                torch.bmm(self.M_sst, e_s.unsqueeze(-1)).squeeze(-1) + self.b_sst
            )
            va_s = (
                torch.bmm(self.B_fb_ro1, e_s.unsqueeze(-1)).squeeze(-1)
                - torch.bmm(self.Q_sst, rs_s.unsqueeze(-1)).squeeze(-1)
            )
            rs_norm = rs_s.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
            dQ_s = (
                torch.bmm(va_s.unsqueeze(-1), rs_s.unsqueeze(1)) / rs_norm
                - 0.002 * self.Q_sst
            )
            self.Q_sst = torch.clamp(self.Q_sst + 0.40 * dQ_s, -6.0, 6.0)

    def step(self, x_t, neuromod_reset=0.0, is_decision=False, train=True):
        eff_keep = 1.0 - 0.85 * neuromod_reset
        h_prev = self.h * eff_keep
        z_pre = (
            torch.bmm(self.W_z_in, x_t.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(self.W_z_rec, h_prev.unsqueeze(-1)).squeeze(-1)
            + self.b_z
            - 4.0 * neuromod_reset
        )
        z = torch.sigmoid(z_pre)
        dz = (z * (1.0 - z)).unsqueeze(-1)

        v_in = torch.bmm(self.W_in, x_t.unsqueeze(-1)).squeeze(-1)
        v = v_in + torch.bmm(self.W_rec, h_prev.unsqueeze(-1)).squeeze(-1) + self.b_hid
        cand = torch.tanh(v)
        dcand = (1.0 - cand * cand).unsqueeze(-1)

        self.h = (1.0 - z) * h_prev + z * cand

        rolled_list = [torch.roll(self.h, shifts=s, dims=-1) for s in self.shifts]
        quad_list = [self.h * r for r in rolled_list]
        feats = torch.cat([self.h] + quad_list, dim=-1)

        ro1_pre = torch.bmm(self.W_ro1, feats.unsqueeze(-1)).squeeze(-1) + self.b_ro1
        sig_ro1 = torch.sigmoid(2.2 * ro1_pre)
        if train and neuromod_reset == 0.0:
            self.e_ro1_ema = 0.985 * self.e_ro1_ema + 0.015 * sig_ro1
        sfa_ro1 = sig_ro1 - self.e_ro1_ema
        e_ro1 = sfa_ro1 - sfa_ro1.mean(dim=-1, keepdim=True)
        slope_ro1 = 2.2 * sig_ro1 * (1.0 - sig_ro1)

        logits_raw = torch.bmm(self.W_out, e_ro1.unsqueeze(-1)).squeeze(-1) + self.b_out
        logits = 1.50 * torch.tanh(logits_raw / 1.50) if train else logits_raw
        probs = F.softmax(logits, dim=-1)

        if is_decision:
            self.last_act = (
                torch.multinomial(probs, 1).squeeze(-1) if train else logits_raw.argmax(dim=-1)
            )

        if train:
            if neuromod_reset > 0.0:
                self.p_in = eff_keep * self.p_in
                self.p_rec = eff_keep * self.p_rec
                self.p_z_in = eff_keep * self.p_z_in
                self.p_z_rec = eff_keep * self.p_z_rec
                self.E_hab_in = (0.992 * eff_keep) * self.E_hab_in
            else:
                keep = 0.0 if self.one_step_tbptt else (1.0 - z).unsqueeze(-1)
                z_exp = z.unsqueeze(-1)
                diff_cand = (cand - h_prev).unsqueeze(-1)

                self.p_in = keep * self.p_in + z_exp * dcand * x_t.unsqueeze(1)
                self.p_rec = keep * self.p_rec + z_exp * dcand * h_prev.unsqueeze(1)
                self.p_z_in = keep * self.p_z_in + diff_cand * dz * x_t.unsqueeze(1)
                self.p_z_rec = keep * self.p_z_rec + diff_cand * dz * h_prev.unsqueeze(1)

                x_energy = x_t.pow(2).sum(dim=-1).view(self.M, 1, 1) + 1.0
                self.ema_x_energy = 0.995 * self.ema_x_energy + 0.005 * x_energy

                if self.use_hab_ltd:
                    x_norm = x_t.norm(dim=-1).view(self.M, 1, 1).clamp(min=1e-6)
                    volley_excess = F.relu(x_energy / (self.ema_x_energy + 1e-6) - 2.0)
                    hill_gain = volley_excess.pow(2) / (volley_excess.pow(2) + 1.0)
                    hab_tag = (v_in.unsqueeze(-1) * hill_gain) * (x_t.unsqueeze(1) / (x_norm + 1.0))
                    self.E_hab_in = 0.992 * self.E_hab_in + hab_tag

                e_rate = 1.2 + torch.tanh(1.5 * logits)
                rs = torch.sigmoid(
                    torch.bmm(self.M_sst, e_rate.unsqueeze(-1)).squeeze(-1) + self.b_sst
                )

                if is_decision:
                    err_out = F.one_hot(self.last_act, 2).float() - probs

                    if self.one_step_tbptt:
                        va_ro1 = torch.bmm(
                            self.W_out.transpose(-1, -2), err_out.unsqueeze(-1)
                        ).squeeze(-1)
                        d_ro1 = va_ro1 * slope_ro1
                        d_feat_fb = torch.bmm(
                            self.W_ro1.transpose(-1, -2), d_ro1.unsqueeze(-1)
                        ).squeeze(-1)
                    else:
                        u_top = e_rate + err_out
                        va_ro1 = (
                            torch.bmm(self.B_fb_ro1, u_top.unsqueeze(-1)).squeeze(-1)
                            - torch.bmm(self.Q_sst, rs.unsqueeze(-1)).squeeze(-1)
                        )
                        d_ro1 = va_ro1 * slope_ro1
                        d_feat_fb = torch.bmm(self.B_fb_hid, d_ro1.unsqueeze(-1)).squeeze(-1)

                    fb_h_vec = d_feat_fb[:, : self.d_hid].clone()
                    for idx_s, s in enumerate(self.shifts):
                        df_quad = d_feat_fb[:, (idx_s + 1) * self.d_hid : (idx_s + 2) * self.d_hid]
                        fb_h_vec = (
                            fb_h_vec
                            + df_quad * rolled_list[idx_s]
                            + torch.roll(df_quad * self.h, shifts=-s, dims=-1)
                        )
                    fb_h = fb_h_vec.unsqueeze(-1)

                    self.E_out = torch.bmm(err_out.unsqueeze(-1), e_ro1.unsqueeze(1))
                    self.E_b_out = err_out
                    self.E_ro1 = torch.bmm(d_ro1.unsqueeze(-1), feats.unsqueeze(1))
                    self.E_b_ro1 = d_ro1
                    self.E_in = fb_h * self.p_in
                    self.E_rec = fb_h * self.p_rec
                    self.E_z_in = fb_h * self.p_z_in
                    self.E_z_rec = fb_h * self.p_z_rec
                elif not self.one_step_tbptt:
                    va_tonic = (
                        torch.bmm(self.B_fb_ro1, e_rate.unsqueeze(-1)).squeeze(-1)
                        - torch.bmm(self.Q_sst, rs.unsqueeze(-1)).squeeze(-1)
                    )
                    rs_norm = rs.pow(2).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1.0
                    dQ = (
                        torch.bmm(va_tonic.unsqueeze(-1), rs.unsqueeze(1)) / rs_norm
                        - 0.002 * self.Q_sst
                    )
                    self.Q_sst = torch.clamp(self.Q_sst + 0.35 * dQ, -6.0, 6.0)

    def apply_dopamine(self, target, sleep_interval=20):
        corr = (self.last_act == target).float()
        rew = corr * 2.0 - 1.0
        dop_raw = rew - self.r_bar
        self.r_bar = 0.96 * self.r_bar + 0.04 * rew
        self.dop_scale = 0.95 * self.dop_scale + 0.05 * dop_raw.abs().clamp(min=0.25)
        warmup = min(1.0, (self.ep_count + 1) / 15.0)
        dop_3d = (warmup * torch.clamp(dop_raw / self.dop_scale, -1.5, 1.5)).view(self.M, 1, 1)
        dop_2d = dop_3d.squeeze(-1)

        dW_in = 0.28 * torch.clamp(dop_3d * self.E_in, -1.0, 1.0)
        if self.use_hab_ltd:
            unrew = F.relu(0.0 - dop_3d) * torch.clamp(self.E_hab_in, -1.5, 1.5)
            dW_in = dW_in - 0.24 * unrew

        self.W_out = torch.clamp(
            0.9985 * self.W_out + 0.022 * torch.clamp(dop_3d * self.E_out, -1.0, 1.0), -4.0, 4.0
        )
        self.b_out = torch.clamp(
            0.997 * self.b_out + 0.008 * torch.clamp(dop_2d * self.E_b_out, -1.0, 1.0), -2.0, 2.0
        )
        self.W_ro1 = torch.clamp(
            0.9995 * self.W_ro1 + 0.28 * torch.clamp(dop_3d * self.E_ro1, -1.0, 1.0), -4.0, 4.0
        )
        self.b_ro1 = torch.clamp(
            self.b_ro1_init
            + 0.999 * (self.b_ro1 - self.b_ro1_init)
            + 0.08 * torch.clamp(dop_2d * self.E_b_ro1, -1.0, 1.0),
            -2.8,
            2.8,
        )
        self.W_in = torch.clamp(self.W_in + dW_in, -3.5, 3.5)
        if self.use_hab_ltd:
            w_norms = self.W_in.norm(dim=-1, keepdim=True) + 1e-6
            self.W_in = self.W_in * (0.92 + 0.08 * (self.w_in_target_norm / w_norms))
        self.W_rec = torch.clamp(
            self.W_rec + 0.10 * torch.clamp(dop_3d * self.E_rec, -1.0, 1.0), -2.0, 2.0
        )
        self.W_z_in = torch.clamp(
            self.W_z_in + 0.18 * torch.clamp(dop_3d * self.E_z_in, -1.0, 1.0), -3.5, 3.5
        )
        self.W_z_rec = torch.clamp(
            self.W_z_rec + 0.08 * torch.clamp(dop_3d * self.E_z_rec, -1.0, 1.0), -2.0, 2.0
        )

        self.E_in *= 0.06
        self.E_rec *= 0.06
        self.E_z_in *= 0.06
        self.E_z_rec *= 0.06
        self.E_hab_in *= 0.06
        self.E_ro1 *= 0.06
        self.E_b_ro1 *= 0.06
        self.E_out *= 0.06
        self.E_b_out *= 0.06

        self.ep_count += 1
        if (not self.one_step_tbptt) and (self.ep_count % sleep_interval == 0):
            self.run_unipolar_sleep(n_ripples=4, burst_len=256)

        return corr.mean().item()
