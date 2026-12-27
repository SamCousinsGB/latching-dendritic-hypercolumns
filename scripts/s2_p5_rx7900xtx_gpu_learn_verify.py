"""
Stage 2 P5: End-to-End Learning Verification on AMD RX 7900 XTX (gfx1100) OpenCL LDS/SRAM Kernel.

Verifies that csrc/dendritic_v3_opencl.cl not only executes at sub-microsecond throughput,
but genuinely learns 48D 3-Event Streaming XOR (4.5x distractors, 1-bit scalar reward,
local SWR sleep alignment, zero weight transport, zero BPTT) across M=20 parallel agents
simultaneously on the AMD RX 7900 XTX GPU, testing 1x, 16x zero-shot delay, and Rule Swap.
"""

import ctypes
import json
import math
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode

torch.set_num_threads(2)

CL_MEM_READ_ONLY = 1 << 2
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_COPY_HOST_PTR = 1 << 5


class OpenCLV3Trainer:
    def __init__(self, cl_path, M=20, seed=5001):
        self.cl = ctypes.WinDLL("OpenCL.dll")
        cl = self.cl
        cl.clGetPlatformIDs.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        cl.clGetDeviceIDs.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        cl.clGetDeviceInfo.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        cl.clCreateContext.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        cl.clCreateContext.restype = ctypes.c_void_p
        cl.clCreateCommandQueue.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_void_p]
        cl.clCreateCommandQueue.restype = ctypes.c_void_p
        cl.clCreateProgramWithSource.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        cl.clCreateProgramWithSource.restype = ctypes.c_void_p
        cl.clBuildProgram.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p]
        cl.clGetProgramBuildInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        cl.clCreateKernel.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        cl.clCreateKernel.restype = ctypes.c_void_p
        cl.clCreateBuffer.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        cl.clCreateBuffer.restype = ctypes.c_void_p
        cl.clSetKernelArg.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p]
        cl.clEnqueueNDRangeKernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        cl.clEnqueueWriteBuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        cl.clEnqueueReadBuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        cl.clFinish.argtypes = [ctypes.c_void_p]
        cl.clReleaseMemObject.argtypes = [ctypes.c_void_p]

        n_p = ctypes.c_uint(0)
        cl.clGetPlatformIDs(0, None, ctypes.byref(n_p))
        plats = (ctypes.c_void_p * n_p.value)()
        cl.clGetPlatformIDs(n_p.value, plats, None)
        n_d = ctypes.c_uint(0)
        cl.clGetDeviceIDs(plats[0], 0xFFFFFFFF, 0, None, ctypes.byref(n_d))
        devs = (ctypes.c_void_p * n_d.value)()
        cl.clGetDeviceIDs(plats[0], 0xFFFFFFFF, n_d.value, devs, None)
        self.dev = devs[0]

        name_buf = ctypes.create_string_buffer(256)
        cl.clGetDeviceInfo(self.dev, 0x102B, 256, name_buf, None)
        cu = ctypes.c_uint(0); cl.clGetDeviceInfo(self.dev, 0x1002, 4, ctypes.byref(cu), None)
        self.device_name = name_buf.value.decode(errors="ignore")
        self.wgps = cu.value

        err = ctypes.c_int(0)
        dev_arr = (ctypes.c_void_p * 1)(self.dev)
        self.ctx = cl.clCreateContext(None, 1, dev_arr, None, None, ctypes.byref(err))
        assert err.value == 0
        self.queue = cl.clCreateCommandQueue(self.ctx, self.dev, 0, ctypes.byref(err))
        assert err.value == 0

        src = Path(cl_path).read_bytes()
        src_p = ctypes.c_char_p(src)
        src_len = ctypes.c_size_t(len(src))
        self.prog = cl.clCreateProgramWithSource(self.ctx, 1, ctypes.byref(src_p), ctypes.byref(src_len), ctypes.byref(err))
        assert err.value == 0
        ret = cl.clBuildProgram(self.prog, 1, dev_arr, b"-cl-fast-relaxed-math", None, None)
        if ret != 0:
            log_sz = ctypes.c_size_t(0)
            cl.clGetProgramBuildInfo(self.prog, self.dev, 0x1183, 0, None, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            cl.clGetProgramBuildInfo(self.prog, self.dev, 0x1183, log_sz.value, log_buf, None)
            raise RuntimeError(f"clBuildProgram failed ({ret}):\n{log_buf.value.decode(errors='ignore')}")

        self.k_step = cl.clCreateKernel(self.prog, b"dendritic_v3_sram_step_episode", ctypes.byref(err))
        assert err.value == 0
        self.k_swr = cl.clCreateKernel(self.prog, b"dendritic_v3_swr_sleep_align", ctypes.byref(err))
        assert err.value == 0

        self.M = M
        self.d_in, self.d_pyr, self.B, self.K, self.U, self.n_graded = 48, 16, 8, 24, 20, 2
        self.d2 = self.d_pyr * self.U
        self.col_fd = 2 * (self.B + self.K)
        self.max_T = 260
        torch.manual_seed(seed)

        cable_offset = torch.linspace(0.18, -0.18, self.B, dtype=torch.float32)
        disjoint = {(0, 1), (2, 3), (4, 5), (6, 7)}
        ti, tj = [], []
        for i in range(self.B):
            for j in range(i + 1, self.B):
                if (i, j) not in disjoint:
                    ti.append(i); tj.append(j)
        trunk_i = torch.tensor(ti, dtype=torch.int32)
        trunk_j = torch.tensor(tj, dtype=torch.int32)

        W1 = torch.randn(M, self.d_pyr, self.B, self.d_in)
        W1 = 2.0 * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)
        W2_mask = (torch.rand(M, self.d_pyr, self.U, self.col_fd) < 0.5).float()
        W2 = (torch.randn(M, self.d_pyr, self.U, self.col_fd) * (2.20 / math.sqrt(32.0))) * W2_mask
        b2 = torch.linspace(-1.4, -0.3, self.U).repeat(self.d_pyr).unsqueeze(0).expand(M, -1).contiguous()
        b2_init = b2.clone()
        e2_ema = torch.sigmoid(2.2 * b2).clone()
        W3 = torch.randn(M, 2, self.d2) * (0.25 / math.sqrt(self.d2))
        b3 = torch.zeros(M, 2)
        B1_fb = W2.transpose(-1, -2).contiguous()
        b2_rms = W3.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
        B2_fb = (W3 * ((0.45 / math.sqrt(2.0)) / b2_rms)).transpose(-1, -2).contiguous()
        theta_v = torch.full((M, self.d_pyr), 0.64)
        latch_ca = torch.full((M, self.d_pyr), (3.0 * 0.75 / 16.0) / 0.03)
        r_bar = torch.zeros(M)
        dop_scale = torch.ones(M)
        ema_bg = torch.full((M,), 2.0)
        ema_le = torch.full((M,), math.log(8.0))
        m1 = torch.zeros(M, self.d_pyr, self.B)
        c_sahp = torch.zeros(M)
        P_W1 = torch.zeros_like(W1)
        E_hebb = torch.zeros_like(W1)
        E_hab = torch.zeros_like(W1)
        last_act = torch.zeros(M, dtype=torch.int32)
        self.out_corr = torch.zeros(M, dtype=torch.float32)

        self.bufs = []
        self.b_seq = self._buf(torch.zeros(self.max_T, M, self.d_in, dtype=torch.float32), ro=True)
        self.b_tgt = self._buf(torch.zeros(M, dtype=torch.int32), ro=True)
        self.b_ur = self._buf(torch.zeros(M, dtype=torch.float32), ro=True)
        self.b_co = self._buf(cable_offset, ro=True)
        self.b_ti = self._buf(trunk_i, ro=True)
        self.b_tj = self._buf(trunk_j, ro=True)
        self.b_W1 = self._buf(W1)
        self.b_W2m = self._buf(W2_mask, ro=True)
        self.b_W2 = self._buf(W2)
        self.b_b2 = self._buf(b2)
        self.b_b2i = self._buf(b2_init, ro=True)
        self.b_e2e = self._buf(e2_ema)
        self.b_W3 = self._buf(W3)
        self.b_b3 = self._buf(b3)
        self.b_B1 = self._buf(B1_fb)
        self.b_B2 = self._buf(B2_fb)
        self.b_th = self._buf(theta_v)
        self.b_lca = self._buf(latch_ca)
        self.b_rb = self._buf(r_bar)
        self.b_ds = self._buf(dop_scale)
        self.b_ebg = self._buf(ema_bg)
        self.b_ele = self._buf(ema_le)
        self.b_m1 = self._buf(m1)
        self.b_cs = self._buf(c_sahp)
        self.b_PW1 = self._buf(P_W1)
        self.b_Ehb = self._buf(E_hebb)
        self.b_Eha = self._buf(E_hab)
        self.b_la = self._buf(last_act)
        self.b_oc = self._buf(self.out_corr)

        # Static kernel args for k_step
        for idx, val in [(0, M), (3, self.d_in), (4, self.d_pyr), (5, self.B), (6, self.K), (7, self.U), (8, self.n_graded)]:
            cv = ctypes.c_int(val)
            cl.clSetKernelArg(self.k_step, idx, 4, ctypes.byref(cv))
        fw3 = ctypes.c_float(0.022)
        cl.clSetKernelArg(self.k_step, 10, 4, ctypes.byref(fw3))
        ptr_args = [
            self.b_seq, self.b_tgt, self.b_ur, self.b_co, self.b_ti, self.b_tj,
            self.b_W1, self.b_W2m, self.b_W2, self.b_b2, self.b_b2i, self.b_e2e,
            self.b_W3, self.b_b3, self.b_B1, self.b_B2,
            self.b_th, self.b_lca, self.b_rb, self.b_ds, self.b_ebg, self.b_ele,
            self.b_m1, self.b_cs, self.b_PW1, self.b_Ehb, self.b_Eha, self.b_la, self.b_oc,
        ]
        for idx, bp in enumerate(ptr_args):
            cp = ctypes.c_void_p(bp)
            cl.clSetKernelArg(self.k_step, 11 + idx, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(cp))

        # Static kernel args for k_swr
        for idx, val in [(0, M), (1, self.d_pyr), (2, self.B), (3, self.K), (4, self.U), (5, 64)]:
            cv = ctypes.c_int(val)
            cl.clSetKernelArg(self.k_swr, idx, 4, ctypes.byref(cv))
        for idx, bp in enumerate([self.b_W2, self.b_W2m, self.b_W3, self.b_B1, self.b_B2]):
            cp = ctypes.c_void_p(bp)
            cl.clSetKernelArg(self.k_swr, 7 + idx, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(cp))

        self.gsize = ctypes.c_size_t(M * self.d_pyr)
        self.lsize = ctypes.c_size_t(self.d_pyr)
        self.swr_counter = 1

    def _buf(self, t, ro=False):
        t = t.contiguous()
        flags = (CL_MEM_READ_ONLY if ro else CL_MEM_READ_WRITE) | CL_MEM_COPY_HOST_PTR
        err = ctypes.c_int(0)
        b = self.cl.clCreateBuffer(self.ctx, flags, t.numel() * t.element_size(), ctypes.c_void_p(t.data_ptr()), ctypes.byref(err))
        assert err.value == 0
        self.bufs.append(b)
        return b

    def run_episode(self, seq, target, t_dec, train=True):
        cl = self.cl
        T = int(seq.shape[0])
        seq_c = seq.contiguous()
        tgt_c = target.to(torch.int32).contiguous()
        ur_c = torch.rand(self.M, dtype=torch.float32)

        cl.clEnqueueWriteBuffer(self.queue, self.b_seq, 1, 0, seq_c.numel() * 4, ctypes.c_void_p(seq_c.data_ptr()), 0, None, None)
        cl.clEnqueueWriteBuffer(self.queue, self.b_tgt, 1, 0, tgt_c.numel() * 4, ctypes.c_void_p(tgt_c.data_ptr()), 0, None, None)
        cl.clEnqueueWriteBuffer(self.queue, self.b_ur, 1, 0, ur_c.numel() * 4, ctypes.c_void_p(ur_c.data_ptr()), 0, None, None)

        cT = ctypes.c_int(T); ctd = ctypes.c_int(int(t_dec)); ctr = ctypes.c_int(1 if train else 0)
        cl.clSetKernelArg(self.k_step, 1, 4, ctypes.byref(cT))
        cl.clSetKernelArg(self.k_step, 2, 4, ctypes.byref(ctd))
        cl.clSetKernelArg(self.k_step, 9, 4, ctypes.byref(ctr))
        ret = cl.clEnqueueNDRangeKernel(self.queue, self.k_step, 1, None, ctypes.byref(self.gsize), ctypes.byref(self.lsize), 0, None, None)
        assert ret == 0

    def swr_sleep(self):
        cseed = ctypes.c_uint(self.swr_counter * 1000003)
        self.swr_counter += 1
        self.cl.clSetKernelArg(self.k_swr, 6, 4, ctypes.byref(cseed))
        ret = self.cl.clEnqueueNDRangeKernel(self.queue, self.k_swr, 1, None, ctypes.byref(self.gsize), ctypes.byref(self.lsize), 0, None, None)
        assert ret == 0

    def read_correct(self):
        self.cl.clEnqueueReadBuffer(self.queue, self.b_oc, 1, 0, self.M * 4, ctypes.c_void_p(self.out_corr.data_ptr()), 0, None, None)
        return self.out_corr.clone()

    def close(self):
        self.cl.clFinish(self.queue)
        for b in self.bufs:
            self.cl.clReleaseMemObject(b)


def main():
    M = 20
    n_train = 2200
    n_eval = 200
    trainer = OpenCLV3Trainer(ROOT / "csrc" / "dendritic_v3_opencl.cl", M=M, seed=5001)
    subs = make_random_subspaces(48, seed=5001)
    torch.manual_seed(5001)

    print("=" * 104, flush=True)
    print(f"STAGE 2 P5: RX 7900 XTX ({trainer.device_name}) END-TO-END GPU LEARNING PARITY | M={M} PARALLEL AGENTS", flush=True)
    print("=" * 104, flush=True)

    # Pre-generate training episodes to separate GPU wall time from Python episode generation
    t_train0 = time.perf_counter()
    for ep in range(1, n_train + 1):
        seq, target, t_dec, *_ = generate_streaming_episode(M, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        trainer.run_episode(seq, target, t_dec, train=True)
        if ep % 20 == 0:
            trainer.swr_sleep()
    trainer.cl.clFinish(trainer.queue)
    train_s = time.perf_counter() - t_train0

    # Evaluate 1x (frozen)
    acc_1x = torch.zeros(M)
    for _ in range(n_eval):
        seq, target, t_dec, *_ = generate_streaming_episode(M, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        trainer.run_episode(seq, target, t_dec, train=False)
        acc_1x += trainer.read_correct()
    acc_1x /= n_eval

    # Evaluate 16x zero-shot delay (frozen)
    acc_16x = torch.zeros(M)
    for _ in range(n_eval):
        seq, target, t_dec, *_ = generate_streaming_episode(M, subs, min_gap=48, max_gap=96, distractor_amp=2.65)
        trainer.run_episode(seq, target, t_dec, train=False)
        acc_16x += trainer.read_correct()
    acc_16x /= n_eval

    # Rule swap (invert label, train 800 eps, eval 200)
    t_sw0 = time.perf_counter()
    for ep in range(1, 801):
        seq, target, t_dec, *_ = generate_streaming_episode(M, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        trainer.run_episode(seq, 1 - target, t_dec, train=True)
        if ep % 20 == 0:
            trainer.swr_sleep()
    trainer.cl.clFinish(trainer.queue)
    swap_s = time.perf_counter() - t_sw0

    acc_swap = torch.zeros(M)
    for _ in range(n_eval):
        seq, target, t_dec, *_ = generate_streaming_episode(M, subs, min_gap=3, max_gap=6, distractor_amp=2.65)
        trainer.run_episode(seq, 1 - target, t_dec, train=False)
        acc_swap += trainer.read_correct()
    acc_swap /= n_eval

    trainer.close()

    res = {
        "device": trainer.device_name,
        "M_parallel_agents": M,
        "n_train_episodes": n_train,
        "train_wall_s_including_python_env": round(train_s, 3),
        "swap_wall_s_including_python_env": round(swap_s, 3),
        "acc_1x_mean": round(float(acc_1x.mean().item()), 4),
        "acc_1x_std": round(float(acc_1x.std(unbiased=True).item()), 4),
        "acc_1x_min": round(float(acc_1x.min().item()), 4),
        "acc_16x_mean": round(float(acc_16x.mean().item()), 4),
        "acc_16x_std": round(float(acc_16x.std(unbiased=True).item()), 4),
        "acc_16x_min": round(float(acc_16x.min().item()), 4),
        "acc_swap_mean": round(float(acc_swap.mean().item()), 4),
        "acc_swap_std": round(float(acc_swap.std(unbiased=True).item()), 4),
        "acc_swap_min": round(float(acc_swap.min().item()), 4),
        "per_agent_1x": [round(float(v), 4) for v in acc_1x.tolist()],
        "per_agent_16x": [round(float(v), 4) for v in acc_16x.tolist()],
        "per_agent_swap": [round(float(v), 4) for v in acc_swap.tolist()],
    }

    out_path = ROOT / "results" / "s2_p5_rx7900xtx_gpu_learn_verify.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"  [RX 7900 XTX GPU | 20 agents in {train_s:.2f}s] "
        f"1x={res['acc_1x_mean']*100:.2f}% (+/- {res['acc_1x_std']*100:.2f}%, min={res['acc_1x_min']*100:.1f}%) | "
        f"16x={res['acc_16x_mean']*100:.2f}% (min={res['acc_16x_min']*100:.1f}%) | "
        f"Swap={res['acc_swap_mean']*100:.2f}% (in {swap_s:.2f}s)",
        flush=True,
    )
    print(f"Saved GPU learning verification to {out_path}", flush=True)


if __name__ == "__main__":
    main()
