import ctypes
import json
import math
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dendritic_learning.models.cortical_hypercolumns_v3 import CorticalHypercolumnNetworkV3
from dendritic_learning.benchmarks.streaming_xor import make_random_subspaces, generate_streaming_episode

torch.set_num_threads(8)

CL_MEM_READ_ONLY = 1 << 2
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_COPY_HOST_PTR = 1 << 5


class OpenCLRunner:
    def __init__(self, cl_path):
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
        lms = ctypes.c_ulonglong(0); cl.clGetDeviceInfo(self.dev, 0x1023, 8, ctypes.byref(lms), None)
        self.device_info = {"name": name_buf.value.decode(errors="ignore"), "wgps": cu.value, "lds_kib": lms.value // 1024}

        err = ctypes.c_int(0)
        dev_arr = (ctypes.c_void_p * 1)(self.dev)
        self.ctx = cl.clCreateContext(None, 1, dev_arr, None, None, ctypes.byref(err))
        assert err.value == 0, f"clCreateContext err={err.value}"
        self.queue = cl.clCreateCommandQueue(self.ctx, self.dev, 0, ctypes.byref(err))
        assert err.value == 0, f"clCreateCommandQueue err={err.value}"

        src = Path(cl_path).read_bytes()
        src_p = ctypes.c_char_p(src)
        src_len = ctypes.c_size_t(len(src))
        self.prog = cl.clCreateProgramWithSource(self.ctx, 1, ctypes.byref(src_p), ctypes.byref(src_len), ctypes.byref(err))
        assert err.value == 0, f"clCreateProgramWithSource err={err.value}"
        ret = cl.clBuildProgram(self.prog, 1, dev_arr, b"-cl-fast-relaxed-math", None, None)
        if ret != 0:
            log_sz = ctypes.c_size_t(0)
            cl.clGetProgramBuildInfo(self.prog, self.dev, 0x1183, 0, None, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            cl.clGetProgramBuildInfo(self.prog, self.dev, 0x1183, log_sz.value, log_buf, None)
            raise RuntimeError(f"clBuildProgram failed ({ret}):\n{log_buf.value.decode(errors='ignore')}")
        self.kernel = cl.clCreateKernel(self.prog, b"dendritic_v3_sram_step_episode", ctypes.byref(err))
        assert err.value == 0, f"clCreateKernel err={err.value}"

    def make_buf(self, tensor, read_only=False):
        t = tensor.contiguous()
        flags = (CL_MEM_READ_ONLY if read_only else CL_MEM_READ_WRITE) | CL_MEM_COPY_HOST_PTR
        err = ctypes.c_int(0)
        nbytes = t.numel() * t.element_size()
        buf = self.cl.clCreateBuffer(self.ctx, flags, nbytes, ctypes.c_void_p(t.data_ptr()), ctypes.byref(err))
        assert err.value == 0, f"clCreateBuffer err={err.value} nbytes={nbytes}"
        return buf, nbytes


def benchmark_gpu_scale(runner, M, n_episodes=100, T=18, t_dec=14):
    cl = runner.cl
    d_in, d_pyr, B, K, U, n_graded = 48, 16, 8, 24, 20, 2
    d2 = d_pyr * U
    col_fd = 2 * (B + K)
    torch.manual_seed(6001)

    # Build lightweight GPU-resident state directly for M parallel independent agents!
    cable_offset = torch.linspace(0.18, -0.18, B, dtype=torch.float32)
    disjoint = {(0, 1), (2, 3), (4, 5), (6, 7)}
    ti, tj = [], []
    for i in range(B):
        for j in range(i + 1, B):
            if (i, j) not in disjoint:
                ti.append(i); tj.append(j)
    trunk_i = torch.tensor(ti, dtype=torch.int32)
    trunk_j = torch.tensor(tj, dtype=torch.int32)

    W1 = torch.randn(M, d_pyr, B, d_in)
    W1 = 2.0 * W1 / (W1.norm(dim=-1, keepdim=True) + 1e-6)
    W2_mask = (torch.rand(M, d_pyr, U, col_fd) < 0.5).float()
    W2 = (torch.randn(M, d_pyr, U, col_fd) * (2.20 / math.sqrt(32.0))) * W2_mask
    b2 = torch.linspace(-1.4, -0.3, U).repeat(d_pyr).unsqueeze(0).expand(M, -1).contiguous()
    b2_init = b2.clone()
    e2_ema = torch.sigmoid(2.2 * b2).clone()
    W3 = torch.randn(M, 2, d2) * (0.25 / math.sqrt(d2))
    b3 = torch.zeros(M, 2)
    B1_fb = W2.transpose(-1, -2).contiguous()
    B2_fb = W3.transpose(-1, -2).contiguous()
    theta_v = torch.full((M, d_pyr), 0.64)
    latch_ca = torch.full((M, d_pyr), (3.0 * 0.75 / 16.0) / 0.03)
    r_bar = torch.zeros(M)
    dop_scale = torch.ones(M)
    ema_bg = torch.full((M,), 2.0)
    ema_le = torch.full((M,), math.log(8.0))
    m1 = torch.zeros(M, d_pyr, B)
    c_sahp = torch.zeros(M)
    P_W1 = torch.zeros_like(W1)
    E_hebb = torch.zeros_like(W1)
    E_hab = torch.zeros_like(W1)
    last_act = torch.zeros(M, dtype=torch.int32)
    out_corr = torch.zeros(M, dtype=torch.float32)

    seq = torch.randn(T, M, d_in) * 0.25
    target = torch.randint(0, 2, (M,), dtype=torch.int32)
    u_rand = torch.rand(M, dtype=torch.float32)

    bufs = []
    def reg(t, ro=False):
        b, nb = runner.make_buf(t, read_only=ro)
        bufs.append(b)
        return b

    b_seq = reg(seq, True); b_tgt = reg(target, True); b_ur = reg(u_rand, True)
    b_co = reg(cable_offset, True); b_ti = reg(trunk_i, True); b_tj = reg(trunk_j, True)
    b_W1 = reg(W1); b_W2m = reg(W2_mask, True); b_W2 = reg(W2)
    b_b2 = reg(b2); b_b2i = reg(b2_init, True); b_e2e = reg(e2_ema)
    b_W3 = reg(W3); b_b3 = reg(b3); b_B1 = reg(B1_fb, True); b_B2 = reg(B2_fb, True)
    b_th = reg(theta_v); b_lca = reg(latch_ca); b_rb = reg(r_bar); b_ds = reg(dop_scale)
    b_ebg = reg(ema_bg); b_ele = reg(ema_le); b_m1 = reg(m1); b_cs = reg(c_sahp)
    b_PW1 = reg(P_W1); b_Ehb = reg(E_hebb); b_Eha = reg(E_hab)
    b_la = reg(last_act); b_oc = reg(out_corr)

    int_args = [M, T, t_dec, d_in, d_pyr, B, K, U, n_graded, 1]
    for idx, val in enumerate(int_args):
        cval = ctypes.c_int(val)
        cl.clSetKernelArg(runner.kernel, idx, 4, ctypes.byref(cval))
    fw3 = ctypes.c_float(0.022)
    cl.clSetKernelArg(runner.kernel, 10, 4, ctypes.byref(fw3))
    ptr_args = [
        b_seq, b_tgt, b_ur, b_co, b_ti, b_tj,
        b_W1, b_W2m, b_W2, b_b2, b_b2i, b_e2e, b_W3, b_b3, b_B1, b_B2,
        b_th, b_lca, b_rb, b_ds, b_ebg, b_ele, b_m1, b_cs, b_PW1, b_Ehb, b_Eha, b_la, b_oc,
    ]
    for idx, bp in enumerate(ptr_args):
        cp = ctypes.c_void_p(bp)
        cl.clSetKernelArg(runner.kernel, 11 + idx, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(cp))

    gsize = ctypes.c_size_t(M * d_pyr)
    lsize = ctypes.c_size_t(d_pyr)

    # Warmup
    for _ in range(5):
        ret = cl.clEnqueueNDRangeKernel(runner.queue, runner.kernel, 1, None, ctypes.byref(gsize), ctypes.byref(lsize), 0, None, None)
        assert ret == 0, f"enqueue err={ret}"
    cl.clFinish(runner.queue)

    # Timed resident GPU execution
    t0 = time.perf_counter()
    for _ in range(n_episodes):
        cl.clEnqueueNDRangeKernel(runner.queue, runner.kernel, 1, None, ctypes.byref(gsize), ctypes.byref(lsize), 0, None, None)
    cl.clFinish(runner.queue)
    dt = time.perf_counter() - t0

    # Read back output to verify finite values
    cl.clEnqueueReadBuffer(runner.queue, b_oc, 1, 0, out_corr.numel() * 4, ctypes.c_void_p(out_corr.data_ptr()), 0, None, None)
    finite_ok = bool(torch.isfinite(out_corr).all())

    for b in bufs:
        cl.clReleaseMemObject(b)

    total_agent_steps = M * n_episodes * T
    us_per_agent_step = 1e6 * dt / total_agent_steps
    ep_per_sec = (M * n_episodes) / dt
    return {
        "M_parallel_streams": M,
        "n_episodes": n_episodes,
        "T": T,
        "elapsed_s": round(dt, 4),
        "us_per_agent_step": round(us_per_agent_step, 4),
        "agent_episodes_per_sec": round(ep_per_sec, 1),
        "finite_ok": finite_ok,
    }


def main():
    cl_path = ROOT / "csrc" / "dendritic_v3_opencl.cl"
    runner = OpenCLRunner(cl_path)
    print("=" * 110, flush=True)
    print(f"STAGE 2 P5: NATIVE RX 7900 XTX OPENCL LDS/SRAM KERNEL BENCHMARK | {runner.device_info}", flush=True)
    print("=" * 110, flush=True)

    rows = []
    for M in [16, 64, 256, 1024, 2048]:
        r = benchmark_gpu_scale(runner, M=M, n_episodes=100, T=18, t_dec=14)
        rows.append(r)
        print(
            f"  [GPU gfx1100 LDS/SRAM | M={M:4d} parallel streams] "
            f"{r['us_per_agent_step']:7.3f} us / agent-step | "
            f"{r['agent_episodes_per_sec']:10.1f} agent-eps/sec | "
            f"100 eps in {r['elapsed_s']*1000:6.1f} ms | finite={r['finite_ok']}",
            flush=True,
        )

    out_path = ROOT / "results" / "s2_p5_rx7900xtx_gpu_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"device": runner.device_info, "sram_lds_bytes_per_wg": 10752, "benchmarks": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved RX 7900 XTX GPU benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
