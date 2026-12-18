#!/usr/bin/env python3
"""可微 MLS-MPM（Taichi，CPU）。格式照 MonoPhysics 官方代码 simulator/mpm_simulator.py：

  - 二次 B 样条核，MLS/APIC 传递；每个子步先 F ← (I + dt·C)·F，再用新的 F 算应力
  - 弹性本构（原代码的 material 10）：Kirchhoff 应力 τ = μ·F·Fᵀ + (λ·ln J − μ)·I
  - 网格：v = p / (m + mass_eps) + dt·g
  - 地面是“粘”的：网格对齐到地面，z ≤ 地面的网格节点速度清零
没有照搬的：
  - 触地判定：原代码是“有粒子离地面不到 0.5·dx”，这里是 1.5·dx（见下面 CONTACT_REACH 的说明）。
  - mass_eps：原代码是 1e-4·1000·dx³，等于给速度加了一个数值阻尼；这里默认 1e-9·1000·dx³（见下面 MASS_EPS_REL 的说明）。
  - 主伸长的 SVD 截断（[0.1, 10]；弹性物体正常下落时用不到）。这里改成：出现 J ≤ 0 或非有限值就算这次仿真失败，由外层把时间步减半重试。
  - 网格：原代码用稀疏网格；这里用一个跟着物体走的小窗口（每个子步重新对齐到同一套全局网格上，结果和整张网格一样）。
另外多了一组“示踪点”（物体表面的点）：没有质量，只跟着网格速度走，用来算轮廓。

反传：每 50 个子步（一段）的开头存一次状态；反传时一段一段重算再回传，内存只和一段的长度有关。
"""
import os

import numpy as np
import taichi as ti

_INIT = False
FP = ti.f32 if os.environ.get("MPM_FP", "64") == "32" else ti.f64       # 默认双精度；GPU 上可以用 MPM_FP=32
NP_FP = np.float32 if FP == ti.f32 else np.float64
CHUNK = 50                                                              # 每段最多 50 个子步；段的开头存一次状态（反传时一段一段重算）
# 网格质量的下限 mass_eps = MASS_EPS_REL·1000·dx³。原代码用 1e-4：实心处每个节点的质量约 1000·dx³，
# 所以 v = p/(m + mass_eps) 相当于每个子步把速度乘 0.9999，一帧 50~200 个子步就掉 0.5%~2%。
# 数据集的自由下落段没有这种阻尼（和抛体运动对得上），所以这里默认取 1e-9，只留着防除零。
MASS_EPS_REL = float(os.environ.get("MPM_MASS_EPS_REL", "1e-9"))
# 触地判定：有粒子离地面不到 CONTACT_REACH·dx。原代码取 0.5。二次 B 样条的核宽 1.5·dx，粒子一进到离地 1.5·dx 以内，
# 地面那层（速度清零的）节点就开始拖住它；粒子少、dx 大的时候，硬的物体在离地 0.5·dx 以上就被弹回去了，
# 用 0.5 会一直判成“没触地”（PEEKABOO、真值 E：最低只到 0.60·dx）。所以这里取 1.5：粒子开始受地面影响就算触地。
CONTACT_REACH = float(os.environ.get("MPM_CONTACT_REACH", "1.5"))


def init(threads=None):
    """MPM_ARCH=cpu（默认）或 cuda；MPM_THREADS：CPU 线程数。"""
    global _INIT
    if not _INIT:
        threads = threads or int(os.environ.get("MPM_THREADS", "1"))
        if os.environ.get("MPM_ARCH", "cpu") == "cuda":
            ti.init(arch=ti.cuda, default_fp=FP, default_ip=ti.i32, offline_cache=True, log_level=ti.ERROR)
        else:
            ti.init(arch=ti.cpu, default_fp=FP, default_ip=ti.i32, cpu_max_num_threads=threads, offline_cache=True, log_level=ti.ERROR)
        _INIT = True


@ti.data_oriented
class MPMSim:
    def __init__(self, n_particles, n_tracers, grid, max_sub=400, rho=1000.0, gravity=(0.0, 0.0, -9.81), z_ground=0.0, fps=20.0, chunk=CHUNK):
        init()
        self.N, self.M, self.G, self.max_sub, self.chunk = int(n_particles), int(max(n_tracers, 1)), int(grid), int(max_sub), int(chunk)
        self.n_tracers, self.fps = int(n_tracers), float(fps)
        S, N, M, G = self.chunk + 1, self.N, self.M, self.G
        self.x = ti.Vector.field(3, FP, shape=(S, N), needs_grad=True)
        self.v = ti.Vector.field(3, FP, shape=(S, N), needs_grad=True)
        self.C = ti.Matrix.field(3, 3, FP, shape=(S, N), needs_grad=True)
        self.F = ti.Matrix.field(3, 3, FP, shape=(S, N), needs_grad=True)
        self.xt = ti.Vector.field(3, FP, shape=(S, M), needs_grad=True)
        self.vol = ti.field(FP, shape=N, needs_grad=True)
        self.E = ti.field(FP, shape=(), needs_grad=True)
        self.nu = ti.field(FP, shape=(), needs_grad=True)
        self.grid_v_in = ti.Vector.field(3, FP, shape=(G, G, G), needs_grad=True)
        self.grid_m = ti.field(FP, shape=(G, G, G), needs_grad=True)
        self.grid_v_out = ti.Vector.field(3, FP, shape=(G, G, G), needs_grad=True)
        self.win = ti.Vector.field(3, ti.i32, shape=S)          # 段内每个子步窗口左下角的全局网格下标
        self.lo = ti.Vector.field(3, ti.i32, shape=())
        self.dt, self.dx, self.inv_dx = ti.field(FP, shape=()), ti.field(FP, shape=()), ti.field(FP, shape=())
        self.mass_eps, self.live_eps, self.rho = ti.field(FP, shape=()), ti.field(FP, shape=()), ti.field(FP, shape=())
        self.origin, self.g = ti.Vector.field(3, FP, shape=()), ti.Vector.field(3, FP, shape=())
        self.n_bad, self.n_out = ti.field(ti.i32, shape=()), ti.field(ti.i32, shape=())
        self.hmin, self.vmax2 = ti.field(FP, shape=()), ti.field(FP, shape=())
        self.rho[None] = rho
        self.g[None] = list(gravity)
        self.origin[None] = [0.0, 0.0, float(z_ground)]      # 网格坐标 = (x − origin)/dx；z = 0 的那层节点正好在地面上
        self.ckpt = []
        # GPU 上用并行版的 pre；CPU 上串行版更快（MPM_PRE=par / serial 可以强制指定）
        self.par_pre = os.environ.get("MPM_PRE", "par" if os.environ.get("MPM_ARCH", "cpu") == "cuda" else "serial") == "par"

    # ------------------------------------------------------------------ 核
    @ti.func
    def stencil(self, xw, s):
        xp = (xw - self.origin[None]) * self.inv_dx[None]
        base = ti.floor(xp - 0.5, ti.i32)
        fx = xp - base.cast(FP)
        w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]      # 二次 B 样条权重
        b = base - self.win[s]
        inside = (b >= 0).all() and (b <= self.G - 3).all()
        return b, fx, w, inside

    @ti.kernel
    def pre(self, s: ti.i32, do_check: ti.i32):
        """一个子步开始前：定窗口、（可选）检查状态、清网格。不参与求导。"""
        for _ in range(1):                       # 里面是串行循环（比并行的原子操作快得多）
            lo = ti.Vector([1 << 30, 1 << 30, 1 << 30])
            for p in range(self.N):
                lo = ti.min(lo, ti.floor((self.x[s, p] - self.origin[None]) * self.inv_dx[None] - 0.5, ti.i32))
            for q in range(self.M):
                lo = ti.min(lo, ti.floor((self.xt[s, q] - self.origin[None]) * self.inv_dx[None] - 0.5, ti.i32))
            self.win[s] = lo - 1
            if do_check:                          # 这个子步开始时的状态有没有坏掉（非有限、J ≤ 0、跑出窗口），顺便记最低高度和最大速度
                bad, out, hmin, vmax2 = 0, 0, self.hmin[None], self.vmax2[None]
                hi = ti.Vector([self.G - 3, self.G - 3, self.G - 3])
                for p in range(self.N):
                    x = self.x[s, p]
                    if ti.math.isnan(x).any() or ti.math.isinf(x).any() or self.F[s, p].determinant() <= 0.0:
                        bad += 1
                    hmin = ti.min(hmin, x[2] - self.origin[None][2])
                    vmax2 = ti.max(vmax2, self.v[s, p].dot(self.v[s, p]))
                    b = ti.floor((x - self.origin[None]) * self.inv_dx[None] - 0.5, ti.i32) - self.win[s]
                    if not (b <= hi).all():
                        out += 1
                for q in range(self.M):
                    b = ti.floor((self.xt[s, q] - self.origin[None]) * self.inv_dx[None] - 0.5, ti.i32) - self.win[s]
                    if not (b <= hi).all():
                        out += 1
                self.n_bad[None] += bad
                self.n_out[None] += out
                self.hmin[None] = hmin
                self.vmax2[None] = vmax2
        for I in ti.grouped(self.grid_m):
            self.grid_m[I] = 0.0
            self.grid_v_in[I] = ti.Vector.zero(FP, 3)
            self.grid_v_out[I] = ti.Vector.zero(FP, 3)

    @ti.kernel
    def pre_par(self, s: ti.i32, do_check: ti.i32):
        """和 pre 做同样的事，但循环是并行的（归约用原子操作）。GPU 上用这个：串行循环在 GPU 上只有一个线程，很慢。"""
        lo0, lo1, lo2 = 1 << 30, 1 << 30, 1 << 30
        for p in range(self.N):
            b = ti.floor((self.x[s, p] - self.origin[None]) * self.inv_dx[None] - 0.5, ti.i32)
            ti.atomic_min(lo0, b[0]); ti.atomic_min(lo1, b[1]); ti.atomic_min(lo2, b[2])
        for q in range(self.M):
            b = ti.floor((self.xt[s, q] - self.origin[None]) * self.inv_dx[None] - 0.5, ti.i32)
            ti.atomic_min(lo0, b[0]); ti.atomic_min(lo1, b[1]); ti.atomic_min(lo2, b[2])
        self.win[s] = ti.Vector([lo0, lo1, lo2]) - 1
        bad, out, hmin, vmax2 = 0, 0, self.hmin[None], self.vmax2[None]
        for p in range(self.N):
            if do_check:
                x = self.x[s, p]
                if ti.math.isnan(x).any() or ti.math.isinf(x).any() or self.F[s, p].determinant() <= 0.0:
                    bad += 1
                ti.atomic_min(hmin, x[2] - self.origin[None][2])
                ti.atomic_max(vmax2, self.v[s, p].dot(self.v[s, p]))
                b = ti.floor((x - self.origin[None]) * self.inv_dx[None] - 0.5, ti.i32) - self.win[s]
                if not (b <= self.G - 3).all():
                    out += 1
        for q in range(self.M):
            if do_check:
                b = ti.floor((self.xt[s, q] - self.origin[None]) * self.inv_dx[None] - 0.5, ti.i32) - self.win[s]
                if not (b <= self.G - 3).all():
                    out += 1
        self.n_bad[None] += bad
        self.n_out[None] += out
        self.hmin[None] = hmin
        self.vmax2[None] = vmax2
        for I in ti.grouped(self.grid_m):
            self.grid_m[I] = 0.0
            self.grid_v_in[I] = ti.Vector.zero(FP, 3)
            self.grid_v_out[I] = ti.Vector.zero(FP, 3)

    @ti.kernel
    def clear_grid(self):
        for I in ti.grouped(self.grid_m):
            self.grid_m[I] = 0.0
            self.grid_m.grad[I] = 0.0
            self.grid_v_in[I] = ti.Vector.zero(FP, 3)
            self.grid_v_in.grad[I] = ti.Vector.zero(FP, 3)
            self.grid_v_out[I] = ti.Vector.zero(FP, 3)
            self.grid_v_out.grad[I] = ti.Vector.zero(FP, 3)

    @ti.func
    def p2g_one(self, s, p):
        F_new = (ti.Matrix.identity(FP, 3) + self.dt[None] * self.C[s, p]) @ self.F[s, p]
        self.F[s + 1, p] = F_new
        J = ti.max(F_new.determinant(), 1e-9)
        mu = self.E[None] / (2.0 * (1.0 + self.nu[None]))
        lam = self.E[None] * self.nu[None] / ((1.0 + self.nu[None]) * (1.0 - 2.0 * self.nu[None]))
        tau = mu * (F_new @ F_new.transpose()) + (lam * ti.log(J) - mu) * ti.Matrix.identity(FP, 3)
        mass = self.rho[None] * self.vol[p]
        affine = -(self.dt[None] * self.vol[p] * 4.0 * self.inv_dx[None] * self.inv_dx[None]) * tau + mass * self.C[s, p]
        b, fx, w, inside = self.stencil(self.x[s, p], s)
        if inside:
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                dpos = (ti.Vector([i, j, k]).cast(FP) - fx) * self.dx[None]
                weight = w[i][0] * w[j][1] * w[k][2]
                self.grid_v_in[b + ti.Vector([i, j, k])] += weight * (mass * self.v[s, p] + affine @ dpos)
                self.grid_m[b + ti.Vector([i, j, k])] += weight * mass

    @ti.func
    def grid_one(self, s, I):
        m = self.grid_m[I]
        if m > 0:
            v_out = self.grid_v_in[I] / (m + self.mass_eps[None]) + self.dt[None] * self.g[None]
            if I[2] + self.win[s][2] <= 0:            # 这个节点在地面上或地面以下：粘住
                v_out = ti.Vector.zero(FP, 3)
            self.grid_v_out[I] = v_out

    @ti.func
    def g2p_one(self, s, p):
        b, fx, w, inside = self.stencil(self.x[s, p], s)
        new_v = ti.Vector.zero(FP, 3)
        new_C = ti.Matrix.zero(FP, 3, 3)
        if inside:
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                dpos = ti.Vector([i, j, k]).cast(FP) - fx
                g_v = self.grid_v_out[b + ti.Vector([i, j, k])]
                weight = w[i][0] * w[j][1] * w[k][2]
                new_v += weight * g_v
                new_C += 4.0 * self.inv_dx[None] * weight * g_v.outer_product(dpos)
        self.v[s + 1, p] = new_v
        self.x[s + 1, p] = self.x[s, p] + self.dt[None] * new_v
        self.C[s + 1, p] = new_C

    @ti.func
    def tracer_one(self, s, q):
        # 示踪点：插值速度时每个节点再乘 φ = m/(m + live_eps) 并归一，免得被物体外缘那圈几乎没质量的节点拖慢
        #（φ 是光滑的，所以损失对参数连续可导）
        b, fx, w, inside = self.stencil(self.xt[s, q], s)
        acc = ti.Vector.zero(FP, 3)
        wsum = 0.0
        if inside:
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                m = self.grid_m[b + ti.Vector([i, j, k])]
                wp = w[i][0] * w[j][1] * w[k][2] * m / (m + self.live_eps[None])
                acc += wp * self.grid_v_out[b + ti.Vector([i, j, k])]
                wsum += wp
        self.xt[s + 1, q] = self.xt[s, q] + self.dt[None] * acc / ti.max(wsum, 1e-9)

    @ti.kernel
    def step(self, s: ti.i32):
        """一个子步：粒子 → 网格、网格更新、网格 → 粒子、示踪点。反传用 step.grad(s)。"""
        for p in range(self.N):
            self.p2g_one(s, p)
        for I in ti.grouped(self.grid_m):
            self.grid_one(s, I)
        for p in range(self.N):
            self.g2p_one(s, p)
        for q in range(self.M):
            self.tracer_one(s, q)

    @ti.kernel
    def step_grid(self, s: ti.i32):
        """只把第 s 个子步的网格量重算出来（反传时用：网格不按子步存）。"""
        for p in range(self.N):
            self.p2g_one(s, p)
        for I in ti.grouped(self.grid_m):
            self.grid_one(s, I)

    # ------------------------------------------------------------------ 和 numpy 之间搬数据
    @ti.kernel
    def _load(self, x: ti.types.ndarray(), v: ti.types.ndarray(), C: ti.types.ndarray(), F: ti.types.ndarray(), xt: ti.types.ndarray()):
        for p in range(self.N):
            for d in ti.static(range(3)):
                self.x[0, p][d] = x[p, d]
                self.v[0, p][d] = v[p, d]
                for e in ti.static(range(3)):
                    self.C[0, p][d, e] = C[p, d, e]
                    self.F[0, p][d, e] = F[p, d, e]
        for q in range(self.M):
            for d in ti.static(range(3)):
                self.xt[0, q][d] = xt[q, d]

    @ti.kernel
    def _read(self, s: ti.i32, x: ti.types.ndarray(), v: ti.types.ndarray(), C: ti.types.ndarray(), F: ti.types.ndarray(), xt: ti.types.ndarray()):
        for p in range(self.N):
            for d in ti.static(range(3)):
                x[p, d] = self.x[s, p][d]
                v[p, d] = self.v[s, p][d]
                for e in ti.static(range(3)):
                    C[p, d, e] = self.C[s, p][d, e]
                    F[p, d, e] = self.F[s, p][d, e]
        for q in range(self.M):
            for d in ti.static(range(3)):
                xt[q, d] = self.xt[s, q][d]

    @ti.kernel
    def _set_grad(self, s: ti.i32, n: ti.i32, x: ti.types.ndarray(), v: ti.types.ndarray(), C: ti.types.ndarray(), F: ti.types.ndarray(), xt: ti.types.ndarray()):
        for t, p in ti.ndrange(n + 1, self.N):              # 先把这一帧用到的槽位的梯度清零
            self.x.grad[t, p] = ti.Vector.zero(FP, 3)
            self.v.grad[t, p] = ti.Vector.zero(FP, 3)
            self.C.grad[t, p] = ti.Matrix.zero(FP, 3, 3)
            self.F.grad[t, p] = ti.Matrix.zero(FP, 3, 3)
        for t, q in ti.ndrange(n + 1, self.M):
            self.xt.grad[t, q] = ti.Vector.zero(FP, 3)
        for p in range(self.N):
            for d in ti.static(range(3)):
                self.x.grad[s, p][d] = x[p, d]
                self.v.grad[s, p][d] = v[p, d]
                for e in ti.static(range(3)):
                    self.C.grad[s, p][d, e] = C[p, d, e]
                    self.F.grad[s, p][d, e] = F[p, d, e]
        for q in range(self.M):
            for d in ti.static(range(3)):
                self.xt.grad[s, q][d] = xt[q, d]

    @ti.kernel
    def _read_grad(self, s: ti.i32, x: ti.types.ndarray(), v: ti.types.ndarray(), C: ti.types.ndarray(), F: ti.types.ndarray(), xt: ti.types.ndarray()):
        for p in range(self.N):
            for d in ti.static(range(3)):
                x[p, d] = self.x.grad[s, p][d]
                v[p, d] = self.v.grad[s, p][d]
                for e in ti.static(range(3)):
                    C[p, d, e] = self.C.grad[s, p][d, e]
                    F[p, d, e] = self.F.grad[s, p][d, e]
        for q in range(self.M):
            for d in ti.static(range(3)):
                xt[q, d] = self.xt.grad[s, q][d]

    def _state(self, s, grad=False):
        a = [np.zeros((self.N, 3), NP_FP), np.zeros((self.N, 3), NP_FP), np.zeros((self.N, 3, 3), NP_FP), np.zeros((self.N, 3, 3), NP_FP), np.zeros((self.M, 3), NP_FP)]
        (self._read_grad if grad else self._read)(s, *a)
        return a

    @staticmethod
    def _cast(arrs):
        return [np.ascontiguousarray(a, NP_FP) for a in arrs]

    # ------------------------------------------------------------------ 一帧
    def _frame_forward(self, n_sub, check=True):
        pre = self.pre_par if self.par_pre else self.pre
        for s in range(n_sub):
            pre(s, 1 if check else 0)
            self.step(s)

    def _frame_backward(self, n_sub):
        for s in reversed(range(n_sub)):
            self.clear_grid()
            self.step_grid(s)
            self.step.grad(s)

    # ------------------------------------------------------------------ 对外
    def set_scene(self, vol, E, nu, dx, mass_eps_rel=MASS_EPS_REL):
        self.vol.from_numpy(np.asarray(vol, NP_FP))
        self.E[None], self.nu[None] = float(E), float(nu)
        self.dx[None], self.inv_dx[None] = float(dx), 1.0 / float(dx)
        self.mass_eps[None] = mass_eps_rel * 1000.0 * float(dx) ** 3
        self.live_eps[None] = 1e-2 * float(self.rho[None]) * float(dx) ** 3

    def _chunks(self, n_sub):
        q, r = divmod(int(n_sub), self.chunk)
        return [self.chunk] * q + ([r] if r else [])

    def rollout(self, x0, v0, xt0, n_frames, n_sub, keep=True):
        """从初始粒子位置 x0（N,3）、整体初速度 v0（3,）和示踪点 xt0（M,3）仿 n_frames 帧（第 0 帧 = 初始状态）。
        返回 (粒子轨迹 (n_frames,N,3)，示踪点轨迹 (n_frames,M,3)，info)。info：ok、hmin（每帧里粒子离地面的最小高度 − CONTACT_REACH·dx，< 0 就是碰到了）。"""
        assert n_sub <= self.max_sub
        self.n_sub, self.cl = int(n_sub), self._chunks(n_sub)
        self.dt[None] = 1.0 / self.fps / n_sub
        x0 = np.asarray(x0, float); xt0 = np.asarray(xt0, float).reshape(-1, 3)
        if len(xt0) == 0:
            xt0 = x0[:1].copy()
        st = self._cast([x0, np.tile(np.asarray(v0, float), (self.N, 1)), np.zeros((self.N, 3, 3)), np.tile(np.eye(3), (self.N, 1, 1)), xt0])
        dx, z0 = float(self.dx[None]), float(self.origin[None][2])
        X, XT, hmin, ok = [st[0]], [st[4]], [float(st[0][:, 2].min()) - z0 - CONTACT_REACH * dx], True
        self.ckpt = []                                           # 每一段开头的状态（keep=True 时存，反传用）
        for k in range(1, n_frames):
            self.n_bad[None], self.n_out[None], self.hmin[None], self.vmax2[None] = 0, 0, 1e30, 0.0
            for c in self.cl:
                if keep:
                    self.ckpt.append(st)
                self._load(*st)
                self._frame_forward(c)
                st = self._state(c)
            cfl_ok = self.vmax2[None] <= (dx * 0.5 / self.dt[None]) ** 2          # 原代码的速度 CFL 判据（Courant 数 0.5）
            if self.n_bad[None] > 0 or self.n_out[None] > 0 or not cfl_ok or not all(np.isfinite(a).all() for a in st):
                ok = False
                break
            X.append(st[0]); XT.append(st[4]); hmin.append(float(self.hmin[None]) - CONTACT_REACH * dx)
        self.n_frames_done = len(X)
        info = dict(ok=ok, hmin=np.array(hmin), n_bad=int(self.n_bad[None]), n_out=int(self.n_out[None]), n_done=len(X))
        return np.stack(X).astype(float), np.stack(XT).astype(float), info

    def backward(self, gX, gXT):
        """gX (n_frames,N,3)、gXT (n_frames,M,3)：损失对每一帧粒子 / 示踪点位置的梯度。
        返回 dict(gx0, gv0（逐粒子）, gxt0, gvol, gE, gnu)。要先跑过 rollout(keep=True)。"""
        n_frames, nc = self.n_frames_done, len(self.cl)
        assert len(gX) == n_frames and len(gXT) == n_frames and len(self.ckpt) == (n_frames - 1) * nc
        self.vol.grad.fill(0.0)
        self.E.grad[None], self.nu.grad[None] = 0.0, 0.0
        carry = self._cast([np.zeros((self.N, 3)), np.zeros((self.N, 3)), np.zeros((self.N, 3, 3)), np.zeros((self.N, 3, 3)), np.zeros((self.M, 3))])
        for j in reversed(range(len(self.ckpt))):              # 一段一段往回走
            k, ci = divmod(j, nc)
            c = self.cl[ci]
            self._load(*self.ckpt[j])
            self._frame_forward(c, check=False)
            if ci == nc - 1:                                   # 这一段的末尾正好是第 k+1 帧：加上损失对这一帧位置的梯度
                carry[0] = carry[0] + np.asarray(gX[k + 1], NP_FP)
                carry[4] = carry[4] + np.asarray(gXT[k + 1], NP_FP).reshape(self.M, 3)
            self._set_grad(c, c, *self._cast(carry))
            self._frame_backward(c)
            carry = self._state(0, grad=True)
        return dict(gx0=carry[0].astype(float) + gX[0], gv0=carry[1].astype(float), gxt0=carry[4].astype(float) + np.asarray(gXT[0]).reshape(self.M, 3),
                    gvol=self.vol.grad.to_numpy().astype(float), gE=float(self.E.grad[None]), gnu=float(self.nu.grad[None]))
