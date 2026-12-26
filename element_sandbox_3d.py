"""
3D 元素沙盒（Element Sandbox 3D）

一个体素版的"落沙"元胞自动机：沙、水、火、油、酸、植物、石头、熔岩、冰、木头……
每种元素只遵循几条简单规则（密度决定沉浮、相邻元素发生反应），组合起来却会
出现很多意想不到的连锁效果：油上起火、火把水烧成蒸汽、蒸汽升到顶部凝结降雨、
植物喝水疯长、熔岩流进湖里变成石头……

物理与渲染都以整块数组运算完成：优先使用 CuPy（GPU），不可用时回退 NumPy（CPU）。

运行：
    python element_sandbox_3d.py
    python element_sandbox_3d.py --size 128 64 128 --pixel 3
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pygame



def enable_hidpi() -> float:
    """声明 DPI 感知，避免 Windows 把低分辨率画面位图拉伸放大（高缩放比下会很糊）。返回系统缩放倍数。"""
    import sys

    if sys.platform != "win32":
        return 1.0
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
        try:
            dpi = ctypes.windll.user32.GetDpiForSystem()
        except Exception:
            hdc = ctypes.windll.user32.GetDC(0)
            dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)  # LOGPIXELSX
            ctypes.windll.user32.ReleaseDC(0, hdc)
        return max(1.0, dpi / 96.0)
    except Exception:
        return 1.0


def _add_nvidia_dlls() -> None:
    """pip 装的 nvidia-*-cu11 轮子（NVRTC / cuRAND / cudart）把 DLL 放在 site-packages/nvidia/*/bin，
    不在 PATH 上；这里注册一下，这样不装完整 CUDA Toolkit 也能在 GPU 上编译内核。"""
    import glob
    import os
    import sys

    roots = {sys.prefix, os.path.dirname(os.path.dirname(np.__file__))}
    for root in roots:
        for d in glob.glob(os.path.join(root, "**", "nvidia", "*", "bin"), recursive=True):
            try:
                os.add_dll_directory(d)
            except (AttributeError, OSError):
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


_add_nvidia_dlls()

try:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "CUDA path could not be detected"：用的是 pip 版运行库，无需 CUDA_PATH
        import cupy as cp

    # CuPy 在运行时用 NVRTC 编译逐元素内核；没装 CUDA Toolkit 时只有缓存里现成的内核能用，
    # 新内核（例如位运算）会在第一次 step 时崩溃。这里先确认 NVRTC 能加载，并真正编译一个新内核。
    cp.cuda.nvrtc.getVersion()
    _probe = cp.arange(8, dtype=cp.uint32)
    ((_probe << 3) | (_probe & 0x7) ^ cp.uint32(0x5A)).sum().item()
    del _probe
    xp = cp
    GPU = True
except Exception:  # CuPy 不可用或没有 CUDA 设备
    cp = None
    xp = np
    GPU = False

_rng = np.random.default_rng()


def use_cpu() -> None:
    global xp, GPU
    xp = np
    GPU = False


def rand(shape) -> "xp.ndarray":
    if GPU:
        return cp.random.random(shape, dtype=cp.float32)
    return _rng.random(shape, dtype=np.float32)


def to_host(a):
    return cp.asnumpy(a) if GPU else a


# --------------------------------------------------------------------------------------
# 元素定义
# --------------------------------------------------------------------------------------
EMPTY, SAND, WATER, FIRE, OIL, ACID, PLANT, STONE, LAVA, ICE, WOOD, SMOKE, STEAM, GLASS = range(14)
NMAT = 14
ERASER = 255

K_EMPTY, K_POWDER, K_LIQUID, K_GAS, K_STATIC = range(5)

# name, color, kind, density, 下落概率, 斜向滑落概率, 水平流动概率, 颜色抖动
MATERIALS = {
    EMPTY: ("空气", (0, 0, 0), K_EMPTY, 0.0, 1.0, 1.0, 1.0, 0.0),
    SAND: ("沙", (226, 192, 118), K_POWDER, 5.0, 1.0, 0.65, 0.0, 0.22),
    WATER: ("水", (48, 118, 228), K_LIQUID, 2.0, 1.0, 1.0, 1.0, 0.08),
    FIRE: ("火", (255, 140, 40), K_GAS, -0.5, 0.35, 0.3, 0.25, 0.2),
    OIL: ("油", (118, 84, 34), K_LIQUID, 1.0, 0.9, 0.9, 0.75, 0.12),
    ACID: ("酸", (128, 240, 60), K_LIQUID, 2.4, 1.0, 1.0, 0.9, 0.12),
    PLANT: ("植物", (58, 172, 72), K_STATIC, 9.0, 0.0, 0.0, 0.0, 0.32),
    STONE: ("石头", (126, 126, 136), K_STATIC, 9.0, 0.0, 0.0, 0.0, 0.18),
    LAVA: ("熔岩", (255, 92, 22), K_LIQUID, 3.0, 0.6, 0.5, 0.18, 0.2),
    ICE: ("冰", (176, 226, 250), K_STATIC, 9.0, 0.0, 0.0, 0.0, 0.08),
    WOOD: ("木头", (132, 86, 46), K_STATIC, 9.0, 0.0, 0.0, 0.0, 0.22),
    SMOKE: ("烟", (72, 72, 80), K_GAS, -1.0, 0.6, 0.5, 0.6, 0.15),
    STEAM: ("蒸汽", (214, 224, 236), K_GAS, -1.2, 0.8, 0.6, 0.7, 0.08),
    GLASS: ("玻璃", (192, 236, 242), K_STATIC, 9.0, 0.0, 0.0, 0.0, 0.05),
}

# 可燃物：点燃概率、燃烧火焰寿命范围
IGNITE = {OIL: (0.35, 30, 60), PLANT: (0.12, 18, 36), WOOD: (0.02, 70, 130)}
# 酸能溶解的物质及概率（玻璃不怕酸）
ACID_EAT = {SAND: 0.06, PLANT: 0.2, STONE: 0.015, WOOD: 0.08, ICE: 0.1}

TOOLBAR = [
    (SAND, "1", pygame.K_1),
    (WATER, "2", pygame.K_2),
    (FIRE, "3", pygame.K_3),
    (OIL, "4", pygame.K_4),
    (ACID, "5", pygame.K_5),
    (PLANT, "6", pygame.K_6),
    (STONE, "7", pygame.K_7),
    (LAVA, "8", pygame.K_8),
    (ICE, "9", pygame.K_9),
    (WOOD, "0", pygame.K_0),
    (ERASER, "E", pygame.K_e),
]

REACTION_TIPS = [
    "火 + 油 / 植物 / 木头 → 燃烧蔓延",
    "火 + 水 → 蒸汽，蒸汽升顶后凝结成雨",
    "水 + 植物 → 植物吸水生长",
    "熔岩 + 水 → 石头 + 蒸汽",
    "熔岩 + 沙 → 玻璃",
    "酸会溶解大多数物质（玻璃除外）",
    "冰会冻结周围的水，遇热融化",
    "油比水轻会浮起，沙会沉入水底",
]

SCENES = ["花园", "火山", "空白"]


def _table(fn, dtype) -> np.ndarray:
    return np.array([fn(m) for m in range(NMAT)], dtype=dtype)


class Tables:
    """把材质属性做成查找表（放在 xp 上，用于整块数组运算）。"""

    def __init__(self) -> None:
        M = MATERIALS
        kind = _table(lambda m: M[m][2], np.int32)
        self.np_kind = kind
        self.DENS = xp.asarray(_table(lambda m: M[m][3], np.float32))
        self.MOVE_P = xp.asarray(_table(lambda m: M[m][4], np.float32))
        self.DIAG_P = xp.asarray(_table(lambda m: M[m][5], np.float32))
        self.FLOW_P = xp.asarray(_table(lambda m: M[m][6], np.float32))
        self.MOVABLE = xp.asarray(kind != K_STATIC)
        self.FLUID = xp.asarray((kind == K_LIQUID) | (kind == K_GAS))
        self.GAS = xp.asarray(kind == K_GAS)
        self.IGNITE_P = xp.asarray(_table(lambda m: IGNITE.get(m, (0, 0, 0))[0], np.float32))
        self.FIRE_LO = xp.asarray(_table(lambda m: IGNITE.get(m, (0, 25, 0))[1], np.float32))
        self.FIRE_HI = xp.asarray(_table(lambda m: IGNITE.get(m, (0, 0, 55))[2], np.float32))
        self.ACID_P = xp.asarray(_table(lambda m: ACID_EAT.get(m, 0.0), np.float32))
        self.GASLIFE = xp.asarray(_table(lambda m: m in (FIRE, SMOKE, STEAM), bool))
        opaque = _table(lambda m: m not in (EMPTY, FIRE, SMOKE, STEAM), bool)
        self.OPAQUE = xp.asarray(opaque)
        self.SPARSE = xp.asarray(_table(lambda m: m in (SMOKE, STEAM), bool))
        self.EMISSIVE = xp.asarray(_table(lambda m: m in (FIRE, LAVA), bool))
        self.BASE = xp.asarray(np.array([M[m][1] for m in range(NMAT)], dtype=np.float32))
        self.VARAMP = xp.asarray(_table(lambda m: M[m][7], np.float32))
        self.np_pickable = _table(lambda m: M[m][2] not in (K_EMPTY, K_GAS), bool)


def nb_any(m):
    """6 邻域内是否存在 True。"""
    o = xp.zeros_like(m)
    o[1:] |= m[:-1]
    o[:-1] |= m[1:]
    o[:, 1:] |= m[:, :-1]
    o[:, :-1] |= m[:, 1:]
    o[:, :, 1:] |= m[:, :, :-1]
    o[:, :, :-1] |= m[:, :, 1:]
    return o


def nb_count(m):
    """6 邻域内 True 的个数（越界视为空）。"""
    m8 = m.astype(xp.uint8)
    c = xp.zeros_like(m8)
    c[1:] += m8[:-1]
    c[:-1] += m8[1:]
    c[:, 1:] += m8[:, :-1]
    c[:, :-1] += m8[:, 1:]
    c[:, :, 1:] += m8[:, :, :-1]
    c[:, :, :-1] += m8[:, :, 1:]
    return c


def _shift(d: int, n: int) -> tuple[slice, slice]:
    if d > 0:
        return slice(0, n - 1), slice(1, n)
    if d < 0:
        return slice(1, n), slice(0, n - 1)
    return slice(None), slice(None)


DIRS8 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def _bits(mats) -> int:
    v = 0
    for m in mats:
        v |= 1 << m
    return v


# --------------------------------------------------------------------------------------
# GPU 快速路径：把运动与反应规则融合成几个 CUDA 内核（每个体素一个线程、原地成对交换），
# 规则与下方 NumPy 版完全一致，但不再产生大量临时数组，速度快一个数量级以上。
# --------------------------------------------------------------------------------------
def _cuda_source() -> str:
    M = MATERIALS

    def carr(name, ctype, vals):
        body = ", ".join(f"{float(v):.6f}f" if ctype == "float" else str(int(v)) for v in vals)
        return f"__constant__ {ctype} {name}[{NMAT}] = {{{body}}};"

    kind = [M[m][2] for m in range(NMAT)]
    consts = "\n".join(
        [
            carr("DENS", "float", [M[m][3] for m in range(NMAT)]),
            carr("MOVE_P", "float", [M[m][4] for m in range(NMAT)]),
            carr("DIAG_P", "float", [M[m][5] for m in range(NMAT)]),
            carr("FLOW_P", "float", [M[m][6] for m in range(NMAT)]),
            carr("MOVABLE", "int", [k != K_STATIC for k in kind]),
            carr("FLUID", "int", [k in (K_LIQUID, K_GAS) for k in kind]),
            carr("IGNITE_P", "float", [IGNITE.get(m, (0, 0, 0))[0] for m in range(NMAT)]),
            carr("FIRE_LO", "float", [IGNITE.get(m, (0, 25, 0))[1] for m in range(NMAT)]),
            carr("FIRE_HI", "float", [IGNITE.get(m, (0, 0, 55))[2] for m in range(NMAT)]),
            carr("ACID_P", "float", [ACID_EAT.get(m, 0.0) for m in range(NMAT)]),
            carr("GASLIFE", "int", [m in (FIRE, SMOKE, STEAM) for m in range(NMAT)]),
        ]
    )
    defs = "\n".join(
        f"#define {n} {v}"
        for n, v in [
            ("EMPTY", EMPTY), ("SAND", SAND), ("WATER", WATER), ("FIRE", FIRE), ("ACID", ACID),
            ("PLANT", PLANT), ("STONE", STONE), ("LAVA", LAVA), ("ICE", ICE), ("SMOKE", SMOKE),
            ("STEAM", STEAM), ("GLASS", GLASS),
            ("MASK_DISSOLV", _bits(ACID_EAT)), ("MASK_FLAM", _bits(IGNITE)),
        ]
    )
    return defs + "\n" + consts + r"""
__device__ __forceinline__ unsigned int hash32(unsigned int x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
__device__ __forceinline__ float rnd(unsigned int i, unsigned int seed) {
    return (float)(hash32(i * 0x9E3779B9u ^ seed) >> 8) * (1.0f / 16777216.0f);
}

// 一轮成对交换：A 格 = 线程所在格（沿 axis 的坐标奇偶 = par），B 格 = A + (ox, oy, oz)。
// mode 0 = 竖直沉浮，1 = 斜向滑落，2 = 水平流动。各对互不重叠，所以可以原地交换。
extern "C" __global__ void move_pass(unsigned int* S, int X, int Y, int Z,
                                     int ox, int oy, int oz, int axis, int par, int mode,
                                     unsigned int seed) {
    int n = X * Y * Z;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int z = i % Z, y = (i / Z) % Y, x = i / (Y * Z);
    int c = axis == 0 ? x : (axis == 1 ? y : z);
    if ((c - par) & 1) return;
    int bx = x + ox, by = y + oy, bz = z + oz;
    if (bx < 0 || bx >= X || by < 0 || by >= Y || bz < 0 || bz >= Z) return;
    int j = (bx * Y + by) * Z + bz;
    unsigned int a = S[i], b = S[j];
    unsigned int ta = a & 0xFFu, tb = b & 0xFFu;
    if ((ta | tb) == 0u) return;
    float p;
    if (mode < 2) {
        if (!(MOVABLE[ta] && MOVABLE[tb] && DENS[ta] > DENS[tb])) return;
        unsigned int act = ta == 0u ? tb : ta;
        p = mode == 0 ? MOVE_P[act] : DIAG_P[act];
        if (ta != 0u && tb != 0u) p *= 0.4f;  // 在液体里沉浮更慢
    } else {
        bool ea = ta == 0u, eb = tb == 0u;
        if (!((ea && FLUID[tb]) || (eb && FLUID[ta]))) return;
        p = FLOW_P[ea ? tb : ta];
    }
    if (rnd((unsigned int)i, seed) < p) { S[i] = b; S[j] = a; }
}

#define PUT(cond, typ, lo, hi) if (cond) { nT = (typ); nL = (int)((lo) + R2 * ((hi) - (lo))); }

extern "C" __global__ void react(const unsigned int* __restrict__ S, unsigned int* __restrict__ O,
                                 int X, int Y, int Z, unsigned int seed) {
    int n = X * Y * Z;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int s = S[i];
    int T = (int)(s & 0xFFu);
    if (T == EMPTY) { O[i] = s; return; }
    int z = i % Z, y = (i / Z) % Y, x = i / (Y * Z);
    int sx = Y * Z;
    unsigned int nb = 0u;  // 6 邻域里出现过的材质（按位）
    if (x > 0) nb |= 1u << (S[i - sx] & 0x1Fu);
    if (x < X - 1) nb |= 1u << (S[i + sx] & 0x1Fu);
    if (y > 0) nb |= 1u << (S[i - Z] & 0x1Fu);
    if (y < Y - 1) nb |= 1u << (S[i + Z] & 0x1Fu);
    if (z > 0) nb |= 1u << (S[i - 1] & 0x1Fu);
    if (z < Z - 1) nb |= 1u << (S[i + 1] & 0x1Fu);
    bool n_lava = nb & (1u << LAVA), n_hot = nb & ((1u << FIRE) | (1u << LAVA));
    bool n_water = nb & (1u << WATER), n_acid = nb & (1u << ACID), n_plant = nb & (1u << PLANT);
    bool n_ice = nb & (1u << ICE), n_steam = nb & (1u << STEAM);
    bool n_dissolv = nb & MASK_DISSOLV, n_flam = nb & MASK_FLAM;
    bool dissolv = (MASK_DISSOLV >> T) & 1, flam = (MASK_FLAM >> T) & 1;
    float R = rnd((unsigned int)i, seed), R2 = rnd((unsigned int)i, seed ^ 0x68bc21ebu);
    int L = (int)((s >> 8) & 0xFFu);
    bool gl = GASLIFE[T];
    int nL = gl ? max(L - ((T == FIRE && !n_flam) ? 2 : 1), 0) : L;
    int nT = T;
    bool expired = gl && nL == 0;
    bool fe = expired && T == FIRE;
    PUT(fe, EMPTY, 0.f, 0.f);
    PUT(fe && R < 0.3f, SMOKE, 40.f, 90.f);
    PUT(expired && T == SMOKE, EMPTY, 0.f, 0.f);
    bool se = expired && T == STEAM;
    PUT(se, EMPTY, 0.f, 0.f);
    PUT(se && R < 0.45f, WATER, 0.f, 0.f);
    PUT(T == WATER && n_plant && R < 0.012f, PLANT, 0.f, 0.f);
    PUT(T == WATER && n_ice && R < 0.002f, ICE, 0.f, 0.f);
    PUT(T == WATER && n_hot && R < (n_lava ? 0.3f : 0.1f), STEAM, 90.f, 200.f);
    PUT(flam && n_hot && R < IGNITE_P[T], FIRE, FIRE_LO[T], FIRE_HI[T]);
    PUT(T == FIRE && n_water && R < 0.5f, STEAM, 60.f, 120.f);
    PUT(T == LAVA && n_water && R < 0.2f, STONE, 0.f, 0.f);
    PUT(T == ICE && ((n_hot && R < 0.15f) || (n_steam && R < 0.03f)), WATER, 0.f, 0.f);
    PUT(T == SAND && n_lava && R < 0.01f, GLASS, 0.f, 0.f);
    bool eaten = dissolv && n_acid && R < ACID_P[T];
    PUT(eaten, EMPTY, 0.f, 0.f);
    PUT(eaten && R2 < 0.15f, SMOKE, 20.f, 40.f);
    PUT(T == ACID && n_dissolv && R < 0.12f, EMPTY, 0.f, 0.f);
    O[i] = (unsigned int)nT | ((unsigned int)min(max(nL, 0), 255) << 8) | (s & 0xFF0000u);
}
"""


_KERNELS = None


def gpu_kernels():
    global _KERNELS
    if _KERNELS is None:
        mod = cp.RawModule(code=_cuda_source(), options=("-std=c++11",))
        _KERNELS = (mod.get_function("move_pass"), mod.get_function("react"))
    return _KERNELS


# --------------------------------------------------------------------------------------
# 世界：每个体素打包成 uint32 = 类型(8bit) | 寿命(8bit)<<8 | 颜色抖动(8bit)<<16
_COUNT_SRC = r"""
extern "C" __global__ void vcount(const unsigned int* __restrict__ s, unsigned long long n, unsigned long long* out) {
    unsigned int c = 0;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x)
        c += (s[i] & 0xFFu) != 0u;
    for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(0xffffffffu, c, o);
    __shared__ unsigned int sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = c;
    __syncthreads();
    if (threadIdx.x < 32) {
        c = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0u;
        for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(0xffffffffu, c, o);
        if (threadIdx.x == 0) atomicAdd(out, (unsigned long long)c);
    }
}
"""


# --------------------------------------------------------------------------------------
class World:
    def __init__(self, shape: tuple[int, int, int]) -> None:
        self.shape = shape
        self.tb = Tables()
        self.S = xp.zeros(shape, dtype=xp.uint32)
        self._host = None
        if GPU:
            self._move, self._react_k = gpu_kernels()
            self._S2 = cp.empty_like(self.S)
            n = int(np.prod(shape))
            # 锁页内存：GPU → CPU 拷贝更快，渲染器可直接把它写进 OpenGL 纹理（不再多拷一次）
            self._pinned = cp.cuda.alloc_pinned_memory(n * 4)
            self._host = np.frombuffer(self._pinned, np.uint32, n).reshape(shape)
            # 自写归约（warp shuffle + 每块一次 atomicAdd）：比 ReductionKernel 快一个数量级以上
            self._count_k = cp.RawKernel(_COUNT_SRC, "vcount")
            self._count_out = cp.zeros(1, cp.uint64)

    def load(self, host_arr: np.ndarray) -> None:
        self.S = xp.asarray(np.ascontiguousarray(host_arr, dtype=np.uint32))

    def host(self) -> np.ndarray:
        """当前状态的 CPU 端连续数组（GPU 模式下写入复用的锁页缓冲区）。"""
        if not GPU:
            return np.ascontiguousarray(self.S)
        self.S.get(out=self._host)
        return self._host

    def _step_gpu(self) -> None:
        X, Y, Z = self.shape
        n = X * Y * Z
        grid, block = ((n + 255) // 256,), (256,)
        S = self.S
        seeds = _rng.integers(1, 2**32 - 1, size=12, dtype=np.uint64)
        I = np.int32
        k = 0

        def mv(ox, oy, oz, axis, par, mode):
            nonlocal k
            self._move(grid, block, (S, I(X), I(Y), I(Z), I(ox), I(oy), I(oz), I(axis), I(par), I(mode), np.uint32(seeds[k])))
            k += 1

        q0 = int(_rng.integers(2))
        for q in (q0, 1 - q0):  # 竖直：A 在上（y 奇偶 = q+1），B 在正下方
            mv(0, -1, 0, 1, q + 1, 0)
        for _ in range(2):  # 斜向滑落
            dx, dz = DIRS8[int(_rng.integers(8))]
            mv(dx, -1, dz, 1, int(_rng.integers(2)) + 1, 1)
        for _ in range(3):  # 水平流动
            q = int(_rng.integers(2))
            if _rng.integers(2):
                mv(1, 0, 0, 0, q, 2)
            else:
                mv(0, 0, 1, 2, q, 2)
        self._react_k(grid, block, (S, self._S2, I(X), I(Y), I(Z), np.uint32(seeds[k])))
        self.S, self._S2 = self._S2, S

    # ---------- 运动：相邻成对交换，奇偶分组保证每个体素每轮只参与一次 ----------
    def _pass_fall(self, sa, sb, diag: bool) -> None:
        tb = self.tb
        S = self.S
        A = S[sa]  # 上方
        B = S[sb]  # 下方
        ta = A & 0xFF
        tbt = B & 0xFF
        m = tb.MOVABLE[ta] & tb.MOVABLE[tbt] & (tb.DENS[ta] > tb.DENS[tbt])
        act = xp.where(ta == 0, tbt, ta)
        p = (tb.DIAG_P if diag else tb.MOVE_P)[act]
        p = xp.where((ta == 0) | (tbt == 0), p, p * 0.4)  # 在液体里沉浮更慢
        m &= rand(A.shape) < p
        nA = xp.where(m, B, A)
        nB = xp.where(m, A, B)
        S[sa] = nA
        S[sb] = nB

    def _pass_flow(self, sa, sb) -> None:
        tb = self.tb
        S = self.S
        A = S[sa]
        B = S[sb]
        ta = A & 0xFF
        tbt = B & 0xFF
        ea = ta == 0
        eb = tbt == 0
        m = (ea & tb.FLUID[tbt]) | (eb & tb.FLUID[ta])
        act = xp.where(ea, tbt, ta)
        m &= rand(A.shape) < tb.FLOW_P[act]
        nA = xp.where(m, B, A)
        nB = xp.where(m, A, B)
        S[sa] = nA
        S[sb] = nB

    def step(self) -> None:
        if GPU:
            self._step_gpu()
            return
        X, Y, Z = self.shape
        all_ = slice(None)
        q0 = int(_rng.integers(2))
        for q in (q0, 1 - q0):  # 竖直：下沉 / 上浮
            self._pass_fall((all_, slice(q + 1, Y, 2), all_), (all_, slice(q, Y - 1, 2), all_), False)
        for _ in range(2):  # 斜向滑落（沙堆成锥形、液体铺开）
            dx, dz = DIRS8[int(_rng.integers(8))]
            q = int(_rng.integers(2))
            xa, xb = _shift(dx, X)
            za, zb = _shift(dz, Z)
            self._pass_fall((xa, slice(q + 1, Y, 2), za), (xb, slice(q, Y - 1, 2), zb), True)
        for _ in range(3):  # 水平流动（液体、气体）
            q = int(_rng.integers(2))
            if _rng.integers(2):
                a, b = slice(q, X - 1, 2), slice(q + 1, X, 2)
                self._pass_flow((a, all_, all_), (b, all_, all_))
            else:
                a, b = slice(q, Z - 1, 2), slice(q + 1, Z, 2)
                self._pass_flow((all_, all_, a), (all_, all_, b))
        self._react()

    # ---------- 反应：只看 6 邻域，概率触发 ----------
    def _react(self) -> None:
        tb = self.tb
        S = self.S
        T = (S & 0xFF).astype(xp.uint8)
        L = ((S >> 8) & 0xFF).astype(xp.int16)
        V = S & 0xFF0000
        R = rand(T.shape)
        R2 = rand(T.shape)

        is_fire = T == FIRE
        is_water = T == WATER
        is_lava = T == LAVA
        # 一次邻域 OR 得到"周围出现过哪些材质"的位掩码，代替逐个材质做邻域查询
        nb = nb_any(xp.left_shift(xp.uint16(1), T.astype(xp.uint16)))

        def has(*mats):
            return (nb & xp.uint16(_bits(mats))) != 0

        n_hot = has(FIRE, LAVA)
        n_lava = has(LAVA)
        n_water = has(WATER)
        n_acid = has(ACID)
        n_plant = has(PLANT)
        n_ice = has(ICE)
        n_steam = has(STEAM)
        dissolv = tb.ACID_P[T] > 0
        n_dissolv = has(*ACID_EAT)
        flam = tb.IGNITE_P[T] > 0
        n_flam = has(*IGNITE)

        # 寿命衰减：火（离开燃料烧得更快）、烟、蒸汽
        gl = tb.GASLIFE[T]
        dec = xp.where(is_fire & ~n_flam, 2, 1).astype(xp.int16)
        nL = xp.where(gl, xp.maximum(L - dec, 0), L)
        nT = T.astype(xp.int16)

        def put(mask, typ, lo=0.0, hi=0.0):
            nonlocal nT, nL
            nT = xp.where(mask, typ, nT)
            nL = xp.where(mask, (lo + R2 * (hi - lo)).astype(xp.int16), nL)

        expired = gl & (nL == 0)
        fe = expired & is_fire
        put(fe, EMPTY)
        put(fe & (R < 0.3), SMOKE, 40, 90)  # 火灭后冒烟
        put(expired & (T == SMOKE), EMPTY)
        se = expired & (T == STEAM)
        put(se, EMPTY)
        put(se & (R < 0.45), WATER)  # 蒸汽凝结成雨

        put(is_water & n_plant & (R < 0.012), PLANT)  # 植物吸水生长
        put(is_water & n_ice & (R < 0.002), ICE)  # 冰冻结周围的水
        put(is_water & n_hot & (R < xp.where(n_lava, 0.3, 0.1)), STEAM, 90, 200)  # 受热蒸发
        put(flam & n_hot & (R < tb.IGNITE_P[T]), FIRE, tb.FIRE_LO[T], tb.FIRE_HI[T])  # 点燃
        put(is_fire & n_water & (R < 0.5), STEAM, 60, 120)  # 水浇灭火
        put(is_lava & n_water & (R < 0.2), STONE)  # 熔岩遇水凝固
        put((T == ICE) & ((n_hot & (R < 0.15)) | (n_steam & (R < 0.03))), WATER)  # 冰融化
        put((T == SAND) & n_lava & (R < 0.01), GLASS)  # 沙被熔成玻璃
        eaten = dissolv & n_acid & (R < tb.ACID_P[T])
        put(eaten, EMPTY)
        put(eaten & (R2 < 0.15), SMOKE, 20, 40)  # 溶解时冒烟
        put((T == ACID) & n_dissolv & (R < 0.12), EMPTY)  # 酸被消耗

        self.S = nT.astype(xp.uint32) | (xp.clip(nL, 0, 255).astype(xp.uint32) << 8) | V

    # ---------- 交互 ----------
    def paint(self, center, r: int, mat: int, density: float) -> None:
        X, Y, Z = self.shape
        cx, cy, cz = center
        x0, x1 = max(0, cx - r), min(X, cx + r + 1)
        y0, y1 = max(0, cy - r), min(Y, cy + r + 1)
        z0, z1 = max(0, cz - r), min(Z, cz + r + 1)
        if x0 >= x1 or y0 >= y1 or z0 >= z1:
            return
        sub = self.S[x0:x1, y0:y1, z0:z1]
        ax = (xp.arange(x0, x1) - cx)[:, None, None]
        ay = (xp.arange(y0, y1) - cy)[None, :, None]
        az = (xp.arange(z0, z1) - cz)[None, None, :]
        inside = (ax * ax + ay * ay + az * az) <= (r * r + 0.3)
        t = sub & 0xFF
        if mat == ERASER:
            m = inside & (t != 0)
            new = xp.zeros_like(sub)
        else:
            m = inside & ((t == 0) | self.tb.GAS[t]) & (rand(sub.shape) < density)
            life = (25 + rand(sub.shape) * 30).astype(xp.uint32) if mat == FIRE else xp.uint32(0)
            var = (rand(sub.shape) * 255).astype(xp.uint32)
            new = (var << 16) | (life << 8) | mat
        self.S[x0:x1, y0:y1, z0:z1] = xp.where(m, new, sub)

    def types_at(self, cells: np.ndarray) -> np.ndarray:
        ci = xp.asarray(cells)
        vals = self.S[ci[:, 0], ci[:, 1], ci[:, 2]] & 0xFF
        return to_host(vals).astype(np.int32)

    def count(self) -> int:
        if GPU:
            n = self.S.size
            self._count_out.fill(0)
            self._count_k((min(1024, (n + 255) // 256),), (256,), (self.S, cp.uint64(n), self._count_out))
            return int(self._count_out.get()[0])
        return int(xp.count_nonzero(self.S & 0xFF))


# --------------------------------------------------------------------------------------
# 场景
# --------------------------------------------------------------------------------------
def build_scene(name: str, shape: tuple[int, int, int]) -> np.ndarray:
    X, Y, Z = shape
    T = np.zeros(shape, np.uint8)
    L = np.zeros(shape, np.uint8)
    xs = np.arange(X, dtype=np.float32)[:, None]
    zs = np.arange(Z, dtype=np.float32)[None, :]
    yy = np.arange(Y)[None, :, None]

    def fx(v):
        return int(v * X)

    def fz(v):
        return int(v * Z)

    def fill_height(h, mat, base=0, only_empty=True):
        m = (yy >= base) & (yy < np.asarray(h)[:, None, :])
        if only_empty:
            m &= T == EMPTY
        T[m] = mat

    def box(x0, x1, y0, y1, z0, z1, mat, only_empty=False):
        x0, x1 = max(0, x0), min(X, x1)
        y0, y1 = max(0, y0), min(Y, y1)
        z0, z1 = max(0, z0), min(Z, z1)
        if x0 >= x1 or y0 >= y1 or z0 >= z1:
            return
        sub = T[x0:x1, y0:y1, z0:z1]
        if only_empty:
            sub[sub == EMPTY] = mat
        else:
            sub[...] = mat

    def basin(x0, x1, z0, z1, y0, y1, mat, th=2, bottom=False):
        box(x0, x1, y0, y1, z0, z1, mat)
        box(x0 + th, x1 - th, y0 + (1 if bottom else 0), y1, z0 + th, z1 - th, EMPTY)

    def sphere(cx, cy, cz, r, mat, only_empty=True):
        x0, x1 = max(0, cx - r), min(X, cx + r + 1)
        y0, y1 = max(0, cy - r), min(Y, cy + r + 1)
        z0, z1 = max(0, cz - r), min(Z, cz + r + 1)
        if x0 >= x1 or y0 >= y1 or z0 >= z1:
            return
        gx, gy, gz = np.ogrid[x0:x1, y0:y1, z0:z1]
        m = (gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2 <= r * r
        sub = T[x0:x1, y0:y1, z0:z1]
        if only_empty:
            m &= sub == EMPTY
        sub[m] = mat

    T[:, :2, :] = STONE  # 地面

    if name == "花园":
        h = 2 + (Y * 0.32) * np.exp(-(((xs - X * 0.26) / (X * 0.2)) ** 2 + ((zs - Z * 0.64) / (Z * 0.26)) ** 2))
        h = h + 1.5 * np.sin(xs * 0.35) * np.cos(zs * 0.27)
        fill_height(h.astype(int), SAND)
        # 水池 + 池角的植物（会把水慢慢"喝"掉）
        px0, px1, pz0, pz1 = fx(0.56), fx(0.94), fz(0.08), fz(0.5)
        basin(px0, px1, pz0, pz1, 2, 12, STONE)
        box(px0 + 2, px1 - 2, 2, 10, pz0 + 2, pz1 - 2, WATER)
        box(px0 + 2, px0 + 6, 2, 15, pz0 + 2, pz0 + 6, PLANT)
        # 水上浮油的池子 + 旁边的木头树
        ox0, ox1, oz0, oz1 = fx(0.56), fx(0.86), fz(0.6), fz(0.92)
        basin(ox0, ox1, oz0, oz1, 2, 11, STONE)
        box(ox0 + 2, ox1 - 2, 2, 5, oz0 + 2, oz1 - 2, WATER)
        box(ox0 + 2, ox1 - 2, 5, 9, oz0 + 2, oz1 - 2, OIL)
        tx, tz = fx(0.48), fz(0.74)
        box(tx - 2, tx + 2, 2, int(Y * 0.5), tz - 2, tz + 2, WOOD)
        sphere(tx, int(Y * 0.5) + 2, tz, 5, PLANT)
        # 石柱上的冰块
        ix, iz = fx(0.32), fz(0.18)
        box(ix - 2, ix + 3, 2, 14, iz - 2, iz + 3, STONE)
        box(ix - 4, ix + 5, 14, 21, iz - 4, iz + 5, ICE)
        # 装着酸的玻璃杯
        gx0, gx1, gz0, gz1 = fx(0.08), fx(0.2), fz(0.1), fz(0.24)
        basin(gx0, gx1, gz0, gz1, 2, 13, GLASS, th=1, bottom=True)
        box(gx0 + 1, gx1 - 1, 3, 10, gz0 + 1, gz1 - 1, ACID)
    elif name == "火山":
        r = np.sqrt((xs - X / 2) ** 2 + (zs - Z / 2) ** 2)
        peak = Y * 0.6
        rim_r = X * 0.08
        h = np.clip(peak - r, 2, None)
        crater = r < rim_r
        rim_h = peak - rim_r
        h = np.where(crater, rim_h - 7, h)
        fill_height(h.astype(int), STONE)
        lava_top = np.where(crater, rim_h + 4, 0)
        fill_height(lava_top.astype(int), LAVA)  # 高出火山口，开局就会溢出
        beach = (r > X * 0.3) & (r < X * 0.36)
        fill_height(np.where(beach, 5, 0), SAND)
        fill_height(np.where(r > X * 0.34, 7, 0), WATER)
        for k in range(14):  # 山坡上的植物
            a = k * 2.399
            rr = X * (0.24 + 0.1 * ((k * 37) % 10) / 10)
            cx, cz = int(X / 2 + rr * math.cos(a)), int(Z / 2 + rr * math.sin(a))
            if 0 <= cx < X and 0 <= cz < Z:
                sphere(cx, int(h[cx, cz]), cz, 2, PLANT)
        for k in range(5):  # 湖边的树
            a = 0.6 + k * 1.25
            rr = X * 0.31
            cx, cz = int(X / 2 + rr * math.cos(a)), int(Z / 2 + rr * math.sin(a))
            if 1 <= cx < X - 1 and 1 <= cz < Z - 1:
                top = int(h[cx, cz]) + 10
                box(cx - 1, cx + 1, int(h[cx, cz]), top, cz - 1, cz + 1, WOOD)
                sphere(cx, top + 1, cz, 3, PLANT)

    var = _rng.integers(0, 256, size=shape, dtype=np.uint32)
    return T.astype(np.uint32) | (L.astype(np.uint32) << 8) | (var << 16)


# --------------------------------------------------------------------------------------
# 相机与渲染（体素点 splat + 深度排序 z-buffer，低分辨率缓冲放大，像素风体素）
# --------------------------------------------------------------------------------------
class Camera:
    def __init__(self, dist: float) -> None:
        self.yaw = 0.75
        self.pitch = 0.55
        self.dist = dist

    def project(self, wx, wy, wz, f, cx, cy, mod=None):
        mod = mod or xp
        cyw, syw = math.cos(self.yaw), math.sin(self.yaw)
        cpt, spt = math.cos(self.pitch), math.sin(self.pitch)
        x1 = cyw * wx - syw * wz
        z1 = syw * wx + cyw * wz
        y2 = cpt * wy + spt * z1
        z2 = -spt * wy + cpt * z1
        zc = z2 + self.dist
        safe = mod.maximum(zc, 0.05)
        return cx + f * x1 / safe, cy - f * y2 / safe, zc

    def cam_to_world(self, v: np.ndarray) -> np.ndarray:
        x1, y2, z2 = v
        cyw, syw = math.cos(self.yaw), math.sin(self.yaw)
        cpt, spt = math.cos(self.pitch), math.sin(self.pitch)
        wy = cpt * y2 - spt * z2
        z1 = spt * y2 + cpt * z2
        return np.array([cyw * x1 + syw * z1, wy, -syw * x1 + cyw * z1])


LIGHT = np.array([-0.45, 0.85, -0.3])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
FOG = np.array([22, 26, 40], dtype=np.float32)


class Renderer:
    def __init__(self, shape, pixel: int, win_size, left_ui: int) -> None:
        self.shape = shape
        self.pixel = max(1, pixel)
        self.left_ui = left_ui
        X, Y, Z = shape
        self.half = np.array([X / 2, Y / 2, Z / 2])
        self.hd = float(np.linalg.norm(self.half))
        self._build_edges()
        self.resize(*win_size)

    def _build_edges(self) -> None:
        X, Y, Z = self.shape
        corners = [(x, y, z) for x in (0, X) for y in (0, Y) for z in (0, Z)]
        pts = []
        for i, a in enumerate(corners):
            for b in corners[i + 1 :]:
                if sum(1 for k in range(3) if a[k] != b[k]) == 1:
                    n = int(max(abs(a[k] - b[k]) for k in range(3)) * 2)
                    t = np.linspace(0, 1, n)[:, None]
                    pts.append(np.array(a) + (np.array(b) - np.array(a)) * t)
        e = np.concatenate(pts).astype(np.float32) - self.half.astype(np.float32)
        self.edge = [xp.asarray(e[:, k]) for k in range(3)]
        self.edge_col = xp.asarray(np.tile(np.array([[96, 120, 160]], np.float32), (len(e), 1)))

    def resize(self, w: int, h: int) -> None:
        self.win = (w, h)
        self.bw = max(160, w // self.pixel)
        self.bh = max(90, h // self.pixel)
        self.f = self.bh * 1.25
        self.cx = (self.bw + self.left_ui / self.pixel) * 0.5
        self.cy = self.bh * 0.54
        self.buf = pygame.Surface((self.bw, self.bh))
        grad = np.zeros((self.bw, self.bh, 3), np.uint8)
        t = np.linspace(0, 1, self.bh)[None, :, None]
        top, bot = np.array([14, 17, 28]), np.array([36, 42, 62])
        grad[:] = (top + (bot - top) * t).astype(np.uint8)
        self.grad = pygame.surfarray.make_surface(grad)

    def to_buffer(self, sx: float, sy: float) -> tuple[float, float]:
        return sx * self.bw / self.win[0], sy * self.bh / self.win[1]

    def to_screen(self, bx: float, by: float) -> tuple[float, float]:
        return bx * self.win[0] / self.bw, by * self.win[1] / self.bh

    def _background(self, cam: Camera) -> np.ndarray:
        surf = self.buf
        surf.blit(self.grad, (0, 0))
        X, Y, Z = self.shape
        hx, hy, hz = self.half
        m = 4.0
        quad = np.array([[-hx - m, -hz - m], [hx + m, -hz - m], [hx + m, hz + m], [-hx - m, hz + m]])
        sx, sy, _ = cam.project(quad[:, 0], np.full(4, -hy), quad[:, 1], self.f, self.cx, self.cy, np)
        pygame.draw.polygon(surf, (28, 32, 46), list(zip(sx, sy)))
        for k in range(0, X + 1, 8):
            a = cam.project(np.array([k - hx] * 2), np.array([-hy] * 2), np.array([-hz, hz]), self.f, self.cx, self.cy, np)
            pygame.draw.line(surf, (40, 46, 64), (a[0][0], a[1][0]), (a[0][1], a[1][1]))
        for k in range(0, Z + 1, 8):
            a = cam.project(np.array([-hx, hx]), np.array([-hy] * 2), np.array([k - hz] * 2), self.f, self.cx, self.cy, np)
            pygame.draw.line(surf, (40, 46, 64), (a[0][0], a[1][0]), (a[0][1], a[1][1]))
        return np.ascontiguousarray(pygame.surfarray.array3d(surf))

    def render(self, world: World, cam: Camera, t: float) -> pygame.Surface:
        tb = world.tb
        X, Y, Z = self.shape
        S = world.S
        T8 = (S & 0xFF).astype(xp.uint8)
        V8 = ((S >> 16) & 0xFF).astype(xp.uint8)
        opq = tb.OPAQUE[T8]
        cnt = nb_count(opq)
        sparse = tb.SPARSE[T8]
        vis = ((T8 != 0) & ~sparse & (cnt < 6)) | (sparse & (V8 < 110))
        ix, iy, iz = xp.nonzero(vis)
        P = int(ix.size)

        if P > 0:
            tv = T8[ix, iy, iz]
            vv = V8[ix, iy, iz].astype(xp.float32)
            lv = ((S[ix, iy, iz] >> 8) & 0xFF).astype(xp.float32)
            Pd = xp.pad(opq.astype(xp.int8), 1)
            a, b, c = ix + 1, iy + 1, iz + 1
            xm, xq = Pd[ix, b, c], Pd[ix + 2, b, c]
            ym, yq = Pd[a, iy, c], Pd[a, iy + 2, c]
            zm, zq = Pd[a, b, iz], Pd[a, b, iz + 2]
            nx = (xm - xq).astype(xp.float32)
            ny = (ym - yq).astype(xp.float32)
            nz = (zm - zq).astype(xp.float32)
            nocc = (xm + xq + ym + yq + zm + zq).astype(xp.float32)
            nlen = xp.sqrt(nx * nx + ny * ny + nz * nz)
            lam = (nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]) / xp.maximum(nlen, 1e-6)
            lam = xp.where(nlen > 0, lam, 0.5)
            shade = (0.38 + 0.62 * xp.clip(lam, 0, 1)) * (1.0 - 0.045 * nocc)
            shade *= 0.9 + 0.15 * (iy.astype(xp.float32) / Y)
            fxx = ix.astype(xp.float32)
            fzz = iz.astype(xp.float32)
            is_lava = tv == LAVA
            flick = 0.82 + 0.18 * xp.sin(t * 2.2 + vv * 0.07 + fxx * 0.21 + fzz * 0.17)
            shade = xp.where(tb.EMISSIVE[tv], xp.where(is_lava, flick, 1.0), shade)
            shimmer = 0.93 + 0.07 * xp.sin(t * 1.7 + vv * 0.05 + fxx * 0.4 - fzz * 0.3)
            shade = xp.where(tv == WATER, shade * shimmer, shade)
            varf = 1.0 + tb.VARAMP[tv] * (vv / 127.5 - 1.0)
            col = tb.BASE[tv] * varf[:, None]
            heat = xp.clip(lv / 45.0, 0, 1)
            fire_col = xp.stack([xp.full_like(heat, 255.0), 60 + 180 * heat, 20 + 100 * heat * heat], axis=1)
            col = xp.where((tv == FIRE)[:, None], fire_col, col)
            col = col * shade[:, None]
            wx = fxx - (X / 2 - 0.5)
            wy = iy.astype(xp.float32) - (Y / 2 - 0.5)
            wz = fzz - (Z / 2 - 0.5)
            wx = xp.concatenate([wx, self.edge[0]])
            wy = xp.concatenate([wy, self.edge[1]])
            wz = xp.concatenate([wz, self.edge[2]])
            col = xp.concatenate([col, self.edge_col])
        else:
            wx, wy, wz = self.edge
            col = self.edge_col
        is_edge = xp.arange(wx.size) >= P

        sx, sy, zc = cam.project(wx, wy, wz, self.f, self.cx, self.cy)
        fog = xp.clip((zc - (cam.dist - self.hd)) / (2 * self.hd), 0, 1) * 0.35
        col = col * (1 - fog[:, None]) + xp.asarray(FOG)[None, :] * fog[:, None]
        col = xp.clip(col, 0, 255).astype(xp.uint8)

        smax = int(min(5, max(1, math.floor(self.f / max(1.0, cam.dist - self.hd)) + 1)))
        s = xp.clip(xp.floor(self.f / xp.maximum(zc, 0.05)) + 1, 1, smax).astype(xp.int32)
        s = xp.where(is_edge, 1, s)
        px0 = xp.floor(sx - s * 0.5).astype(xp.int64)
        py0 = xp.floor(sy - s * 0.5).astype(xp.int64)
        valid = zc > 1.0
        dq = xp.clip(zc * 2048, 0, 2**24 - 1).astype(xp.int64)
        npix = self.bw * self.bh
        keys = []
        for oy in range(smax):
            for ox in range(smax):
                gx = px0 + ox
                gy = py0 + oy
                m = valid & (ox < s) & (oy < s) & (gx >= 0) & (gx < self.bw) & (gy >= 0) & (gy < self.bh)
                pix = xp.where(m, gx * self.bh + gy, npix)
                keys.append((pix << 24) | dq)
        keys = xp.concatenate(keys)
        order = xp.argsort(keys)
        ks = keys[order]
        pix_s = ks >> 24
        first = xp.empty(ks.shape, dtype=bool)
        first[0] = True
        first[1:] = pix_s[1:] != pix_s[:-1]
        first &= pix_s < npix
        sel = order[first] % wx.size
        out_pix = to_host(pix_s[first])
        out_col = to_host(col[sel])

        arr = self._background(cam)
        flat = arr.reshape(-1, 3)
        flat[out_pix] = out_col
        pygame.surfarray.blit_array(self.buf, arr)
        return self.buf

    def pick(self, world: World, cam: Camera, mx: int, my: int):
        """鼠标射线与体素求交：返回 (放置格, 命中格)。"""
        bx, by = self.to_buffer(mx, my)
        d_cam = np.array([(bx - self.cx) / self.f, -(by - self.cy) / self.f, 1.0])
        d = cam.cam_to_world(d_cam)
        d /= np.linalg.norm(d)
        o = cam.cam_to_world(np.array([0.0, 0.0, -cam.dist])) + self.half
        dims = np.array(self.shape, dtype=float)
        dd = np.where(np.abs(d) < 1e-9, 1e-9, d)
        t1 = (0 - o) / dd
        t2 = (dims - o) / dd
        tmin = max(np.minimum(t1, t2).max(), 0.0)
        tmax = np.maximum(t1, t2).min()
        if tmax <= tmin:
            return None, None
        ts = np.arange(tmin + 1e-3, tmax, 0.35)
        if ts.size == 0:
            return None, None
        cells = np.floor(o + d * ts[:, None]).astype(np.int64)
        cells = np.clip(cells, 0, np.array(self.shape) - 1)
        types = world.types_at(cells)
        hit = np.nonzero(world.tb.np_pickable[types])[0]
        if hit.size:
            k = int(hit[0])
            place = cells[k - 1] if k > 0 else cells[k]
            return tuple(int(v) for v in place), tuple(int(v) for v in cells[k])
        return tuple(int(v) for v in cells[-1]), None

    def project_cell(self, cam: Camera, cell) -> tuple[float, float, float]:
        w = np.array(cell, dtype=float) + 0.5 - self.half
        sx, sy, zc = cam.project(w[0], w[1], w[2], self.f, self.cx, self.cy, np)
        px, py = self.to_screen(float(sx), float(sy))
        return px, py, float(zc)


# --------------------------------------------------------------------------------------
# OpenGL 渲染（moderngl）：整个体素网格作为 3D 纹理上传，片元着色器逐像素做 DDA 光线步进。
# 太阳光 + 阴影射线、体素环境光遮蔽、方块描边、半透明水/酸/玻璃（菲涅尔反射 + 吸收）、
# 体积火焰/烟/蒸汽、带阴影的地面网格，最后做泛光（bloom）+ ACES 色调映射。
# --------------------------------------------------------------------------------------
_GL_VS = r"""
#version 330
out vec2 uv;
void main() {
    vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
    uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

_GL_SCENE_FS = r"""
#version 330
uniform usampler3D vol;
uniform ivec3 dims;
uniform vec3 cam_o;
uniform mat3 cam_rot;
uniform vec2 res;
uniform vec2 ctr;
uniform float focal;
uniform vec3 L;
uniform float time;
uniform vec3 base_col[14];
uniform float var_amp[14];
out vec4 frag;

const vec3 SUN = vec3(1.0, 0.9, 0.78) * 1.55;
const vec3 SKY_AMB = vec3(0.30, 0.37, 0.55) * 0.75;
const vec3 GND_AMB = vec3(0.16, 0.14, 0.13) * 0.6;

bool inside(ivec3 c) { return all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, dims)); }
uvec4 fetch(ivec3 c) { return inside(c) ? texelFetch(vol, c.zyx, 0) : uvec4(0u); }
bool isSolid(uint t) { return t == 1u || t == 4u || t == 6u || t == 7u || t == 8u || t == 9u || t == 10u; }
bool isMedium(uint t) { return t == 2u || t == 5u || t == 13u; }
float occ(ivec3 c) { uint t = fetch(c).r; return (isSolid(t) || t == 13u) ? 1.0 : 0.0; }

vec3 fixDir(vec3 d) {
    vec3 s = vec3(greaterThanEqual(d, vec3(0.0))) * 2.0 - 1.0;
    return s * max(abs(d), vec3(1e-5));
}

bool boxHit(vec3 ro, vec3 rd, out float t0, out float t1, out vec3 n0) {
    vec3 inv = 1.0 / rd;
    vec3 a = -ro * inv;
    vec3 b = (vec3(dims) - ro) * inv;
    vec3 lo = min(a, b);
    vec3 hi = max(a, b);
    t0 = max(max(lo.x, lo.y), lo.z);
    t1 = min(min(hi.x, hi.y), hi.z);
    if (t0 == lo.x) n0 = vec3(-sign(rd.x), 0.0, 0.0);
    else if (t0 == lo.y) n0 = vec3(0.0, -sign(rd.y), 0.0);
    else n0 = vec3(0.0, 0.0, -sign(rd.z));
    t0 = max(t0, 0.0);
    return t1 > t0;
}

float shadowRay(vec3 ro, vec3 rd) {
    float t0, t1; vec3 n0;
    if (!boxHit(ro, rd, t0, t1, n0)) return 1.0;
    vec3 p = ro + rd * (t0 + 1e-3);
    ivec3 c = ivec3(floor(p));
    ivec3 st = ivec3(sign(rd));
    vec3 tD = abs(1.0 / rd);
    vec3 tM = (vec3(c) + max(vec3(st), 0.0) - ro) / rd;
    float tr = 1.0;
    for (int i = 0; i < 1200; i++) {
        if (!inside(c)) break;
        uint t = texelFetch(vol, c.zyx, 0).r;
        if (isSolid(t)) return 0.0;
        if (isMedium(t)) tr *= (t == 13u) ? 0.92 : 0.8;
        else if (t == 11u) tr *= 0.88;
        else if (t == 12u) tr *= 0.93;
        if (tr < 0.03) return 0.0;
        if (tM.x < tM.y) { if (tM.x < tM.z) { c.x += st.x; tM.x += tD.x; } else { c.z += st.z; tM.z += tD.z; } }
        else { if (tM.y < tM.z) { c.y += st.y; tM.y += tD.y; } else { c.z += st.z; tM.z += tD.z; } }
    }
    return tr;
}

vec3 skyCol(vec3 d) {
    float h = clamp(d.y, 0.0, 1.0);
    vec3 c = mix(vec3(0.045, 0.055, 0.09), vec3(0.006, 0.008, 0.018), pow(h, 0.6));
    c += vec3(1.0, 0.8, 0.55) * pow(max(dot(d, L), 0.0), 64.0) * 0.3;
    return c;
}

vec3 floorCol(vec3 ro, vec3 rd, float tf) {
    vec3 fp = ro + rd * tf;
    vec2 D = vec2(dims.xz);
    bool inBox = fp.x >= 0.0 && fp.x <= D.x && fp.z >= 0.0 && fp.z <= D.y;
    vec3 base = inBox ? vec3(0.05, 0.055, 0.075) : vec3(0.022, 0.026, 0.04);
    float pw = tf / focal * 1.2;
    vec2 g = abs(fract(fp.xz / 8.0 + 0.5) - 0.5) * 8.0;
    base *= 1.0 + 0.9 * (1.0 - smoothstep(0.0, pw + 0.05, min(g.x, g.y)));
    vec2 dd = max(-fp.xz, fp.xz - D);
    float sd = length(max(dd, 0.0)) + min(max(dd.x, dd.y), 0.0);
    base = mix(base, vec3(0.16, 0.22, 0.34), 0.8 * (1.0 - smoothstep(0.0, pw + 0.08, abs(sd))));
    float sh = shadowRay(fp + vec3(0.0, 0.01, 0.0), L);
    vec3 col = base * (SKY_AMB + SUN * L.y * sh * 0.9);
    return mix(col, skyCol(normalize(vec3(rd.x, 0.0, rd.z))), 1.0 - exp(-tf * 0.005));
}

void faceBasis(vec3 n, vec3 lp, out ivec3 u, out ivec3 w, out vec2 q) {
    if (abs(n.x) > 0.5) { u = ivec3(0, 1, 0); w = ivec3(0, 0, 1); q = lp.yz; }
    else if (abs(n.y) > 0.5) { u = ivec3(1, 0, 0); w = ivec3(0, 0, 1); q = lp.xz; }
    else { u = ivec3(1, 0, 0); w = ivec3(0, 1, 0); q = lp.xy; }
    q = clamp(q, 0.0, 1.0);
}

float vao(float s1, float s2, float c) { return (s1 + s2 > 1.5) ? 0.0 : 3.0 - (s1 + s2 + c); }

vec3 shadeSolid(uvec4 v, ivec3 c, vec3 n, vec3 p, vec3 rd) {
    uint t = v.r;
    float var = float(v.b) / 127.5 - 1.0;
    vec3 base = base_col[int(t)] * (1.0 + var_amp[int(t)] * var);
    if (t == 8u) {  // 熔岩：自发光 + 暗色硬壳
        float fl = 0.5 + 0.5 * sin(time * 2.2 + float(v.b) * 0.07 + float(c.x) * 0.21 + float(c.z) * 0.17);
        float crust = smoothstep(0.6, 1.0, float(v.b) / 255.0);
        return mix(base * (2.2 + 2.0 * fl), base * 0.35, crust * 0.6);
    }
    ivec3 u, w; vec2 q;
    faceBasis(n, p - vec3(c), u, w, q);
    ivec3 f = c + ivec3(n);
    float su0 = occ(f - u), su1 = occ(f + u), sw0 = occ(f - w), sw1 = occ(f + w);
    float a00 = vao(su0, sw0, occ(f - u - w));
    float a10 = vao(su1, sw0, occ(f + u - w));
    float a01 = vao(su0, sw1, occ(f - u + w));
    float a11 = vao(su1, sw1, occ(f + u + w));
    float ao = 0.25 + 0.75 * mix(mix(a00, a10, q.x), mix(a01, a11, q.x), q.y) / 3.0;
    float e = 1.0;
    const float EW = 0.06;
    if (occ(c - u) < 0.5) e = min(e, smoothstep(0.0, EW, q.x));
    if (occ(c + u) < 0.5) e = min(e, smoothstep(0.0, EW, 1.0 - q.x));
    if (occ(c - w) < 0.5) e = min(e, smoothstep(0.0, EW, q.y));
    if (occ(c + w) < 0.5) e = min(e, smoothstep(0.0, EW, 1.0 - q.y));
    float ndl = dot(n, L);
    float sh = ndl > 0.0 ? shadowRay(p + n * 0.01, L) : 0.0;
    vec3 amb = mix(GND_AMB, SKY_AMB, n.y * 0.5 + 0.5);
    vec3 col = base * (amb * ao + SUN * max(ndl, 0.0) * sh * (0.55 + 0.45 * ao));
    if (t == 9u || t == 4u) {  // 冰、油带高光
        vec3 hv = normalize(L - rd);
        col += SUN * pow(max(dot(n, hv), 0.0), t == 9u ? 40.0 : 90.0) * (t == 9u ? 0.35 : 0.6) * sh;
    }
    return col * mix(0.7, 1.0, e);
}

void main() {
    vec2 px = vec2(gl_FragCoord.x, res.y - gl_FragCoord.y);
    vec3 rd = fixDir(normalize(cam_rot * vec3((px.x - ctr.x) / focal, -(px.y - ctr.y) / focal, 1.0)));
    vec3 ro = cam_o;
    vec3 acc = vec3(0.0);
    vec3 trans = vec3(1.0);
    float t0, t1; vec3 n;
    if (boxHit(ro, rd, t0, t1, n)) {
        ivec3 c = clamp(ivec3(floor(ro + rd * (t0 + 1e-4))), ivec3(0), dims - 1);
        ivec3 st = ivec3(sign(rd));
        vec3 tD = abs(1.0 / rd);
        vec3 tM = (vec3(c) + max(vec3(st), 0.0) - ro) / rd;
        float t = t0;
        uint prev = 0u;
        vec3 medL = vec3(0.0);
        for (int i = 0; i < 1400; i++) {
            if (!inside(c)) break;
            uvec4 v = texelFetch(vol, c.zyx, 0);
            uint m = v.r;
            float tn = min(tM.x, min(tM.y, tM.z));
            float seg = max(tn - t, 0.0);
            if (m != 0u) {
                vec3 p = ro + rd * t;
                if (isSolid(m)) {
                    acc += trans * shadeSolid(v, c, n, p, rd);
                    trans = vec3(0.0);
                    break;
                } else if (isMedium(m)) {
                    vec3 mc = base_col[int(m)];
                    if (prev != m) {  // 进入介质表面：菲涅尔反射 + 太阳高光
                        vec3 nn = n;
                        if (n.y > 0.5 && m != 13u) {
                            nn = normalize(n + vec3(sin(p.x * 1.7 + time * 1.6) + sin(p.z * 2.3 - time * 1.1), 0.0,
                                                    cos(p.z * 1.9 + time * 1.3) + cos(p.x * 1.3 - time * 1.7)) * 0.05);
                        }
                        float F0 = (m == 13u) ? 0.06 : 0.025;
                        float F = F0 + (1.0 - F0) * pow(1.0 - max(dot(-rd, nn), 0.0), 5.0);
                        float sh = shadowRay(p + n * 0.01, L);
                        vec3 hv = normalize(L - rd);
                        acc += trans * (F * skyCol(reflect(rd, nn)) * 1.5 + SUN * pow(max(dot(nn, hv), 0.0), 160.0) * 1.2 * sh);
                        trans *= 1.0 - F;
                        medL = SKY_AMB * 0.8 + SUN * max(L.y, 0.0) * (0.35 + 0.65 * sh) * 0.5;
                    }
                    float k = (m == 13u) ? 0.05 : ((m == 5u) ? 0.3 : 0.2);
                    float a = 1.0 - exp(-k * seg);
                    acc += trans * a * mc * medL;
                    vec3 tint = mc / max(max(mc.r, mc.g), max(mc.b, 1e-3));
                    trans *= (1.0 - a) * mix(vec3(1.0), tint, min(seg, 1.0) * 0.12);
                } else if (m == 3u) {  // 火焰：体积自发光
                    float heat = clamp(float(v.g) / 45.0, 0.0, 1.0);
                    vec3 fc = vec3(1.0, 0.22 + 0.6 * heat, 0.04 + 0.35 * heat * heat) * (2.5 + 4.0 * heat);
                    float a = 1.0 - exp(-1.4 * seg);
                    acc += trans * fc * a;
                    trans *= 1.0 - a * 0.45;
                } else {  // 烟 / 蒸汽
                    float dens = 0.3 + 0.7 * step(float(v.b), 120.0);
                    vec3 gc = (m == 11u) ? vec3(0.035, 0.035, 0.04) + SKY_AMB * 0.05
                                         : vec3(0.55, 0.6, 0.68) * (SKY_AMB + SUN * 0.25);
                    float a = 1.0 - exp(-((m == 11u) ? 0.55 : 0.3) * dens * seg);
                    acc += trans * gc * a;
                    trans *= 1.0 - a;
                }
            }
            prev = m;
            if (max(trans.r, max(trans.g, trans.b)) < 0.01) break;
            t = tn;
            if (tM.x < tM.y) {
                if (tM.x < tM.z) { c.x += st.x; tM.x += tD.x; n = vec3(-float(st.x), 0.0, 0.0); }
                else { c.z += st.z; tM.z += tD.z; n = vec3(0.0, 0.0, -float(st.z)); }
            } else {
                if (tM.y < tM.z) { c.y += st.y; tM.y += tD.y; n = vec3(0.0, -float(st.y), 0.0); }
                else { c.z += st.z; tM.z += tD.z; n = vec3(0.0, 0.0, -float(st.z)); }
            }
        }
    }
    vec3 bg = rd.y < 0.0 ? floorCol(ro, rd, -ro.y / rd.y) : skyCol(rd);
    frag = vec4(acc + trans * bg, 1.0);
}
"""

_GL_BRIGHT_FS = r"""
#version 330
uniform sampler2D src;
in vec2 uv;
out vec4 o;
void main() {
    vec3 c = texture(src, uv).rgb;
    float l = max(c.r, max(c.g, c.b));
    o = vec4(c * max(l - 0.9, 0.0) / max(l, 1e-4), 1.0);
}
"""

_GL_BLUR_FS = r"""
#version 330
uniform sampler2D src;
uniform vec2 dir;
in vec2 uv;
out vec4 o;
void main() {
    const float W[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 c = texture(src, uv).rgb * W[0];
    for (int i = 1; i < 5; i++) {
        c += texture(src, uv + dir * float(i)).rgb * W[i];
        c += texture(src, uv - dir * float(i)).rgb * W[i];
    }
    o = vec4(c, 1.0);
}
"""

_GL_COMPOSITE_FS = r"""
#version 330
uniform sampler2D src;
uniform sampler2D bloom;
uniform sampler2D ui;
in vec2 uv;
out vec4 o;
vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
void main() {
    vec3 c = texture(src, uv).rgb + texture(bloom, uv).rgb * 0.9;
    c = pow(aces(c * 1.1), vec3(1.0 / 2.2));
    vec2 q = uv - 0.5;
    c *= 1.0 - dot(q, q) * 0.35;
    vec4 u = texture(ui, uv);   // pygame SRCALPHA 叠加后的结果等价于预乘 alpha
    o = vec4(c * (1.0 - u.a) + u.rgb, 1.0);
}
"""


class GLRenderer(Renderer):
    """与 Renderer 接口兼容（pick / project_cell / to_screen），但用 OpenGL 光线步进出图。"""

    def __init__(self, ctx, shape, win_size, left_ui: int, render_scale: float = 0.0) -> None:
        import moderngl

        self.mgl = moderngl
        self.render_scale = float(render_scale)
        self.ctx = ctx
        progs = {
            "scene": _GL_SCENE_FS,
            "bright": _GL_BRIGHT_FS,
            "blur": _GL_BLUR_FS,
            "comp": _GL_COMPOSITE_FS,
        }
        self.progs = {k: ctx.program(vertex_shader=_GL_VS, fragment_shader=fs) for k, fs in progs.items()}
        self.vaos = {k: ctx.vertex_array(p, []) for k, p in self.progs.items()}
        X, Y, Z = shape
        # S[x, y, z] 是 C 顺序（z 变化最快），所以纹理尺寸取 (Z, Y, X)，着色器里用 c.zyx 取值
        self.vol = ctx.texture3d((Z, Y, X), 4, dtype="u1")
        self.vol.filter = (moderngl.NEAREST, moderngl.NEAREST)
        lin = lambda c: (np.asarray(c, np.float32) / 255.0) ** 2.2
        sp = self.progs["scene"]
        base = np.array([lin(MATERIALS[m][1]) for m in range(NMAT)], np.float32)
        amp = np.array([MATERIALS[m][7] for m in range(NMAT)], np.float32)
        for name, arr in (("base_col", base), ("var_amp", amp)):
            u = sp.get(name, None)
            if u is not None:
                u.write(arr.tobytes())
        self._set(sp, "dims", (X, Y, Z))
        self._set(sp, "L", tuple(float(v) for v in LIGHT))
        self._targets = []
        super().__init__(shape, 1, win_size, left_ui)

    @staticmethod
    def _set(prog, name, value) -> None:
        u = prog.get(name, None)
        if u is not None:
            u.value = value

    def resize(self, w: int, h: int) -> None:
        w, h = max(64, int(w)), max(64, int(h))
        self.win = (w, h)
        self.bw, self.bh = w, h
        self.f = h * 1.25
        self.cx = (w + self.left_ui) * 0.5
        self.cy = h * 0.46
        for obj in self._targets:
            obj.release()
        ctx, mgl = self.ctx, self.mgl
        # 3D 场景按 rs 倍分辨率光线步进（自动：最多约 2560×1440 像素，超过则等比降低），UI 始终原生像素
        rs = self.render_scale if self.render_scale > 0 else min(1.0, math.sqrt(2560 * 1440 / (w * h)))
        rs = max(0.25, min(2.0, rs))
        sw, sh = max(16, int(w * rs)), max(16, int(h * rs))
        self.scene_size = (sw, sh)
        self.rs = sw / w
        hw, hh = max(1, sw // 2), max(1, sh // 2)
        self.half_size = (hw, hh)
        self.t_scene = ctx.texture((sw, sh), 4, dtype="f2")
        self.t_a = ctx.texture((hw, hh), 4, dtype="f2")
        self.t_b = ctx.texture((hw, hh), 4, dtype="f2")
        self.t_ui = ctx.texture((w, h), 4)
        for tex in (self.t_scene, self.t_a, self.t_b, self.t_ui):
            tex.filter = (mgl.LINEAR, mgl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
        self.f_scene = ctx.framebuffer([self.t_scene])
        self.f_a = ctx.framebuffer([self.t_a])
        self.f_b = ctx.framebuffer([self.t_b])
        self._targets = [self.f_scene, self.f_a, self.f_b, self.t_scene, self.t_a, self.t_b, self.t_ui]

    def render(self, world, cam, t):  # 软件路径接口，GL 模式不用
        return None

    def draw(self, world, cam, t: float, overlay: pygame.Surface, target=None) -> None:
        ctx = self.ctx
        w, h = self.win
        hw, hh = self.half_size
        ctx.disable(self.mgl.BLEND | self.mgl.DEPTH_TEST)

        sw, sh = self.scene_size
        rs = self.rs
        self.f_scene.use()
        ctx.viewport = (0, 0, sw, sh)
        if world is None:
            ctx.clear(0.0, 0.0, 0.0, 1.0)
        else:
            self.vol.write(world.host())
            rot = np.stack([cam.cam_to_world(e) for e in np.eye(3)], axis=1).astype(np.float32)
            o = cam.cam_to_world(np.array([0.0, 0.0, -cam.dist])) + self.half
            p = self.progs["scene"]
            p["cam_rot"].write(rot.tobytes(order="F"))
            self._set(p, "cam_o", tuple(float(v) for v in o))
            self._set(p, "res", (float(sw), float(sh)))
            self._set(p, "ctr", (float(self.cx * rs), float(self.cy * sh / h)))
            self._set(p, "focal", float(self.f * rs))
            self._set(p, "time", float(t))
            self._set(p, "vol", 0)
            self.vol.use(0)
            self.vaos["scene"].render(vertices=3)

        # 泛光：提取高亮 → 半分辨率两轮可分离高斯模糊
        self.f_a.use()
        ctx.viewport = (0, 0, hw, hh)
        self.t_scene.use(0)
        self._set(self.progs["bright"], "src", 0)
        self.vaos["bright"].render(vertices=3)
        bp = self.progs["blur"]
        self._set(bp, "src", 0)
        for k in (1.0, 2.5):
            self.f_b.use()
            ctx.viewport = (0, 0, hw, hh)
            self.t_a.use(0)
            self._set(bp, "dir", (k / hw, 0.0))
            self.vaos["blur"].render(vertices=3)
            self.f_a.use()
            ctx.viewport = (0, 0, hw, hh)
            self.t_b.use(0)
            self._set(bp, "dir", (0.0, k / hh))
            self.vaos["blur"].render(vertices=3)

        (target or ctx.screen).use()
        ctx.viewport = (0, 0, w, h)
        self.t_ui.write(pygame.image.tobytes(overlay, "RGBA", True))
        cp_ = self.progs["comp"]
        self.t_scene.use(0)
        self.t_a.use(1)
        self.t_ui.use(2)
        self._set(cp_, "src", 0)
        self._set(cp_, "bloom", 1)
        self._set(cp_, "ui", 2)
        self.vaos["comp"].render(vertices=3)


# --------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------
def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    for name in ("microsoftyaheiui", "microsoftyahei", "simhei", "dengxian", "notosanscjksc", "wenquanyimicrohei", "pingfangsc"):
        path = pygame.font.match_font(name, bold=bold)
        if path:
            try:
                return pygame.font.Font(path, size)
            except Exception:
                continue
    return pygame.font.SysFont(None, size, bold=bold)


UI = 1.0  # 界面缩放（= 系统 DPI 缩放），main() 里设置
PANEL_W = 168


def ui(v: float) -> int:
    return max(1, int(round(v * UI)))


def toolbar_rects() -> list[pygame.Rect]:
    return [pygame.Rect(ui(12), ui(64 + i * 38), PANEL_W - ui(24), ui(34)) for i in range(len(TOOLBAR))]


def draw_panel(screen, font, small, selected: int) -> None:
    h = ui(64 + len(TOOLBAR) * 38 + 8)
    panel = pygame.Surface((PANEL_W, h), pygame.SRCALPHA)
    panel.fill((12, 16, 28, 190))
    screen.blit(panel, (0, 0))
    screen.blit(font.render("元素", True, (235, 240, 255)), (ui(16), ui(18)))
    screen.blit(small.render("数字键 / 点击选择", True, (140, 155, 185)), (ui(64), ui(24)))
    for rect, (mat, key, _) in zip(toolbar_rects(), TOOLBAR):
        sel = mat == selected
        pygame.draw.rect(screen, (52, 64, 96) if sel else (26, 32, 50), rect, border_radius=ui(7))
        if sel:
            pygame.draw.rect(screen, (150, 190, 255), rect, ui(2), border_radius=ui(7))
        sw = pygame.Rect(rect.x + ui(8), rect.y + ui(7), ui(20), ui(20))
        if mat == ERASER:
            pygame.draw.rect(screen, (230, 230, 235), sw, border_radius=ui(4))
            pygame.draw.line(screen, (220, 60, 60), sw.topleft, sw.bottomright, ui(3))
            name = "橡皮"
        else:
            pygame.draw.rect(screen, MATERIALS[mat][1], sw, border_radius=ui(4))
            name = MATERIALS[mat][0]
        nm = font.render(name, True, (235, 240, 255))
        screen.blit(nm, (rect.x + ui(38), rect.centery - nm.get_height() // 2))
        k = small.render(key, True, (150, 165, 200))
        screen.blit(k, (rect.right - k.get_width() - ui(10), rect.centery - k.get_height() // 2))


def draw_loading(canvas, font, msg: str, show) -> None:
    canvas.fill((14, 17, 28, 255))
    surf = font.render(msg, True, (220, 230, 255))
    canvas.blit(surf, surf.get_rect(center=(canvas.get_width() // 2, canvas.get_height() // 2)))
    show()
    pygame.event.pump()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FluidVibe 3D 元素沙盒")
    p.add_argument("--size", type=int, nargs=3, metavar=("X", "Y", "Z"), default=None, help="体素网格尺寸（默认 GPU 256 128 256 / CPU 80 48 80）")
    p.add_argument("--pixel", type=int, default=3, help="像素放大倍数，越大越快越复古（默认 3）")
    p.add_argument("--steps", type=int, default=None, help="每帧模拟步数（默认 GPU 2 / CPU 1）")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--cpu", action="store_true", help="强制使用 CPU（NumPy）")
    p.add_argument("--soft", action="store_true", help="不用 OpenGL，改用旧的像素点软件渲染")
    p.add_argument("--render-scale", type=float, default=0.0, help="3D 画面渲染分辨率倍数（0 = 自动，1 = 原生像素）")
    p.add_argument("--no-hidpi", action="store_true", help="不做高 DPI 适配（由系统拉伸放大）")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cpu:
        use_cpu()
    shape = tuple(args.size) if args.size else ((256, 128, 256) if GPU else (80, 48, 80))
    steps = args.steps if args.steps else (2 if GPU else 1)

    global UI, PANEL_W
    UI = 1.0 if args.no_hidpi else enable_hidpi()
    PANEL_W = ui(168)

    pygame.init()
    # --width/--height 是逻辑尺寸（与系统缩放无关），这里换算成真实像素
    size = (int(args.width * UI), int(args.height * UI))
    try:
        dw, dh = pygame.display.get_desktop_sizes()[0]
        k = min(1.0, dw * 0.94 / size[0], dh * 0.88 / size[1])
        size = (int(size[0] * k), int(size[1] * k))
    except Exception:
        pass
    ctx = None
    renderer = None
    if not args.soft:
        try:
            import moderngl

            pygame.display.set_mode(size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
            ctx = moderngl.create_context()
            renderer = GLRenderer(ctx, shape, size, PANEL_W, args.render_scale)
        except Exception as exc:  # 没装 moderngl / 显卡不支持 OpenGL 3.3 / 着色器编译失败
            print(f"OpenGL 渲染不可用，改用软件渲染：{exc}")
            ctx = None
    if ctx is None:
        screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        renderer = Renderer(shape, max(1, round(args.pixel * UI)), size, PANEL_W)
        canvas = screen
    else:
        screen = None
        canvas = pygame.Surface(size, pygame.SRCALPHA)
    pygame.display.set_caption("FluidVibe · 3D 元素沙盒")
    font = load_font(ui(17))
    small = load_font(ui(13))
    big = load_font(ui(22))
    clock = pygame.time.Clock()

    def show(world_=None, cam_=None, t_=0.0) -> None:
        if ctx is not None:
            renderer.draw(world_, cam_, t_, canvas)
        pygame.display.flip()

    draw_loading(canvas, big, "正在初始化 CUDA 内核（首次运行可能需要几十秒）……" if GPU else "正在初始化（CPU 模式）……", show)

    world = World(shape)
    scene_idx = 0
    world.load(build_scene(SCENES[scene_idx], shape))
    cam = Camera(dist=renderer.hd * 2.1)
    world.step()
    if ctx is None:
        renderer.render(world, cam, 0.0)

    selected = SAND
    brush = max(3, shape[0] // 28)
    pour = False
    paused = False
    show_help = True
    painting = False
    orbiting = False
    frame = 0
    voxel_count = world.count()
    t0 = time.perf_counter()
    running = True

    while running:
        clock.tick(60)
        t = time.perf_counter() - t0
        frame += 1
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.VIDEORESIZE:
                if ctx is None:
                    screen = pygame.display.set_mode((e.w, e.h), pygame.RESIZABLE)
                    canvas = screen
                renderer.resize(e.w, e.h)
                if ctx is not None:
                    canvas = pygame.Surface(renderer.win, pygame.SRCALPHA)
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    world.load(build_scene(SCENES[scene_idx], shape))
                elif e.key == pygame.K_n:
                    scene_idx = (scene_idx + 1) % len(SCENES)
                    world.load(build_scene(SCENES[scene_idx], shape))
                elif e.key == pygame.K_c:
                    scene_idx = SCENES.index("空白")
                    world.load(build_scene("空白", shape))
                elif e.key == pygame.K_t:
                    pour = not pour
                elif e.key == pygame.K_h:
                    show_help = not show_help
                elif e.key == pygame.K_LEFTBRACKET:
                    brush = max(1, brush - 1)
                elif e.key == pygame.K_RIGHTBRACKET:
                    brush = min(48, brush + 1)
                elif e.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    steps = max(1, steps - 1)
                elif e.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    steps = min(6, steps + 1)
                else:
                    for mat, _, key in TOOLBAR:
                        if e.key == key:
                            selected = mat
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    hit_ui = False
                    for rect, (mat, _, _) in zip(toolbar_rects(), TOOLBAR):
                        if rect.collidepoint(e.pos):
                            selected = mat
                            hit_ui = True
                    if not hit_ui and e.pos[0] > PANEL_W:
                        painting = True
                elif e.button in (2, 3):
                    orbiting = True
            elif e.type == pygame.MOUSEBUTTONUP:
                if e.button == 1:
                    painting = False
                elif e.button in (2, 3):
                    orbiting = False
            elif e.type == pygame.MOUSEMOTION and orbiting:
                cam.yaw += e.rel[0] * 0.008
                cam.pitch = min(1.45, max(0.08, cam.pitch + e.rel[1] * 0.006))
            elif e.type == pygame.MOUSEWHEEL:
                cam.dist = min(renderer.hd * 5.0, max(renderer.hd + 8, cam.dist * (0.9 if e.y > 0 else 1.1)))

        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            cam.yaw -= 0.03
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            cam.yaw += 0.03
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            cam.pitch = min(1.45, cam.pitch + 0.02)
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            cam.pitch = max(0.08, cam.pitch - 0.02)

        mx, my = pygame.mouse.get_pos()
        place, hit = (None, None)
        if mx > PANEL_W:
            place, hit = renderer.pick(world, cam, mx, my)

        if painting and place is not None:
            static = selected != ERASER and MATERIALS[selected][2] == K_STATIC
            if selected == ERASER:
                if hit is not None:
                    world.paint(hit, brush, ERASER, 1.0)
            elif not static or frame % 3 == 0:
                center = place
                if pour and not static:
                    center = (place[0], shape[1] - 1 - brush, place[2])
                density = {K_POWDER: 0.55, K_LIQUID: 0.55, K_GAS: 0.45}.get(MATERIALS[selected][2], 1.0)
                if selected == PLANT:
                    density = 0.65
                world.paint(center, brush, selected, density)

        if not paused:
            for _ in range(steps):
                world.step()

        if ctx is None:
            buf = renderer.render(world, cam, t)
            pygame.transform.scale(buf, screen.get_size(), screen)
        else:
            canvas.fill((0, 0, 0, 0))

        # 笔刷指示
        if place is not None:
            target = hit if selected == ERASER else place
            if target is not None:
                if pour and selected != ERASER and MATERIALS[selected][2] != K_STATIC:
                    top = (target[0], shape[1] - 1 - brush, target[2])
                    tx, ty, tz = renderer.project_cell(cam, top)
                    bx_, by_, _ = renderer.project_cell(cam, target)
                    pygame.draw.line(canvas, (200, 210, 230), (tx, ty), (bx_, by_), ui(1))
                    target = top
                px, py, zc = renderer.project_cell(cam, target)
                rad = max(3, int(brush * renderer.f / max(zc, 1.0) * renderer.win[1] / renderer.bh))
                color = (240, 90, 90) if selected == ERASER else MATERIALS[selected][1]
                pygame.draw.circle(canvas, color, (int(px), int(py)), rad, ui(2))

        draw_panel(canvas, font, small, selected)

        if frame % 30 == 0:
            voxel_count = world.count()
        name = "橡皮" if selected == ERASER else MATERIALS[selected][0]
        # 右上角信息卡：深色半透明底 + 标签/数值两列，任何背景下都清晰可读
        hud_rows = [
            ("FPS", f"{clock.get_fps():.0f}", (140, 235, 160) if clock.get_fps() >= 40 else (255, 200, 110)),
            ("设备", "GPU (CuPy)" if GPU else "CPU (NumPy)", (235, 242, 255)),
            ("网格", f"{shape[0]} × {shape[1]} × {shape[2]}", (235, 242, 255)),
            ("体素", f"{voxel_count:,}", (235, 242, 255)),
            ("场景", SCENES[scene_idx], (235, 242, 255)),
            ("当前", name, MATERIALS[selected][1] if selected != ERASER else (240, 110, 110)),
            ("笔刷", f"{brush}", (235, 242, 255)),
            ("速度", f"×{steps}", (235, 242, 255)),
            ("放置", "高空倾倒" if pour else "贴面放置", (235, 242, 255)),
        ]
        if paused:
            hud_rows.append(("状态", "已暂停", (255, 200, 110)))
        lab = [small.render(k, True, (150, 165, 195)) for k, _, _ in hud_rows]
        val = [font.render(v, True, c) for _, v, c in hud_rows]
        lw = max(s.get_width() for s in lab)
        vw = max(s.get_width() for s in val)
        row_h = ui(22)
        card_w = lw + vw + ui(40)
        card_h = len(hud_rows) * row_h + ui(16)
        cx0 = canvas.get_width() - card_w - ui(12)
        card = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
        pygame.draw.rect(card, (10, 13, 24, 215), card.get_rect(), border_radius=ui(10))
        pygame.draw.rect(card, (90, 110, 160, 140), card.get_rect(), ui(1), border_radius=ui(10))
        for i, (ls, vs) in enumerate(zip(lab, val)):
            y = ui(8) + i * row_h
            card.blit(ls, (ui(14), y + (row_h - ls.get_height()) // 2))
            card.blit(vs, (card_w - ui(14) - vs.get_width(), y + (row_h - vs.get_height()) // 2))
        canvas.blit(card, (cx0, ui(12)))

        if show_help:
            tips = [small.render(tip, True, (205, 215, 235)) for tip in REACTION_TIPS]
            title_s = font.render("反应规则（H 隐藏）", True, (255, 214, 140))
            tips_h = len(tips) * ui(20) + ui(34)
            tips_w = max([title_s.get_width()] + [s_.get_width() for s_ in tips]) + ui(24)
            y0 = canvas.get_height() - tips_h - ui(40)
            box_ = pygame.Surface((tips_w, tips_h), pygame.SRCALPHA)
            box_.fill((12, 16, 28, 170))
            canvas.blit(box_, (ui(12), y0))
            canvas.blit(title_s, (ui(22), y0 + ui(6)))
            for i, s_ in enumerate(tips):
                canvas.blit(s_, (ui(22), y0 + ui(32) + i * ui(20)))

        help_line = "左键 放置 · 右键/中键拖动 旋转 · 滚轮 缩放 · WASD/方向键 转视角 · [ ] 笔刷 · T 高空倾倒 · Space 暂停 · -/+ 速度 · N 换场景 · R 重置 · C 清空 · ESC 返回"
        hs = small.render(help_line, True, (170, 185, 215))
        bar_h = ui(28)
        bar = pygame.Surface((canvas.get_width(), bar_h), pygame.SRCALPHA)
        bar.fill((8, 10, 18, 190))
        canvas.blit(bar, (0, canvas.get_height() - bar_h))
        canvas.blit(hs, (ui(12), canvas.get_height() - bar_h + (bar_h - hs.get_height()) // 2))

        show(world, cam, t)

    pygame.quit()


if __name__ == "__main__":
    main()
