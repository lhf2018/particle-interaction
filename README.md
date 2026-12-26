# FluidVibe

基于 Python + CUDA 的实时粒子流体实验项目，包含：

- 本地高性能 3D 程序（推荐主体验）
- **2D 黑洞–行星粒子模拟**（`black_hole_planet_2d.py`，Matplotlib + CuPy/NumPy，独立窗口）
- FastAPI + WebSocket 预览服务（用于轻量交互和联调）

## 实验原理文档

- [技术实现原理](docs/TECHNICAL_PRINCIPLES.md)

## 项目特性

- GPU 物理计算（`CuPy`）
- 实时鼠标交互（吸引/排斥/冲击）
- 可调粒子数量（内置滑块）
- 实时性能监控（FPS/GPU/显存）
- Web 预览端（非核心渲染入口）

## 效果截图

![FluidVibe Screenshot 1](img.png)

![FluidVibe Screenshot 2](img_1.png)

![2D 黑洞吞噬行星模拟（`black_hole_planet_2d.py`）](img_2.png)

## 目录结构

```text
.
├── fluid_sim.py                 # 2D 本地粒子程序
├── fluid_sim_3d.py              # 3D 本地主程序（推荐）
├── black_hole_planet_2d.py      # 2D 黑洞吞噬行星模拟（CuPy 优先，截图见 img_2.png）
├── app.py                       # FastAPI 服务（含 ws/sim 与 ws/sim3d）
├── web/                         # Web 预览前端
├── img.png / img_1.png          # FluidVibe 流体截图
├── img_2.png                    # 黑洞模拟界面截图（对应 black_hole_planet_2d.py）
├── requirements.txt
└── docs/
    └── TECHNICAL_PRINCIPLES.md  # 技术实现原理
```

## 环境依赖

建议 Python 3.10+，NVIDIA 显卡（CUDA 11.x/12.x）。

安装依赖：

```bash
pip install -r requirements.txt
```

## 运行方式

### 0) 开始页面（所有功能的统一入口）

```bash
python launcher.py
```

开始页面列出项目里的全部功能，点击卡片或按数字键 1–6 进入：

1. **2D 粒子流体**：`fluid_sim.py`
2. **3D 粒子流体**：`fluid_sim_3d.py`（推荐）
3. **2D 黑洞吞噬行星**：`black_hole_planet_2d.py`
4. **3D 元素沙盒**：`element_sandbox_3d.py`，沙、水、火、油、酸、植物、石头、熔岩、冰、木头等元素按简单的邻域规则互相作用（燃烧蔓延、蒸汽凝结成雨、熔岩遇水成石、熔岩烧沙成玻璃、酸溶解物质……）。右键拖动旋转、滚轮缩放、左键放置元素；没有 CUDA Toolkit 时自动回退到 CPU（NumPy），也可加 `--cpu` 强制使用 CPU。画面默认用 OpenGL（moderngl）在 GPU 上光线步进体素，带阴影、环境光遮蔽、半透明水体和火焰辉光；显卡不支持时自动回退到像素软件渲染，也可加 `--soft` 强制使用。程序会自动适配 Windows 高 DPI 缩放（按原生像素渲染，不再被系统拉伸发糊）；`--render-scale 0.5~1` 可手动调 3D 画面渲染分辨率（0 = 自动），`--no-hidpi` 关闭适配。GPU 模式下模拟规则由自写 CUDA 内核执行，默认网格 256×128×256（约 840 万格），可用 `--size X Y Z` 调整（如 `--size 320 160 320`）；`[` / `]` 调笔刷大小（最大 48）。
5. **Web 预览（按 5 进 2D，按 6 进 3D）**：在后台启动 `app.py`（FastAPI），就绪后自动打开浏览器；开始页面里按 `S` 停止服务，退出开始页面时服务也会一并关闭

本地程序都在独立子进程中运行，关闭其窗口后会回到开始页面。

### 1) 本地 3D（推荐）

```bash
python fluid_sim_3d.py --particles 120000 --width 1280 --height 720
```

### 2) 本地 2D

```bash
python fluid_sim.py
```

### 2b) 2D 黑洞–行星模拟（独立脚本）

牛顿引力 + 可选粒子自引力；优先使用 **CUDA（CuPy）**，无 GPU 时回退 **NumPy**。窗口内双列滑块调节物理参数，旁附中文说明。

```bash
python black_hole_planet_2d.py
```

依赖：`matplotlib`、`numpy`；GPU 路径需与本机 CUDA 匹配的 `cupy`（见 `requirements.txt`）。

### 3) Web 预览服务

```bash
python app.py
```

浏览器访问：

- `http://127.0.0.1:8000/web/`（默认 2D 预览）
- `http://127.0.0.1:8000/web/index.html?mode=3d`（3D 预览）

## 本地 3D 交互说明

- 左键按住：吸引粒子
- 右键按住：排斥粒子
- 中键单击：暂停/继续
- 中键双击：重置
- 滚轮：调节鼠标力强度
- 顶部滑块：调整粒子数量（松开后生效）

## 注意事项

- Web 版本定位为预览，不建议作为最终性能体验入口。
- 若 `CuPy` 不可用，Web 服务会自动回退到 CPU 模式（可运行但性能较低）。
- 黑洞模拟（`black_hole_planet_2d.py`）与 Web 前端无关；截图 **`img_2.png`** 对应该脚本的典型界面。

