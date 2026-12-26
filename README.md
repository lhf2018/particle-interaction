# FluidVibe

基于 Python + CUDA 的实时粒子 / 体素物理实验合集：2D/3D 粒子流体、黑洞吞噬行星、3D 元素沙盒，以及一个浏览器预览服务。所有功能都可以从一个开始页面进入。

![FluidVibe 粒子流体](img.png)

## 亮点

- **GPU 加速**：物理计算用 CuPy，元素沙盒的规则由自写 CUDA 内核执行
- **自动回退**：没有 CUDA 环境时自动改用 NumPy（CPU），程序照样能跑
- **免装 CUDA Toolkit**：通过 pip 安装 NVRTC / cuRAND / cudart 运行库，由 `cuda_setup.py` 自动注册
- **实时交互**：鼠标吸引、排斥、搅动粒子，放置元素，旋转缩放视角
- **性能监控**：实时显示 FPS、GPU 占用、显存

## 快速开始

需要 Python 3.10+；有 NVIDIA 显卡（CUDA 11.x）时走 GPU，没有也能用 CPU 运行。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python launcher.py
```

> 依赖装在 `.venv` 虚拟环境里。如果没有激活虚拟环境，直接用系统 Python 运行会报 `No module named 'pygame'`，此时改用 `.venv\Scripts\python.exe launcher.py`。

## 功能一览

在开始页面点击卡片或按数字键 1–6 进入。本地程序在独立子进程中运行，关闭窗口后回到开始页面。

| 键 | 功能 | 脚本 | 说明 |
| --- | --- | --- | --- |
| 1 | 2D 粒子流体 | `fluid_sim.py` | 默认 20 万粒子，鼠标搅动出漩涡 |
| 2 | 3D 粒子流体（推荐） | `fluid_sim_3d.py` | 默认 12 万粒子，带滑块调粒子数和性能面板 |
| 3 | 2D 黑洞吞噬行星 | `black_hole_planet_2d.py` | 牛顿引力 + 可选粒子自引力，滑块调物理参数 |
| 4 | 3D 元素沙盒 | `element_sandbox_3d.py` | 14 种元素按简单规则互相作用 |
| 5 | Web 预览（2D） | `app.py` | 后台启动 FastAPI 服务并打开浏览器 |
| 6 | Web 预览（3D） | `app.py` | 同上，进入 3D 预览 |

开始页面快捷键：`S` 停止 Web 服务，`Esc` 退出（退出时 Web 服务一并关闭）。

各程序也可以单独运行，例如：

```powershell
python fluid_sim_3d.py --particles 120000 --width 1280 --height 720
```

## 3D 元素沙盒

沙、水、火、油、酸、植物、石头、熔岩、冰、木头，加上会自然生成的烟、蒸汽、玻璃。规则都很简单，组合起来会出现很多意想不到的效果：

- 火会顺着植物、木头、油蔓延燃烧，并冒出烟
- 熔岩遇水凝成石头，水被烫成蒸汽，蒸汽上升后凝结成雨
- 熔岩把沙烧成玻璃
- 酸会溶解大多数物质

内置「花园」「火山」「空白」三个场景。

**操作**

| 操作 | 作用 |
| --- | --- |
| 左键 | 放置当前元素 |
| 右键 / 中键拖动，或 `WASD` / 方向键 | 旋转视角 |
| 滚轮 | 缩放 |
| `1`–`9`、`0` | 选择元素；`E` 橡皮擦 |
| `[` / `]` | 笔刷大小（最大 48） |
| `-` / `+` | 每帧模拟步数 |
| `T` | 持续倾倒开关 |
| `Space` | 暂停 / 继续 |
| `R` / `N` / `C` | 重置场景 / 下一个场景 / 清空 |
| `H` | 显示 / 隐藏帮助 |

**渲染**：默认用 OpenGL（moderngl）在 GPU 上光线步进体素，带阴影、环境光遮蔽、半透明水体和火焰辉光；显卡不支持时自动回退到软件渲染。会自动适配 Windows 高 DPI 缩放。

**命令行参数**

| 参数 | 作用 |
| --- | --- |
| `--size X Y Z` | 体素网格尺寸，默认 GPU `256 128 256`（约 840 万格）/ CPU `80 48 80` |
| `--steps N` | 每帧模拟步数，默认 GPU 2 / CPU 1 |
| `--cpu` | 强制用 CPU（NumPy） |
| `--soft` | 强制用软件渲染 |
| `--render-scale 0.5~1` | 3D 画面渲染分辨率倍数，0 = 自动 |
| `--no-hidpi` | 关闭高 DPI 适配 |
| `--width` / `--height` | 窗口尺寸，默认 1280×720 |

## 粒子流体操作

**2D（`fluid_sim.py`）**

| 操作 | 作用 |
| --- | --- |
| 左键按住 / 右键按住 | 排斥 / 吸引粒子 |
| 中键 | 清空鼠标附近的粒子 |
| 滚轮 | 调节鼠标力强度 |
| `G` | 重力开关 |
| `C` | 切换渲染模式 |
| `F` | 显示 / 隐藏 FPS |
| `+` / `-` | 增减 2 万粒子 |
| `R` / `Space` | 重置 / 暂停 |

**3D（`fluid_sim_3d.py`）**

| 操作 | 作用 |
| --- | --- |
| 左键按住 / 右键按住 | 吸引 / 排斥粒子 |
| 中键单击 / 双击 | 暂停继续 / 重置 |
| 滚轮 | 调节鼠标力强度 |
| 顶部滑块 | 调整粒子数量（松开后生效） |

## 2D 黑洞吞噬行星

![2D 黑洞吞噬行星模拟](img_2.png)

牛顿引力 + 可选粒子自引力，优先用 CuPy，无 GPU 时回退 NumPy。窗口内双列滑块调节物理参数，旁附中文说明。基于 Matplotlib，与 Web 前端无关。

## Web 预览

```powershell
python app.py
```

- 2D：<http://127.0.0.1:8000/web/>
- 3D：<http://127.0.0.1:8000/web/index.html?mode=3d>

Web 端定位为轻量预览和联调，不是最佳性能体验入口。启动时会先实测 GPU，跑不通就自动用 CPU 模式。

![FluidVibe 截图](img_1.png)

## 目录结构

```text
.
├── launcher.py                  # 开始页面（统一入口）
├── fluid_sim.py                 # 2D 粒子流体
├── fluid_sim_3d.py              # 3D 粒子流体（推荐）
├── black_hole_planet_2d.py      # 2D 黑洞吞噬行星
├── element_sandbox_3d.py        # 3D 元素沙盒
├── app.py                       # FastAPI 服务（ws/sim 与 ws/sim3d）
├── cuda_setup.py                # 注册 pip 安装的 CUDA DLL，须在 cupy 之前导入
├── web/                         # Web 预览前端
├── docs/TECHNICAL_PRINCIPLES.md # 技术实现原理
├── img.png / img_1.png / img_2.png
└── requirements.txt
```

## 常见问题

- **`No module named 'pygame'`**：没用虚拟环境里的 Python，见[快速开始](#快速开始)。
- **`nvrtc64_112_0.dll` / `curand` 加载失败**：确认已 `pip install -r requirements.txt`（含 `nvidia-*-cu11` 运行库），且程序在导入 cupy 之前导入了 `cuda_setup`。
- **没有 NVIDIA 显卡**：各程序会自动回退到 CPU，粒子数和网格会相应缩小，帧率较低。

## 更多

- [技术实现原理](docs/TECHNICAL_PRINCIPLES.md)
