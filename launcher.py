"""FluidVibe 开始页面：项目里的所有功能都从这里进入。

- 本地程序（2D/3D 粒子流体、黑洞–行星、3D 元素沙盒）在独立子进程中运行
  （各自的 CUDA / pygame / Matplotlib 状态互不干扰），关闭其窗口后自动回到开始页面。
- Web 预览会在后台启动 FastAPI 服务（app.py），就绪后自动打开浏览器；
  开始页面保持可用，按 S 停止服务，退出开始页面时服务也会一起关闭。
"""

import math
import os
import random
import socket
import subprocess
import sys
import time
import webbrowser

import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_HOST, WEB_PORT = "127.0.0.1", 8000
WEB_BASE = f"http://{WEB_HOST}:{WEB_PORT}"

MODES = [
    {
        "title": "粒子流体",
        "tag": "2D",
        "script": "fluid_sim.py",
        "size_args": True,
        "lines": ["GPU 实时粒子流体", "鼠标吸引 / 排斥 / 冲击", "滑块调节粒子数量"],
        "color": (90, 170, 255),
    },
    {
        "title": "粒子流体",
        "tag": "3D",
        "script": "fluid_sim_3d.py",
        "size_args": True,
        "lines": ["十万级 3D 粒子流体（推荐）", "左键吸引 · 右键排斥", "滚轮调节力度，中键暂停 / 重置"],
        "color": (110, 210, 255),
    },
    {
        "title": "黑洞吞噬行星",
        "tag": "2D",
        "script": "black_hole_planet_2d.py",
        "size_args": False,
        "lines": ["牛顿引力 + 可选粒子自引力", "行星被潮汐撕碎、吸积", "滑块实时调节物理参数"],
        "color": (190, 140, 255),
    },
    {
        "title": "元素沙盒",
        "tag": "3D",
        "script": "element_sandbox_3d.py",
        "size_args": True,
        "lines": ["沙 · 水 · 火 · 油 · 酸 · 植物 ……", "简单规则，意想不到的连锁反应", "右键旋转视角，左键放置元素"],
        "color": (255, 150, 70),
    },
    {
        "title": "Web 预览",
        "tag": "2D",
        "web": "/web/",
        "lines": ["浏览器里的 2D 粒子预览", "FastAPI + WebSocket 推流", "在后台启动服务并打开浏览器"],
        "color": (120, 225, 150),
    },
    {
        "title": "Web 预览",
        "tag": "3D",
        "web": "/web/index.html?mode=3d",
        "lines": ["浏览器里的 3D 粒子预览", "与 2D 预览共用同一服务", "在后台启动服务并打开浏览器"],
        "color": (220, 215, 120),
    },
]

NUM_KEYS = [pygame.K_1 + i for i in range(9)]
KP_KEYS = [pygame.K_KP1 + i for i in range(9)]


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    for name in ("microsoftyaheiui", "microsoftyahei", "simhei", "dengxian", "notosanscjksc", "wenquanyimicrohei", "pingfangsc"):
        path = pygame.font.match_font(name, bold=bold)
        if path:
            try:
                return pygame.font.Font(path, size)
            except Exception:
                continue
    return pygame.font.SysFont(None, size, bold=bold)


def card_rects(w: int, h: int) -> list[pygame.Rect]:
    cols = 3 if w >= 1000 else 2
    rows = math.ceil(len(MODES) / cols)
    gap = 24
    top, bottom = 170, 70
    cw = min(380, (w - 80 - gap * (cols - 1)) // cols)
    ch = max(200, min(240, (h - top - bottom - gap * (rows - 1)) // rows))
    x0 = (w - (cw * cols + gap * (cols - 1))) // 2
    y0 = top + max(0, (h - top - bottom - (ch * rows + gap * (rows - 1))) // 2)
    return [
        pygame.Rect(x0 + (i % cols) * (cw + gap), y0 + (i // cols) * (ch + gap), cw, ch) for i in range(len(MODES))
    ]


def draw_background(screen: pygame.Surface, t: float, dots) -> None:
    screen.fill((10, 13, 24))
    w, h = screen.get_size()
    for i, (px, py, sp, ph, col) in enumerate(dots):
        x = (px * w + math.sin(t * 0.3 + ph) * 30) % w
        y = (py * h - t * sp) % h
        a = 0.5 + 0.5 * math.sin(t * 1.5 + ph)
        c = tuple(int(v * (0.25 + 0.35 * a)) for v in col)
        pygame.draw.circle(screen, c, (int(x), int(y)), 2 if i % 3 else 3)


def draw_card(screen, rect, idx, mode, hover, fonts, busy: bool) -> None:
    big, mid, small = fonts
    col = mode["color"]
    surf = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(surf, (30, 38, 62, 235) if hover else (20, 26, 44, 215), surf.get_rect(), border_radius=14)
    screen.blit(surf, rect.topleft)
    pygame.draw.rect(screen, col if hover else (60, 72, 104), rect, 3 if hover else 2, border_radius=14)
    tag = big.render(mode["tag"], True, col)
    screen.blit(tag, (rect.x + 24, rect.y + 16))
    title = mid.render(mode["title"], True, (238, 242, 255))
    screen.blit(title, (rect.x + 24 + tag.get_width() + 12, rect.y + 16 + (tag.get_height() - title.get_height()) // 2))
    for i, line in enumerate(mode["lines"]):
        screen.blit(small.render(line, True, (170, 182, 212)), (rect.x + 26, rect.y + 86 + i * 27))
    if "web" in mode:
        text = "服务启动中……" if busy else f"点击或按 {idx + 1} 打开浏览器"
    else:
        text = f"点击或按 {idx + 1} 进入"
    hint = small.render(text, True, col if hover or busy else (110, 122, 150))
    screen.blit(hint, (rect.x + 26, rect.bottom - 38))


def run_mode(mode: dict, size: tuple[int, int]) -> str | None:
    """隐藏开始页面，运行本地程序直到其窗口关闭。返回错误信息（如有）。"""
    script = os.path.join(HERE, mode["script"])
    args = [sys.executable, script]
    if mode.get("size_args"):
        args += ["--width", str(size[0]), "--height", str(size[1])]
    name = f"{mode['tag']} {mode['title']}"
    pygame.display.quit()
    try:
        proc = subprocess.run(args, cwd=HERE)
        if proc.returncode != 0:
            return f"{name} 异常退出（代码 {proc.returncode}），详情见终端输出"
    except Exception as exc:  # 解释器或脚本缺失等
        return f"无法启动 {name}：{exc}"
    finally:
        pygame.display.init()
    return None


def port_open() -> bool:
    try:
        with socket.create_connection((WEB_HOST, WEB_PORT), timeout=0.05):
            return True
    except OSError:
        return False


class WebServer:
    """在后台运行 app.py 的 FastAPI 服务，就绪后打开待访问的页面。"""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.pending: str | None = None
        self.deadline = 0.0
        self.last_check = 0.0

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def open(self, path: str) -> str | None:
        if not self.running and not port_open():
            try:
                self.proc = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "app:app", "--host", WEB_HOST, "--port", str(WEB_PORT)], cwd=HERE
                )
            except Exception as exc:
                return f"无法启动 Web 服务：{exc}"
        self.pending = WEB_BASE + path
        self.deadline = time.time() + 30
        return None

    def update(self) -> str | None:
        """每帧调用：服务就绪后打开浏览器；返回错误信息（如有）。"""
        if self.proc is not None and self.proc.poll() is not None:
            code = self.proc.returncode
            self.proc = None
            if self.pending:
                self.pending = None
                return f"Web 服务异常退出（代码 {code}），详情见终端输出"
            return "Web 服务已停止"
        if self.pending and time.time() - self.last_check > 0.25:
            self.last_check = time.time()
            if port_open():
                webbrowser.open(self.pending)
                self.pending = None
            elif time.time() > self.deadline:
                self.pending = None
                return "Web 服务 30 秒内未就绪，详情见终端输出"
        return None

    def stop(self) -> None:
        self.pending = None
        if self.running:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


def main() -> None:
    pygame.init()
    size = (1280, 760)
    rng = random.Random(7)
    palette = [(90, 170, 255), (255, 150, 70), (130, 230, 120), (230, 220, 140), (190, 140, 255)]
    dots = [(rng.random(), rng.random(), rng.uniform(8, 30), rng.uniform(0, 6.28), rng.choice(palette)) for _ in range(160)]

    def open_window():
        s = pygame.display.set_mode(size, pygame.RESIZABLE)
        pygame.display.set_caption("FluidVibe · 开始")
        return s

    screen = open_window()
    title = load_font(50, bold=True)
    sub = load_font(18)
    fonts = (load_font(38, bold=True), load_font(26, bold=True), load_font(16))
    clock = pygame.time.Clock()
    web = WebServer()
    message = None
    t = 0.0

    try:
        while True:
            dt = clock.tick(60) / 1000
            t += dt
            w, h = screen.get_size()
            rects = card_rects(w, h)
            mouse = pygame.mouse.get_pos()
            chosen = None
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    return
                if e.type == pygame.VIDEORESIZE:
                    size = (max(900, e.w), max(680, e.h))
                    screen = pygame.display.set_mode(size, pygame.RESIZABLE)
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    for r, m in zip(rects, MODES):
                        if r.collidepoint(e.pos):
                            chosen = m
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_s and web.running:
                        web.stop()
                        message = "Web 服务已停止"
                    for i, m in enumerate(MODES):
                        if e.key in (NUM_KEYS[i], KP_KEYS[i]):
                            chosen = m

            if chosen and "web" in chosen:
                message = web.open(chosen["web"])
            elif chosen:
                size = screen.get_size()
                message = run_mode(chosen, size)
                screen = open_window()
                continue
            message = web.update() or message

            draw_background(screen, t, dots)
            ts = title.render("FluidVibe", True, (240, 244, 255))
            screen.blit(ts, ts.get_rect(center=(w // 2, 70)))
            ss = sub.render("选择一个功能开始  ·  数字键快速进入  ·  Esc 退出", True, (150, 162, 195))
            screen.blit(ss, ss.get_rect(center=(w // 2, 122)))
            for i, (r, m) in enumerate(zip(rects, MODES)):
                busy = "web" in m and web.pending == WEB_BASE + m["web"]
                draw_card(screen, r, i, m, r.collidepoint(mouse), fonts, busy)
            y = rects[-1].bottom + 30
            if web.running:
                st = sub.render(f"Web 服务运行中：{WEB_BASE}  ·  按 S 停止", True, (130, 230, 150))
                screen.blit(st, st.get_rect(center=(w // 2, y)))
                y += 28
            if message:
                err = "异常" in message or "无法" in message or "未就绪" in message
                ms = sub.render(message, True, (255, 140, 120) if err else (170, 182, 212))
                screen.blit(ms, ms.get_rect(center=(w // 2, y)))
            pygame.display.flip()
    finally:
        web.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
