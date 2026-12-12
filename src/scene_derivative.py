"""장면② 접선의 기울기를 모아 도함수 그래프 만들기.

위: 곡선 y = f(x) 위를 접선이 미끄러지며 지나간다 (기울기 = 중앙 차분으로 계산).
아래: 각 x에서의 기울기를 점으로 찍어 나가면 그 점들이 f'(x) 그래프가 된다.
기울기가 0인 점(꼭대기·골짜기)에서는 잠시 멈춰 '접선이 수평'임을 보여 준다.
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch

import style
from functions import make_function, pretty
from numerics import central_diff
from scene_base import Scene
from style import Phase, ease

MOVE_SECONDS = 15.0   # 접선이 왼쪽 끝에서 오른쪽 끝까지 가는 시간
PAUSE_SECONDS = 1.6   # 기울기 0인 점에서 멈추는 시간
DOT_SPACING = 0.2     # 아래 그래프에 점을 찍는 x 간격


class DerivativeScene(Scene):
    key = "derivative"
    title = "기울기를 모으면 도함수 그래프가 된다"
    step = "②"

    def __init__(self, cfg, video_cfg):
        super().__init__(cfg, video_cfg)
        self.f = make_function(cfg["f"])
        self.h = float(cfg.get("h", 1e-4))
        self.df_exact = make_function(cfg["df"]) if cfg.get("df") else None
        self.label = cfg.get("label") or f"f(x) = {pretty(cfg['f'])}"
        self.df_label = cfg.get("df_label") or (f"f′(x) = {pretty(cfg['df'])}" if cfg.get("df") else "f′(x)")
        self.xr = tuple(cfg.get("x_range") or (-3.0, 3.0))
        margin = 0.06 * (self.xr[1] - self.xr[0])
        self.x_lo, self.x_hi = self.xr[0] + margin, self.xr[1] - margin
        self.slope = lambda x: central_diff(self.f, x, self.h)  # 화면의 기울기 값 = 중앙 차분
        self.stationary = self._find_stationary() if cfg.get("pause_at_zero_slope", True) else []
        self.dot_x = np.arange(self.x_lo, self.x_hi + 1e-9, DOT_SPACING)

    def _find_stationary(self):
        """기울기의 부호가 바뀌는 곳을 이분법으로 찾아 기울기 0인 x들을 구한다."""
        xs = np.linspace(self.x_lo, self.x_hi, 2001)
        ms = self.slope(xs)
        roots = []
        for i in range(len(xs) - 1):
            if ms[i] == 0 or ms[i] * ms[i + 1] < 0:
                lo, hi = xs[i], xs[i + 1]
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if self.slope(lo) * self.slope(mid) <= 0:
                        hi = mid
                    else:
                        lo = mid
                roots.append(0.5 * (lo + hi))
        return roots

    def phases(self):
        sweep_seconds = MOVE_SECONDS + PAUSE_SECONDS * len(self.stationary)
        return [
            Phase("intro", 3.5, "곡선 위의 점마다 접선의 기울기가 다르다. 각 점의 기울기를 아래 그래프에 점으로 기록해 보자."),
            Phase("sweep", sweep_seconds, ""),
            Phase("reveal", 4.5, f"기록한 점들을 이으면 새로운 함수 {self.df_label} 이 된다. 이것이 도함수!"),
            Phase("outro", 3.5, "미분한다 = 곡선의 각 점에서 기울기를 구해, '기울기 함수'(도함수)를 만드는 것"),
        ]

    # ------------------------------------------------------------------ 시간 -> x 위치
    def _x_at(self, p):
        """sweep 단계 진행도 p -> 접선이 있는 x (기울기 0인 점에서는 잠시 멈춤)."""
        total = MOVE_SECONDS + PAUSE_SECONDS * len(self.stationary)
        t = p * total
        speed = (self.x_hi - self.x_lo) / MOVE_SECONDS
        x, last = self.x_lo, self.x_lo
        for root in self.stationary:
            move = (root - last) / speed
            if t <= move:
                return last + t * speed
            t -= move
            if t <= PAUSE_SECONDS:
                return root
            t -= PAUSE_SECONDS
            last = root
        return min(self.x_hi, last + t * speed)

    # ------------------------------------------------------------------ 그림 틀
    def build(self):
        fig = self.fig
        self.ax1 = ax1 = fig.add_axes([0.08, 0.56, 0.88, 0.33])
        self.ax2 = ax2 = fig.add_axes([0.08, 0.17, 0.88, 0.32], sharex=ax1)
        xs = np.linspace(*self.xr, 600)
        ys, ms = self.f(xs), self.slope(xs)
        pad = 0.15 * (ys.max() - ys.min())
        ax1.set_xlim(*self.xr)
        ax1.set_ylim(ys.min() - pad, ys.max() + pad)
        m_lo, m_hi = min(ms.min(), 0.0), max(ms.max(), 0.0)
        mpad = 0.15 * (m_hi - m_lo)
        ax2.set_ylim(m_lo - mpad, m_hi + mpad)
        ax1.set_ylabel("y = f(x)")
        ax2.set_ylabel("기울기")
        ax2.set_xlabel("x")
        ax1.tick_params(labelbottom=False)
        ax2.axhline(0, color="#999999", lw=1.2, zorder=1)
        self.y_span = ax1.get_ylim()[1] - ax1.get_ylim()[0]
        self.x_span = self.xr[1] - self.xr[0]
        box = ax1.get_position()
        self.hw_ratio = (box.height * self.size[1]) / (box.width * self.size[0])  # 축의 세로/가로 비

        ax1.plot(xs, ys, color=style.CURVE, lw=3, zorder=3)
        (self.tan_seg,) = ax1.plot([], [], lw=3.2, zorder=5, solid_capstyle="round")
        (self.pt1,) = ax1.plot([], [], "o", color=style.TEXT, ms=10, mec="white", mew=2, zorder=6)
        self.stat_marks1 = ax1.scatter([], [], s=110, color=style.HIGHLIGHT, edgecolor="white", lw=2, zorder=7)
        self.info = style.info_box(ax1, 0.015, 0.95)

        (self.trace,) = ax2.plot([], [], color=style.TEXT, lw=2, zorder=3)
        self.dots = ax2.scatter([], [], s=55, zorder=4, edgecolor="white", lw=1.2)
        (self.pt2,) = ax2.plot([], [], "o", color=style.TEXT, ms=10, mec="white", mew=2, zorder=6)
        self.stat_marks2 = ax2.scatter([], [], s=110, color=style.HIGHLIGHT, edgecolor="white", lw=2, zorder=7)
        exact = self.df_exact(xs) if self.df_exact else ms
        (self.exact_line,) = ax2.plot(xs, exact, color=style.TANGENT, lw=2.6, ls="--", alpha=0, zorder=5)
        self.exact_text = ax2.text(0.5, 0.95, self.df_label, transform=ax2.transAxes, ha="center", va="top",
                                   fontsize=17, fontweight="bold", color=style.TANGENT, alpha=0)

        fig.legend([Line2D([], [], color=style.CURVE, lw=3), Line2D([], [], color=style.POSITIVE, lw=3),
                    Line2D([], [], color=style.NEGATIVE, lw=3)],
                   [self.label, "접선 (기울기 +, 증가)", "접선 (기울기 −, 감소)"],
                   loc="upper right", bbox_to_anchor=(0.975, 0.975), ncol=3, fontsize=12, frameon=False)
        self.link = ConnectionPatch(xyA=(0, 0), coordsA=ax1.transData, xyB=(0, 0), coordsB=ax2.transData,
                                    color=style.TEXT_2, lw=1.3, ls=":", zorder=2, alpha=0)
        fig.add_artist(self.link)

    # ------------------------------------------------------------------ 프레임 갱신
    def _tangent_segment(self, x, y, m):
        """화면에서 길이가 일정하게 보이는 접선 조각의 양 끝점."""
        L = 0.11  # 축 크기 대비 길이
        dx = L * self.x_span / np.hypot(1.0, m * self.x_span / self.y_span * self.hw_ratio)
        return [x - dx, x + dx], [y - m * dx, y + m * dx]

    def draw(self, phase, p, frame):
        name = phase.name
        if name == "intro":
            x = self.x_lo
        elif name == "sweep":
            x = self._x_at(p)
        else:
            x = self.x_hi
        y = float(self.f(x))
        m = float(self.slope(x))
        color = style.POSITIVE if m > 1e-3 else (style.NEGATIVE if m < -1e-3 else style.HIGHLIGHT)

        self.tan_seg.set_data(*self._tangent_segment(x, y, m))
        self.tan_seg.set_color(color)
        self.pt1.set_data([x], [y])

        started = name != "intro"
        passed_dots = self.dot_x[self.dot_x <= x + 1e-9] if started else np.array([])
        dot_m = self.slope(passed_dots) if len(passed_dots) else np.array([])
        self.dots.set_offsets(np.column_stack([passed_dots, dot_m]) if len(passed_dots) else np.empty((0, 2)))
        self.dots.set_color([style.POSITIVE if v > 1e-3 else (style.NEGATIVE if v < -1e-3 else style.HIGHLIGHT)
                             for v in dot_m])
        trace_x = np.linspace(self.x_lo, x, 300) if started else []
        self.trace.set_data(trace_x, self.slope(np.asarray(trace_x)) if started else [])
        self.pt2.set_data([x] if started else [], [m] if started else [])

        passed_stat = [r for r in self.stationary if r <= x + 1e-9] if started else []
        self.stat_marks1.set_offsets(np.column_stack([passed_stat, self.f(np.array(passed_stat))])
                                     if passed_stat else np.empty((0, 2)))
        self.stat_marks2.set_offsets(np.column_stack([passed_stat, np.zeros(len(passed_stat))])
                                     if passed_stat else np.empty((0, 2)))

        self.link.xy1 = (x, y)
        self.link.xy2 = (x, m)
        self.link.set_alpha(0.9 if started else 0.0)

        word = "증가 ↗" if m > 1e-3 else ("감소 ↘" if m < -1e-3 else "수평 →")
        self.info.set_text(f"x = {x:+.2f}\n기울기 = {m:+.3f}  ({word})")

        if name == "sweep":
            if abs(m) <= 1e-3:
                text = "꼭대기·골짜기에서는 접선이 수평 → 기울기 = 0, 아래 점은 x축 위에 찍힌다."
            elif m > 0:
                text = "곡선이 올라가는 구간: 기울기 > 0  →  아래 점은 x축보다 위"
            else:
                text = "곡선이 내려가는 구간: 기울기 < 0  →  아래 점은 x축보다 아래"
            self.caption.set_text(text)

        reveal = {"reveal": ease(p), "outro": 1.0}.get(name, 0.0)
        self.exact_line.set_alpha(reveal)
        self.exact_text.set_alpha(reveal)

        if started:
            exact = float(self.df_exact(x)) if self.df_exact else m
            err = abs(m - exact)
            self.record(frame, phase=name, x=x, slope_numeric=m, slope_exact=exact, abs_error=err,
                        rel_error=err / abs(exact) if abs(exact) > 1e-3 else float("nan"))
