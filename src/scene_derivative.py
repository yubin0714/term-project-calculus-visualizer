"""장면② 접선의 기울기를 모으면 도함수 그래프가 된다.

보여 주는 것
  - 위 그래프: 곡선 y = f(x) 위를 접선이 왼쪽에서 오른쪽으로 미끄러지며 지나간다.
  - 아래 그래프: 각 x에서의 접선 기울기를 점으로 찍어 나간다. 그 점들을 이으면 f'(x) 그래프가 된다.
  - 기울기 부호를 색으로 구분한다: 증가(+) 초록, 감소(-) 빨강, 수평(0) 노랑.
  - 기울기가 0인 꼭대기·골짜기에서는 잠시 멈춰 '접선이 수평 → 아래 점이 x축 위'임을 보여 준다.
  - 마지막에 정답 도함수(기본: x² - 1)를 점선으로 겹쳐, 찍힌 점들과 일치함을 보여 준다.

기울기 계산 = numerics.central_diff (중앙 차분, h = 0.0001).
도함수 그래프는 정확해야 하므로 전진 차분보다 오차가 훨씬 작은(2차) 중앙 차분을 쓴다.
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch

import style
from functions import make_function, pretty
from numerics import central_diff
from scene_base import Scene, paused_sweep, sweep_seconds
from style import Phase, ease

MOVE_SECONDS = 15.0     # 접선이 왼쪽 끝에서 오른쪽 끝까지 움직이는 시간 (멈춘 시간 제외)
PAUSE_SECONDS = 1.6     # 기울기 0인 점에서 멈추는 시간
DOT_SPACING = 0.2       # 아래 그래프에 기울기 점을 찍는 x 간격
EDGE_MARGIN = 0.06      # 접선이 화면 양 끝에 닿지 않도록 x 범위 양쪽에서 비워 두는 비율 (6%)
SEARCH_POINTS = 2001    # 기울기 0인 점을 찾을 때 먼저 훑어보는 점의 개수
BISECTION_STEPS = 60    # 이분법 반복 횟수 (60번이면 구간이 2^60분의 1로 줄어 double 정밀도 한계까지 도달)
TANGENT_LENGTH = 0.11   # 접선 조각의 반쪽 길이 (화면 가로 폭 대비 비율)
SIGN_WORDS = {1: "증가 ↗", -1: "감소 ↘", 0: "수평 →"}   # 기울기 부호별 설명 (style.sign_of 결과 기준)


class DerivativeScene(Scene):
    key = "derivative"
    title = "기울기를 모으면 도함수 그래프가 된다"
    step = "②"

    def __init__(self, cfg, video_cfg):
        """설정(data/scenes.json 의 "derivative")을 읽어 계산에 필요한 값을 준비한다."""
        super().__init__(cfg, video_cfg)
        self.f = make_function(cfg["f"])                                   # 곡선 함수 (기본: x³/3 - x)
        self.h = float(cfg.get("h", 1e-4))                                 # 중앙 차분 간격
        self.df_exact = make_function(cfg["df"]) if cfg.get("df") else None   # 정답 도함수 (있으면)
        self.label = cfg.get("label") or f"f(x) = {pretty(cfg['f'])}"
        self.df_label = cfg.get("df_label") or (f"f′(x) = {pretty(cfg['df'])}" if cfg.get("df") else "f′(x)")
        self.xr = tuple(cfg.get("x_range") or (-3.0, 3.0))                 # 화면의 x 범위
        margin = EDGE_MARGIN * (self.xr[1] - self.xr[0])
        self.x_lo, self.x_hi = self.xr[0] + margin, self.xr[1] - margin    # 접선이 실제로 움직이는 범위
        # ★ 화면에 나오는 모든 기울기 값 = 중앙 차분 (f(x+h) - f(x-h)) / 2h
        self.slope = lambda x: central_diff(self.f, x, self.h)
        self.stationary = self._find_stationary() if cfg.get("pause_at_zero_slope", True) else []
        self.dot_x = np.arange(self.x_lo, self.x_hi + 1e-9, DOT_SPACING)    # 기울기 점을 찍을 x 위치들

    def _find_stationary(self):
        """기울기가 0인 x(꼭대기·골짜기)를 모두 찾는다.

        1) x 범위를 SEARCH_POINTS개 점으로 훑어서 기울기의 부호가 바뀌는 칸을 찾는다.
           (이웃한 두 점의 기울기를 곱해서 음수면 그 사이에 기울기 0인 점이 있다 - 중간값 정리)
        2) 그 칸 안에서 이분법을 BISECTION_STEPS번 반복해 정확한 위치를 구한다.
           이분법: 구간의 가운데 점을 보고, 부호가 바뀌는 쪽 절반만 남기기를 반복한다.
        반환값: 기울기 0인 x들의 목록 (작은 것부터). 기본 함수 x³/3 - x 에서는 [-1, 1]
        """
        xs = np.linspace(self.x_lo, self.x_hi, SEARCH_POINTS)
        ms = self.slope(xs)
        roots = []
        for i in range(len(xs) - 1):
            if ms[i] == 0 or ms[i] * ms[i + 1] < 0:          # 이 칸에서 기울기의 부호가 바뀜
                lo, hi = xs[i], xs[i + 1]
                for _ in range(BISECTION_STEPS):
                    mid = 0.5 * (lo + hi)
                    if self.slope(lo) * self.slope(mid) <= 0:   # 왼쪽 절반에서 부호가 바뀜 → 왼쪽만 남김
                        hi = mid
                    else:                                       # 오른쪽 절반에서 부호가 바뀜 → 오른쪽만 남김
                        lo = mid
                roots.append(0.5 * (lo + hi))
        return roots

    def phases(self):
        """4단계: 안내 → 접선 이동(기울기 기록) → 정답 도함수 공개 → 정리 (총 약 30초)."""
        return [
            Phase("intro", 3.5, "곡선 위의 점마다 접선의 기울기가 다르다. 각 점의 기울기를 아래 그래프에 점으로 기록해 보자."),
            Phase("sweep", sweep_seconds(len(self.stationary), MOVE_SECONDS, PAUSE_SECONDS), ""),  # 자막은 draw에서 상황별로
            Phase("reveal", 4.5, f"기록한 점들을 이으면 새로운 함수 {self.df_label} 이 된다. 이것이 도함수!"),
            Phase("outro", 3.5, "미분한다 = 곡선의 각 점에서 기울기를 구해, '기울기 함수'(도함수)를 만드는 것"),
        ]

    # ================================================================== 그림 틀 (처음 한 번)
    def build(self):
        """위(곡선) 그래프, 아래(기울기) 그래프, 두 그래프를 잇는 점선, 범례를 만든다."""
        self.ax1 = self.fig.add_axes([0.08, 0.56, 0.88, 0.33])                   # 위: y = f(x)
        self.ax2 = self.fig.add_axes([0.08, 0.17, 0.88, 0.32], sharex=self.ax1)  # 아래: 기울기 (x축 공유)
        xs = np.linspace(*self.xr, 600)
        self._build_curve_axes(xs)
        self._build_slope_axes(xs)
        self._build_legend_and_link()

    def _build_curve_axes(self, xs):
        """위 그래프: 곡선, 움직일 접선 조각, 현재 점, 기울기 0 표시, 수치 상자."""
        ax1 = self.ax1
        ys = self.f(xs)
        pad = 0.15 * (ys.max() - ys.min())                   # 위아래 15% 여유
        ax1.set_xlim(*self.xr)
        ax1.set_ylim(ys.min() - pad, ys.max() + pad)
        ax1.set_ylabel("y = f(x)")
        ax1.tick_params(labelbottom=False)                   # x 눈금 숫자는 아래 그래프에만
        # 접선 조각의 '화면에서 보이는 길이'를 일정하게 맞추는 데 필요한 값들 (_tangent_segment 참고)
        self.y_span = ax1.get_ylim()[1] - ax1.get_ylim()[0]  # y 범위의 크기
        self.x_span = self.xr[1] - self.xr[0]                # x 범위의 크기
        box = ax1.get_position()
        self.hw_ratio = (box.height * self.size[1]) / (box.width * self.size[0])  # 축의 실제 세로/가로 비

        ax1.plot(xs, ys, color=style.CURVE, lw=3, zorder=3)
        (self.tan_seg,) = ax1.plot([], [], lw=3.2, zorder=5, solid_capstyle="round")
        (self.pt1,) = ax1.plot([], [], "o", color=style.TEXT, ms=10, mec="white", mew=2, zorder=6)
        self.stat_marks1 = ax1.scatter([], [], s=110, color=style.HIGHLIGHT, edgecolor="white", lw=2, zorder=7)
        self.info = style.info_box(ax1, 0.015, 0.95)

    def _build_slope_axes(self, xs):
        """아래 그래프: 기울기 점들, 지나온 기울기 선, 현재 점, 기울기 0 표시, 정답 도함수(처음엔 투명)."""
        ax2 = self.ax2
        ms = self.slope(xs)
        m_lo, m_hi = min(ms.min(), 0.0), max(ms.max(), 0.0)  # y = 0 선이 항상 보이도록 0을 포함
        mpad = 0.15 * (m_hi - m_lo)
        ax2.set_ylim(m_lo - mpad, m_hi + mpad)
        ax2.set_ylabel("기울기")
        ax2.set_xlabel("x")
        ax2.axhline(0, color=style.AXIS_LINE, lw=1.2, zorder=1)

        (self.trace,) = ax2.plot([], [], color=style.TEXT, lw=2, zorder=3)
        self.dots = ax2.scatter([], [], s=55, zorder=4, edgecolor="white", lw=1.2)
        (self.pt2,) = ax2.plot([], [], "o", color=style.TEXT, ms=10, mec="white", mew=2, zorder=6)
        self.stat_marks2 = ax2.scatter([], [], s=110, color=style.HIGHLIGHT, edgecolor="white", lw=2, zorder=7)
        exact = self.df_exact(xs) if self.df_exact else ms   # 정답 도함수가 없으면 수치 기울기로 대신
        (self.exact_line,) = ax2.plot(xs, exact, color=style.TANGENT, lw=2.6, ls="--", alpha=0, zorder=5)
        self.exact_text = ax2.text(0.5, 0.95, self.df_label, transform=ax2.transAxes, ha="center", va="top",
                                   fontsize=17, fontweight="bold", color=style.TANGENT, alpha=0)

    def _build_legend_and_link(self):
        """그림 오른쪽 위 범례, 그리고 위·아래 그래프의 같은 x를 잇는 세로 점선."""
        self.fig.legend([Line2D([], [], color=style.CURVE, lw=3), Line2D([], [], color=style.POSITIVE, lw=3),
                         Line2D([], [], color=style.NEGATIVE, lw=3)],
                        [self.label, "접선 (기울기 +, 증가)", "접선 (기울기 −, 감소)"],
                        loc="upper right", bbox_to_anchor=(0.975, 0.975), ncol=3, fontsize=12, frameon=False)
        # ConnectionPatch: 서로 다른 두 축의 점을 잇는 선 (위 그래프의 점 ↔ 아래 그래프의 점)
        self.link = ConnectionPatch(xyA=(0, 0), coordsA=self.ax1.transData, xyB=(0, 0), coordsB=self.ax2.transData,
                                    color=style.TEXT_2, lw=1.3, ls=":", zorder=2, alpha=0)
        self.fig.add_artist(self.link)

    # ================================================================== 프레임마다 바뀌는 값
    def _x_for(self, name, p):
        """지금 프레임에서 접선이 있는 x: 안내 단계는 왼쪽 끝, 이동 단계는 멈춤 포함 이동, 그 뒤는 오른쪽 끝."""
        if name == "intro":
            return self.x_lo
        if name == "sweep":
            return paused_sweep(p, self.x_lo, self.x_hi, self.stationary, MOVE_SECONDS, PAUSE_SECONDS)
        return self.x_hi

    def _tangent_segment(self, x, y, m):
        """기울기 m인 접선 조각의 양 끝점을 구한다. 기울기와 상관없이 화면에서 같은 길이로 보이게 한다.

        x로 dx만큼 가면 y는 m × dx만큼 변한다. 화면에서의 길이는 x·y 범위와 축의 가로세로 비율에 따라
        달라지므로, 이를 보정해 화면상 길이가 항상 (TANGENT_LENGTH × 가로 폭)이 되도록 dx를 정한다.
        """
        dx = TANGENT_LENGTH * self.x_span / np.hypot(1.0, m * self.x_span / self.y_span * self.hw_ratio)
        return [x - dx, x + dx], [y - m * dx, y + m * dx]

    def draw(self, phase, p, frame):
        """한 프레임 그리기: 위치·기울기 계산 → 위 그래프 → 아래 그래프 → 글자 → 값 기록."""
        name = phase.name
        x = self._x_for(name, p)
        y = float(self.f(x))
        m = float(self.slope(x))           # ★ 현재 위치의 기울기 (중앙 차분)
        started = name != "intro"          # 안내 단계에서는 아직 아무것도 기록하지 않음

        # 위 그래프: 접선 조각(부호별 색)과 현재 점
        self.tan_seg.set_data(*self._tangent_segment(x, y, m))
        self.tan_seg.set_color(style.sign_color(m))
        self.pt1.set_data([x], [y])

        self._update_slope_plot(x, m, started)
        self._update_stationary_marks(x, started)
        self.link.xy1 = (x, y)           # 위 그래프의 현재 점
        self.link.xy2 = (x, m)           # 아래 그래프의 현재 점 (같은 x, 높이 = 기울기)
        self.link.set_alpha(0.9 if started else 0.0)
        self._update_text(name, x, m)

        # 정답 도함수 점선과 이름표: reveal 단계에서 서서히 나타나고 outro에서 유지
        reveal = {"reveal": ease(p), "outro": 1.0}.get(name, 0.0)
        self.exact_line.set_alpha(reveal)
        self.exact_text.set_alpha(reveal)

        if started:
            exact = float(self.df_exact(x)) if self.df_exact else m
            err = abs(m - exact)
            # 정답 기울기가 거의 0이면 상대오차(오차 ÷ 정답)가 의미 없이 커지므로 기록하지 않음(nan)
            self.record(frame, phase=name, x=x, slope_numeric=m, slope_exact=exact, abs_error=err,
                        rel_error=err / abs(exact) if abs(exact) > style.ZERO_TOL else float("nan"))

    def _update_slope_plot(self, x, m, started):
        """아래 그래프: 지나온 x마다 기울기 점(부호별 색), 지나온 기울기 선, 현재 점."""
        passed_dots = self.dot_x[self.dot_x <= x + 1e-9] if started else np.array([])   # 이미 지나온 점 위치
        dot_m = self.slope(passed_dots) if len(passed_dots) else np.array([])
        self.dots.set_offsets(np.column_stack([passed_dots, dot_m]) if len(passed_dots) else np.empty((0, 2)))
        self.dots.set_color([style.sign_color(v) for v in dot_m])
        trace_x = np.linspace(self.x_lo, x, 300) if started else []                     # 처음부터 현재까지
        self.trace.set_data(trace_x, self.slope(np.asarray(trace_x)) if started else [])
        self.pt2.set_data([x] if started else [], [m] if started else [])

    def _update_stationary_marks(self, x, started):
        """이미 지나온 '기울기 0인 점'을 위 그래프(곡선 위)와 아래 그래프(x축 위)에 노란 점으로 표시한다."""
        passed = [r for r in self.stationary if r <= x + 1e-9] if started else []
        if passed:
            self.stat_marks1.set_offsets(np.column_stack([passed, self.f(np.array(passed))]))
            self.stat_marks2.set_offsets(np.column_stack([passed, np.zeros(len(passed))]))
        else:
            self.stat_marks1.set_offsets(np.empty((0, 2)))
            self.stat_marks2.set_offsets(np.empty((0, 2)))

    def _update_text(self, name, x, m):
        """수치 상자(현재 x, 기울기, 증가/감소)와, 이동 단계에서는 상황에 맞는 자막을 쓴다."""
        sign = style.sign_of(m)
        self.info.set_text(f"x = {x:+.2f}\n기울기 = {m:+.3f}  ({SIGN_WORDS[sign]})")
        if name == "sweep":
            captions = {
                0: "꼭대기·골짜기에서는 접선이 수평 → 기울기 = 0, 아래 점은 x축 위에 찍힌다.",
                1: "곡선이 올라가는 구간: 기울기 > 0  →  아래 점은 x축보다 위",
                -1: "곡선이 내려가는 구간: 기울기 < 0  →  아래 점은 x축보다 아래",
            }
            self.caption.set_text(captions[sign])
