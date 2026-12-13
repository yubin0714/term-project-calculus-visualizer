"""장면④ 속도 그래프의 넓이 = 이동 거리 (미적분의 기본정리).

보여 주는 것 (화면 위에서 아래로)
  - 수직선: 자동차가 지금 어디에 있는지 (위치 = 지금까지 쌓인 넓이)
  - 속도 그래프 v(t): 0초부터 지금까지의 넓이를 칠해 나간다. 양수 넓이는 초록(앞으로), 음수 넓이는 빨강(뒤로).
  - 위치 그래프 s(t): 쌓인 넓이를 시간에 따라 그린다. 그 위의 접선 기울기가 지금 속도 v(t)와 같다 (s' = v).

즉, '적분(넓이를 쌓기)으로 만든 함수를 미분(기울기)하면 원래 함수로 돌아온다'는 미적분의 기본정리를
자동차의 속도·위치로 보여 준다.  기본 설정: v(t) = t(4 - t), 0 ≤ t ≤ 5초 → t = 4초에 멈췄다가 뒤로 간다.

위치 계산 = numerics.cumulative_trapezoid (누적 사다리꼴 적분).
정답 위치 s(t) = 2t² - t³/3 과 비교해 매 프레임 오차를 기록한다.
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
from functions import make_function, pretty
from numerics import cumulative_trapezoid
from scene_base import Scene, paused_sweep, sweep_seconds
from style import Phase, ease

MOVE_SECONDS = 15.0       # 0초 → t_end초까지 흐르는 데 걸리는 화면 시간 (멈춘 시간 제외)
PAUSE_SECONDS = 1.8       # 속도가 0이 되는 순간(자동차가 서는 순간)에 멈추는 시간
MIN_STOP_GAP = 0.05       # 속도 0인 순간을 찾을 때, 이보다 가까운 두 순간은 하나로 본다 (초)
NEAR_STOP_SPEED = 0.05    # 자막에서 '거의 멈춤'으로 볼 속도 크기 (m/s)
TANGENT_LENGTH = 0.07     # 위치 그래프 접선 조각의 반쪽 길이 (시간 축 폭 대비 비율)
NOTE_SWITCH = 0.72        # 시간이 전체의 72%를 넘으면 접선 설명 글자를 접선 왼쪽에 둔다 (화면 밖으로 나가지 않게)
CAR_MARKERS = {1: ">", -1: "<", 0: "o"}   # 속도 부호별 자동차 모양: 앞으로(▶), 뒤로(◀), 멈춤(●)


class FTCScene(Scene):
    key = "ftc"
    title = "속도 그래프의 넓이 = 이동 거리 (미적분의 기본정리)"
    step = "④"

    def __init__(self, cfg, video_cfg):
        """설정(data/scenes.json 의 "ftc")을 읽고, 모든 시각의 속도·위치를 미리 계산한다."""
        super().__init__(cfg, video_cfg)
        self.v = make_function(cfg["v"], var="t")              # 속도 함수 (변수 t)
        self.t_end = float(cfg["t_end"])                        # 끝 시각 (초)
        n = int(cfg.get("grid_points", 2001))                   # 계산에 쓸 시각의 개수
        self.tg = np.linspace(0.0, self.t_end, n)               # 시각 격자 0, 0.0025, ..., 5
        self.vg = self.v(self.tg)                               # 각 시각의 속도
        # ★ 각 시각의 위치 = 0초부터 그 시각까지 속도 그래프 아래 넓이 (누적 사다리꼴 적분)
        self.sg = cumulative_trapezoid(self.vg, self.tg)
        if cfg.get("s"):          # 정답 위치 함수가 있으면 출발 위치가 0이 되도록 s(t) - s(0)
            s = make_function(cfg["s"], var="t")
            self.s_exact = s(self.tg) - s(0.0)
        else:
            self.s_exact = None
        self.v_label = cfg.get("v_label") or f"v(t) = {pretty(cfg['v'])}"
        self.s_label = cfg.get("s_label") or "s(t) = 넓이를 쌓은 값"
        self.stops = self._find_stops()

    def _find_stops(self):
        """속도가 0이 되는 순간(자동차가 멈추는 순간)을 찾는다. 출발 순간 t = 0은 제외한다.

        이웃한 두 시각의 속도 부호가 바뀌거나(곱이 음수), 격자점에서 속도가 정확히 0이면 멈춤으로 본다.
        (기본 설정에서는 t = 4가 격자점에 정확히 걸려 v = 0이 되므로, '정확히 0'인 경우도 꼭 확인해야 한다.)
        """
        stops = []
        for i in range(1, len(self.tg) - 1):
            crosses = self.vg[i] == 0 or self.vg[i - 1] * self.vg[i] < 0
            if crosses and (not stops or self.tg[i] - stops[-1] > MIN_STOP_GAP):
                stops.append(float(self.tg[i]))
        return stops

    def phases(self):
        """4단계: 질문 → 넓이 쌓기(시간 흐름) → 정답·공식 공개 → 정리 (총 약 29초)."""
        return [
            Phase("intro", 3.5, "자동차의 속도 v(t)가 이렇게 변한다. 매 순간의 속도만 알 때, 자동차는 어디에 있을까?"),
            Phase("accumulate", sweep_seconds(len(self.stops), MOVE_SECONDS, PAUSE_SECONDS), ""),  # 자막은 draw에서 상황별로
            Phase("reveal", 5.0, "넓이를 쌓아 만든 그래프가 위치 s(t)이고, s(t)를 미분하면 다시 v(t). 미분과 적분은 서로 거꾸로 하는 계산이다!"),
            Phase("outro", 3.5, "적분 = 넓이를 쌓기 (속도 → 위치),  미분 = 기울기 구하기 (위치 → 속도)"),
        ]

    # ================================================================== 그림 틀 (처음 한 번)
    def build(self):
        """수직선(자동차), 속도 그래프, 위치 그래프, 공식 상자를 만든다."""
        s_lo, s_hi = min(0.0, self.sg.min()), self.sg.max()    # 위치의 최솟값·최댓값 (0 포함)
        s_pad = 0.12 * (s_hi - s_lo)
        s_range = (s_lo - s_pad, s_hi + s_pad)                  # 수직선과 위치 그래프가 같은 범위를 쓴다
        self._build_track(s_range)
        self._build_velocity_axes()
        self._build_position_axes(s_range)
        self.formula = self.fig.text(
            0.79, 0.215, r"$s(t)=\int_0^{\,t} v(u)\,du \quad\Leftrightarrow\quad s\,'(t)=v(t)$",
            fontsize=17, ha="center", va="center", color=style.TEXT, alpha=0, bbox=style.formula_bbox(),
        )
        # 위치 그래프 접선 조각의 화면상 길이를 일정하게 맞추는 데 필요한 값 (_update_tangent 참고)
        box = self.axs.get_position()
        self.hw_ratio = (box.height * self.size[1]) / (box.width * self.size[0])   # 축의 실제 세로/가로 비
        self.s_span = self.axs.get_ylim()[1] - self.axs.get_ylim()[0]

    def _build_track(self, s_range):
        """맨 위: 자동차가 달리는 수직선 (가로 = 위치 m). 지나온 길은 연한 파란 띠로 표시한다."""
        self.track = tr = self.fig.add_axes([0.08, 0.80, 0.88, 0.06])
        tr.set_xlim(*s_range)
        tr.set_ylim(-1, 1)
        tr.set_yticks([])               # 세로 눈금 없음 (가로 위치만 의미 있음)
        tr.grid(False)
        tr.spines["left"].set_visible(False)
        tr.axhline(0, color=style.AXIS_LINE, lw=2, zorder=1)
        tr.tick_params(axis="x", labelsize=11)
        tr.set_xlabel("자동차 위치 (m)", fontsize=11, labelpad=1)
        (self.trail,) = tr.plot([], [], color=style.CURVE, lw=5, alpha=0.35, zorder=2, solid_capstyle="round")
        (self.car,) = tr.plot([0], [0], ">", ms=18, color=style.CURVE, mec="white", mew=1.5, zorder=3)

    def _build_velocity_axes(self):
        """가운데: 속도 그래프. 넓이(초록·빨강)는 draw에서 매 프레임 새로 칠한다."""
        self.axv = av = self.fig.add_axes([0.08, 0.465, 0.88, 0.25])
        v_lo, v_hi = min(0.0, self.vg.min()), max(0.0, self.vg.max())   # 속도 0 선이 항상 보이도록
        v_pad = 0.15 * (v_hi - v_lo)
        av.set_xlim(0, self.t_end)
        av.set_ylim(v_lo - v_pad, v_hi + v_pad)
        av.axhline(0, color=style.AXIS_LINE, lw=1.2, zorder=1)
        av.set_ylabel("속도 v (m/s)")
        av.tick_params(labelbottom=False)        # 시간 눈금 숫자는 아래 위치 그래프에만
        av.plot(self.tg, self.vg, color=style.CURVE, lw=3, zorder=4)
        (self.v_cursor,) = av.plot([], [], color=style.TEXT, lw=1.3, ls=":", zorder=3)    # 현재 시각 세로 점선
        (self.v_pt,) = av.plot([], [], "o", color=style.TEXT, ms=9, mec="white", mew=2, zorder=6)
        self.fills = []                          # 칠한 넓이 (매 프레임 지우고 다시 칠함)
        self.info = style.info_box(av, 0.012, 0.46, fontsize=13)
        av.legend([Line2D([], [], color=style.CURVE, lw=3), Patch(facecolor=style.POSITIVE, alpha=0.45),
                   Patch(facecolor=style.NEGATIVE, alpha=0.45)],
                  [self.v_label, "넓이 + (앞으로 이동)", "넓이 − (뒤로 이동)"],
                  loc="upper left", fontsize=11.5, frameon=False, ncol=3, bbox_to_anchor=(0.0, 1.17))

    def _build_position_axes(self, s_range):
        """아래: 위치 그래프 (= 쌓인 넓이). 정답 위치 점선은 처음에 투명했다가 reveal 단계에서 나타난다."""
        self.axs = ax = self.fig.add_axes([0.08, 0.15, 0.88, 0.27], sharex=self.axv)   # 시간 축 공유
        ax.set_ylim(*s_range)
        ax.set_ylabel("위치 s (m)")
        ax.set_xlabel("시간 t (초)")
        ax.axhline(0, color=style.AXIS_LINE, lw=1.2, zorder=1)
        (self.s_trace,) = ax.plot([], [], color=style.TEXT, lw=2.6, zorder=4)              # 지금까지 쌓인 넓이
        (self.s_pt,) = ax.plot([], [], "o", color=style.TEXT, ms=9, mec="white", mew=2, zorder=6)
        (self.s_tan,) = ax.plot([], [], lw=3, zorder=5, solid_capstyle="round")            # 접선 조각
        (self.s_cursor,) = ax.plot([], [], color=style.TEXT, lw=1.3, ls=":", zorder=3)
        exact = self.s_exact if self.s_exact is not None else self.sg
        (self.s_exact_line,) = ax.plot(self.tg, exact, color=style.TANGENT, lw=2.4, ls="--", alpha=0, zorder=5)
        self.tan_note = ax.text(0, 0, "", fontsize=12, color=style.TEXT_2, ha="left", zorder=7)   # "접선 기울기 = v"
        ax.legend([Line2D([], [], color=style.TEXT, lw=2.6), Line2D([], [], color=style.TANGENT, lw=2.4, ls="--")],
                  ["쌓인 넓이 (수치 적분)", f"정답 {self.s_label}"], loc="upper left", fontsize=11.5,
                  frameon=False)

    # ================================================================== 프레임마다 바뀌는 값
    def _grid_index(self, name, p):
        """지금 프레임의 시각을 계산 격자의 번호로 바꾼다.

        안내 단계는 0초, 넓이 쌓기 단계는 멈춤을 포함해 시간이 흐르고, 그 뒤는 끝 시각.
        화면의 값이 미리 계산한 배열(tg, vg, sg)과 정확히 일치하도록 가장 가까운 격자점을 쓴다.
        """
        if name == "intro":
            t = 0.0
        elif name == "accumulate":
            t = paused_sweep(p, 0.0, self.t_end, self.stops, MOVE_SECONDS, PAUSE_SECONDS)
        else:
            t = self.t_end
        return int(round(t / self.t_end * (len(self.tg) - 1)))

    def draw(self, phase, p, frame):
        """한 프레임 그리기: 시각 정하기 → 넓이 칠하기 → 현재 시각 표시 → 접선 → 자동차 → 글자 → 값 기록."""
        name = phase.name
        k = self._grid_index(name, p)
        t, v, s = float(self.tg[k]), float(self.vg[k]), float(self.sg[k])   # 현재 시각, 속도, 쌓인 넓이(위치)
        started = name != "intro"
        color = style.sign_color(v)      # 속도 부호별 색: 앞으로 초록, 뒤로 빨강, 멈춤 노랑

        self._update_area(k, started)
        self._update_cursors(k, t, v, s, started)
        self._update_tangent(name, t, v, s, started, color)
        self._update_car(v, s, started, color)
        self.info.set_text(f"t = {t:.2f} 초\n속도 v = {v:+.2f} m/s\n쌓인 넓이 = {s:.2f} m")
        if name == "accumulate":
            self.caption.set_text(self._accumulate_caption(t, v))

        # 정답 위치 점선과 공식: reveal 단계에서 서서히 나타나고 outro에서 유지
        reveal = {"reveal": ease(p), "outro": 1.0}.get(name, 0.0)
        self.s_exact_line.set_alpha(reveal)
        style.set_box_alpha(self.formula, reveal)

        if started:
            exact = float(self.s_exact[k]) if self.s_exact is not None else s
            err = abs(s - exact)
            # 출발 직후처럼 정답 위치가 거의 0이면 상대오차가 의미 없이 커지므로 기록하지 않음(nan)
            self.record(frame, phase=name, t=t, velocity=v, area_numeric=s, position_exact=exact,
                        abs_error=err, rel_error=err / abs(exact) if abs(exact) > 1e-6 else float("nan"))

    def _update_area(self, k, started):
        """속도 그래프에서 0초부터 지금(k번째 시각)까지의 넓이를 칠한다. 양수 부분은 초록, 음수 부분은 빨강."""
        for coll in self.fills:          # 지난 프레임에 칠한 것을 지우고
            coll.remove()
        self.fills = []
        if started and k > 0:            # 새로 칠한다 (interpolate=True: 부호가 바뀌는 지점까지 정확히 칠함)
            tt, vv = self.tg[: k + 1], self.vg[: k + 1]
            self.fills.append(self.axv.fill_between(tt, 0, vv, where=vv >= 0, interpolate=True,
                                                    color=style.POSITIVE, alpha=0.45, lw=0, zorder=2))
            self.fills.append(self.axv.fill_between(tt, 0, vv, where=vv <= 0, interpolate=True,
                                                    color=style.NEGATIVE, alpha=0.45, lw=0, zorder=2))

    def _update_cursors(self, k, t, v, s, started):
        """현재 시각을 두 그래프에 세로 점선과 점으로 표시하고, 위치 그래프를 지금까지 그린다."""
        vy0, vy1 = self.axv.get_ylim()
        sy0, sy1 = self.axs.get_ylim()
        show = [t] * 2 if started else []
        self.v_cursor.set_data(show, [vy0, vy1] if started else [])
        self.s_cursor.set_data(show, [sy0, sy1] if started else [])
        self.v_pt.set_data([t] if started else [], [v] if started else [])
        self.s_trace.set_data(self.tg[: k + 1] if started else [], self.sg[: k + 1] if started else [])
        self.s_pt.set_data([t] if started else [], [s] if started else [])

    def _update_tangent(self, name, t, v, s, started, color):
        """위치 그래프 위 현재 점에 '기울기 = 지금 속도 v'인 접선 조각을 그린다 (s'(t) = v(t)를 보여 주는 핵심).

        접선 조각은 기울기와 상관없이 화면에서 같은 길이로 보이도록 dt를 보정한다 (장면②와 같은 방법).
        """
        if not started:
            self.s_tan.set_data([], [])
            self.tan_note.set_text("")
            self.s_tan.set_color(color)
            return
        dt = TANGENT_LENGTH * self.t_end / np.hypot(1.0, v * self.t_end / self.s_span * self.hw_ratio)
        self.s_tan.set_data([t - dt, t + dt], [s - v * dt, s + v * dt])   # 점 (t, s)를 지나고 기울기가 v인 직선
        self.s_tan.set_color(color)
        # 설명 글자 위치: 접선이 올라가면 아래쪽에, 내려가면 위쪽에 두어 선과 겹치지 않게 한다.
        below = v >= 0
        right_side = t < NOTE_SWITCH * self.t_end
        dx_note = (0.025 if right_side else -0.025) * self.t_end
        self.tan_note.set_position((t + dx_note, s + (-0.08 if below else 0.08) * self.s_span))
        self.tan_note.set_va("top" if below else "bottom")
        self.tan_note.set_ha("left" if right_side else "right")
        self.tan_note.set_text(f"접선 기울기 = v = {v:.2f}" if name == "accumulate" else "")

    def _update_car(self, v, s, started, color):
        """수직선 위 자동차: 위치 = 쌓인 넓이 s, 모양 = 속도 부호(앞으로 ▶ / 뒤로 ◀ / 멈춤 ●)."""
        self.car.set_data([s], [0])
        self.car.set_marker(CAR_MARKERS[style.sign_of(v)])
        self.car.set_color(color if started else style.CURVE)
        self.trail.set_data([0, s] if started else [], [0, 0] if started else [])   # 출발점(0)부터 현재 위치까지의 띠

    def _accumulate_caption(self, t, v):
        """넓이 쌓기 단계의 자막: 지금 속도에 따라 '멈춤 / 앞으로 / 뒤로' 설명을 고른다."""
        paused = any(abs(t - stop) < 1e-9 for stop in self.stops)       # 멈춤 지점에서 멈춰 있는 중인지
        if paused or (abs(v) < NEAR_STOP_SPEED and t > 0.1):            # t > 0.1: 출발 직후(속도 ≈ 0)는 제외
            return "속도 = 0 : 자동차가 멈춘 순간. 위치 그래프의 꼭대기 (접선이 수평)"
        if v >= 0:
            return "속도 > 0 : 초록 넓이가 쌓이는 만큼 앞으로 간다 → 위치 그래프가 올라간다"
        return "속도 < 0 : x축 아래(빨강) 넓이만큼 뒤로 간다 → 위치 그래프가 내려간다"
