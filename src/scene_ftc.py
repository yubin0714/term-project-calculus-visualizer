"""장면④ 속도 그래프의 넓이 = 이동 거리 (미적분의 기본정리).

위: 수직선 위를 움직이는 자동차의 위치
가운데: 속도 v(t) 그래프 아래 넓이를 0부터 t까지 칠해 나간다 (양수는 초록, 음수는 빨강).
아래: 지금까지 쌓인 넓이(누적 사다리꼴 적분) = 위치 s(t)를 그래프로 그린다.
     s(t) 위의 접선 기울기가 그 순간의 속도 v(t)와 같다는 것(s' = v)도 함께 보여 준다.
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
from functions import make_function, pretty
from numerics import cumulative_trapezoid
from scene_base import Scene
from style import Phase, ease

MOVE_SECONDS = 15.0
PAUSE_SECONDS = 1.8


class FTCScene(Scene):
    key = "ftc"
    title = "속도 그래프의 넓이 = 이동 거리 (미적분의 기본정리)"
    step = "④"

    def __init__(self, cfg, video_cfg):
        super().__init__(cfg, video_cfg)
        self.v = make_function(cfg["v"], var="t")
        self.t_end = float(cfg["t_end"])
        n = int(cfg.get("grid_points", 2001))
        self.tg = np.linspace(0.0, self.t_end, n)
        self.vg = self.v(self.tg)
        self.sg = cumulative_trapezoid(self.vg, self.tg)  # 화면의 위치 값 = 누적 넓이(수치 적분)
        if cfg.get("s"):
            s = make_function(cfg["s"], var="t")
            self.s_exact = s(self.tg) - s(0.0)
        else:
            self.s_exact = None
        self.v_label = cfg.get("v_label") or f"v(t) = {pretty(cfg['v'])}"
        self.s_label = cfg.get("s_label") or "s(t) = 넓이를 쌓은 값"
        # 속도가 0이 되는 순간(자동차가 멈춤)에서 잠시 멈춘다. t = 0 출발점은 제외
        self.stops = []
        for i in range(1, len(self.tg) - 1):
            crosses = self.vg[i] == 0 or self.vg[i - 1] * self.vg[i] < 0
            if crosses and (not self.stops or self.tg[i] - self.stops[-1] > 0.05):
                self.stops.append(float(self.tg[i]))

    def phases(self):
        return [
            Phase("intro", 3.5, "자동차의 속도 v(t)가 이렇게 변한다. 매 순간의 속도만 알 때, 자동차는 어디에 있을까?"),
            Phase("accumulate", MOVE_SECONDS + PAUSE_SECONDS * len(self.stops), ""),
            Phase("reveal", 5.0, "넓이를 쌓아 만든 그래프가 위치 s(t)이고, s(t)를 미분하면 다시 v(t). 미분과 적분은 서로 거꾸로 하는 계산이다!"),
            Phase("outro", 3.5, "적분 = 넓이를 쌓기 (속도 → 위치),  미분 = 기울기 구하기 (위치 → 속도)"),
        ]

    def _t_at(self, p):
        total = MOVE_SECONDS + PAUSE_SECONDS * len(self.stops)
        t, speed, last = p * total, self.t_end / MOVE_SECONDS, 0.0
        for stop in self.stops:
            move = (stop - last) / speed
            if t <= move:
                return last + t * speed
            t -= move
            if t <= PAUSE_SECONDS:
                return stop
            t -= PAUSE_SECONDS
            last = stop
        return min(self.t_end, last + t * speed)

    # ------------------------------------------------------------------ 그림 틀
    def build(self):
        fig = self.fig
        s_lo, s_hi = min(0.0, self.sg.min()), self.sg.max()
        s_pad = 0.12 * (s_hi - s_lo)

        # 위: 자동차가 달리는 수직선
        self.track = tr = fig.add_axes([0.08, 0.80, 0.88, 0.06])
        tr.set_xlim(s_lo - s_pad, s_hi + s_pad)
        tr.set_ylim(-1, 1)
        tr.set_yticks([])
        tr.grid(False)
        tr.spines["left"].set_visible(False)
        tr.axhline(0, color="#999999", lw=2, zorder=1)
        tr.tick_params(axis="x", labelsize=11)
        tr.set_xlabel("자동차 위치 (m)", fontsize=11, labelpad=1)
        (self.trail,) = tr.plot([], [], color=style.CURVE, lw=5, alpha=0.35, zorder=2, solid_capstyle="round")
        (self.car,) = tr.plot([0], [0], ">", ms=18, color=style.CURVE, mec="white", mew=1.5, zorder=3)

        # 가운데: 속도 그래프
        self.axv = av = fig.add_axes([0.08, 0.465, 0.88, 0.25])
        v_lo, v_hi = min(0.0, self.vg.min()), max(0.0, self.vg.max())
        v_pad = 0.15 * (v_hi - v_lo)
        av.set_xlim(0, self.t_end)
        av.set_ylim(v_lo - v_pad, v_hi + v_pad)
        av.axhline(0, color="#999999", lw=1.2, zorder=1)
        av.set_ylabel("속도 v (m/s)")
        av.tick_params(labelbottom=False)
        av.plot(self.tg, self.vg, color=style.CURVE, lw=3, zorder=4)
        (self.v_cursor,) = av.plot([], [], color=style.TEXT, lw=1.3, ls=":", zorder=3)
        (self.v_pt,) = av.plot([], [], "o", color=style.TEXT, ms=9, mec="white", mew=2, zorder=6)
        self.fills = []
        self.info = style.info_box(av, 0.012, 0.46, fontsize=13)
        av.legend([Line2D([], [], color=style.CURVE, lw=3), Patch(facecolor=style.POSITIVE, alpha=0.45),
                   Patch(facecolor=style.NEGATIVE, alpha=0.45)],
                  [self.v_label, "넓이 + (앞으로 이동)", "넓이 − (뒤로 이동)"],
                  loc="upper left", fontsize=11.5, frameon=False, ncol=3, bbox_to_anchor=(0.0, 1.17))

        # 아래: 위치 그래프 (= 쌓인 넓이)
        self.axs = ax = fig.add_axes([0.08, 0.15, 0.88, 0.27], sharex=av)
        ax.set_ylim(s_lo - s_pad, s_hi + s_pad)
        ax.set_ylabel("위치 s (m)")
        ax.set_xlabel("시간 t (초)")
        ax.axhline(0, color="#999999", lw=1.2, zorder=1)
        (self.s_trace,) = ax.plot([], [], color=style.TEXT, lw=2.6, zorder=4)
        (self.s_pt,) = ax.plot([], [], "o", color=style.TEXT, ms=9, mec="white", mew=2, zorder=6)
        (self.s_tan,) = ax.plot([], [], lw=3, zorder=5, solid_capstyle="round")
        (self.s_cursor,) = ax.plot([], [], color=style.TEXT, lw=1.3, ls=":", zorder=3)
        exact = self.s_exact if self.s_exact is not None else self.sg
        (self.s_exact_line,) = ax.plot(self.tg, exact, color=style.TANGENT, lw=2.4, ls="--", alpha=0, zorder=5)
        self.tan_note = ax.text(0, 0, "", fontsize=12, color=style.TEXT_2, ha="left", zorder=7)
        ax.legend([Line2D([], [], color=style.TEXT, lw=2.6), Line2D([], [], color=style.TANGENT, lw=2.4, ls="--")],
                  ["쌓인 넓이 (수치 적분)", f"정답 {self.s_label}"], loc="upper left", fontsize=11.5,
                  frameon=False)
        self.formula = fig.text(
            0.79, 0.215, r"$s(t)=\int_0^{\,t} v(u)\,du \quad\Leftrightarrow\quad s\,'(t)=v(t)$",
            fontsize=17, ha="center", va="center", color=style.TEXT, alpha=0,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1eefc", edgecolor=style.TANGENT, alpha=0),
        )
        box = ax.get_position()
        self.hw_ratio = (box.height * self.size[1]) / (box.width * self.size[0])
        self.s_span = ax.get_ylim()[1] - ax.get_ylim()[0]

    # ------------------------------------------------------------------ 프레임 갱신
    def draw(self, phase, p, frame):
        name = phase.name
        if name == "intro":
            t = 0.0
        elif name == "accumulate":
            t = self._t_at(p)
        else:
            t = self.t_end
        k = int(round(t / self.t_end * (len(self.tg) - 1)))  # 계산 격자에 맞춘 시각
        t, v, s = float(self.tg[k]), float(self.vg[k]), float(self.sg[k])
        started = name != "intro"

        for coll in self.fills:
            coll.remove()
        self.fills = []
        if started and k > 0:
            tt, vv = self.tg[: k + 1], self.vg[: k + 1]
            self.fills.append(self.axv.fill_between(tt, 0, vv, where=vv >= 0, interpolate=True,
                                                    color=style.POSITIVE, alpha=0.45, lw=0, zorder=2))
            self.fills.append(self.axv.fill_between(tt, 0, vv, where=vv <= 0, interpolate=True,
                                                    color=style.NEGATIVE, alpha=0.45, lw=0, zorder=2))
        vy0, vy1 = self.axv.get_ylim()
        sy0, sy1 = self.axs.get_ylim()
        show = [t] * 2 if started else []
        self.v_cursor.set_data(show, [vy0, vy1] if started else [])
        self.s_cursor.set_data(show, [sy0, sy1] if started else [])
        self.v_pt.set_data([t] if started else [], [v] if started else [])
        self.s_trace.set_data(self.tg[: k + 1] if started else [], self.sg[: k + 1] if started else [])
        self.s_pt.set_data([t] if started else [], [s] if started else [])

        # 위치 그래프의 접선: 기울기 = 지금 속도 v(t)
        color = style.POSITIVE if v > 1e-3 else (style.NEGATIVE if v < -1e-3 else style.HIGHLIGHT)
        dt = 0.07 * self.t_end / np.hypot(1.0, v * self.t_end / self.s_span * self.hw_ratio)
        if started:
            self.s_tan.set_data([t - dt, t + dt], [s - v * dt, s + v * dt])
            # 접선이 올라가면 오른쪽 아래에, 내려가면 오른쪽 위에 글씨를 둔다
            below = v >= 0
            right_side = t < 0.72 * self.t_end  # 오른쪽 끝 근처에서는 글씨를 왼쪽에
            dx_note = (0.025 if right_side else -0.025) * self.t_end
            self.tan_note.set_position((t + dx_note, s + (-0.08 if below else 0.08) * self.s_span))
            self.tan_note.set_va("top" if below else "bottom")
            self.tan_note.set_ha("left" if right_side else "right")
            self.tan_note.set_text(f"접선 기울기 = v = {v:.2f}" if name == "accumulate" else "")
        else:
            self.s_tan.set_data([], [])
            self.tan_note.set_text("")
        self.s_tan.set_color(color)

        # 자동차
        self.car.set_data([s], [0])
        self.car.set_marker(">" if v > 1e-3 else ("<" if v < -1e-3 else "o"))
        self.car.set_color(color if started else style.CURVE)
        self.trail.set_data([0, s] if started else [], [0, 0] if started else [])

        self.info.set_text(f"t = {t:.2f} 초\n속도 v = {v:+.2f} m/s\n쌓인 넓이 = {s:.2f} m")

        if name == "accumulate":
            paused = any(abs(t - stop) < 1e-9 for stop in self.stops)
            if paused or (abs(v) < 0.05 and t > 0.1):
                text = "속도 = 0 : 자동차가 멈춘 순간. 위치 그래프의 꼭대기 (접선이 수평)"
            elif v >= 0:
                text = "속도 > 0 : 초록 넓이가 쌓이는 만큼 앞으로 간다 → 위치 그래프가 올라간다"
            else:
                text = "속도 < 0 : x축 아래(빨강) 넓이만큼 뒤로 간다 → 위치 그래프가 내려간다"
            self.caption.set_text(text)

        reveal = {"reveal": ease(p), "outro": 1.0}.get(name, 0.0)
        self.s_exact_line.set_alpha(reveal)
        self.formula.set_alpha(reveal)
        self.formula.get_bbox_patch().set_alpha(reveal)

        if started:
            exact = float(self.s_exact[k]) if self.s_exact is not None else s
            err = abs(s - exact)
            self.record(frame, phase=name, t=t, velocity=v, area_numeric=s, position_exact=exact,
                        abs_error=err, rel_error=err / abs(exact) if abs(exact) > 1e-6 else float("nan"))
