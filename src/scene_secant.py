"""장면① 할선이 접선이 되는 과정 (미분계수의 정의).

점 P(a, f(a))와 Q(a+h, f(a+h))를 잇는 할선의 기울기 Δy/Δx를 전진 차분으로 계산하고,
h를 h_start -> h_end로 줄이면서 기울기가 f'(a)에 다가가는 모습을 보여 준다.
마지막에 P 근처를 확대해 '곡선이 직선(접선)처럼 보인다'는 국소 선형성을 보여 준다.
"""
import numpy as np
from matplotlib.lines import Line2D

import style
from functions import make_function, pretty
from numerics import central_diff, forward_diff
from scene_base import Scene
from style import Phase, ease


def auto_range(f, lo, hi, pad=0.12):
    ys = f(np.linspace(lo, hi, 400))
    span = ys.max() - ys.min() or 1.0
    return ys.min() - pad * span, ys.max() + pad * span


class SecantScene(Scene):
    key = "secant"
    title = "할선이 접선이 되는 순간"
    step = "①"

    def __init__(self, cfg, video_cfg):
        super().__init__(cfg, video_cfg)
        self.f = make_function(cfg["f"])
        self.a = float(cfg["a"])
        self.fa = float(self.f(self.a))
        if cfg.get("df"):
            self.exact = float(make_function(cfg["df"])(self.a))
        else:  # 도함수를 모르면 아주 작은 h의 중앙 차분을 기준값으로 사용
            self.exact = float(central_diff(self.f, self.a, 1e-5))
        self.h_start = float(cfg["h_start"])
        self.h_end = float(cfg["h_end"])
        self.h_table = [float(h) for h in cfg["h_table"]]
        self.label = cfg.get("label") or f"f(x) = {pretty(cfg['f'])}"
        self.xr = tuple(cfg.get("x_range") or (self.a - 1.5, self.a + self.h_start + 1.0))
        self.yr = tuple(cfg.get("y_range") or auto_range(self.f, *self.xr))
        self.zoom = float(cfg.get("zoom_factor", 40))

    def phases(self):
        a_txt = f"{self.a:g}"
        return [
            Phase("intro", 3.5, f"곡선 위의 점 P에서 '기울기'를 구하고 싶다. 하지만 곡선은 휘어 있어서 기울기를 바로 잴 수 없다."),
            Phase("secant", 3.5, "점 Q를 하나 더 찍으면, 두 점을 잇는 직선(할선)의 기울기 Δy/Δx는 계산할 수 있다."),
            Phase("shrink", 12.0, "Q를 P 쪽으로 옮겨 간격 h를 줄이면, 할선의 기울기가 어떤 값으로 다가간다. (오른쪽 표)"),
            Phase("tangent", 4.5, f"h → 0 이면 할선은 접선이 되고, 그 기울기 {self._fmt(self.exact)}가 x = {a_txt}에서의 미분계수 f′({a_txt})이다."),
            Phase("zoom", 6.5, "P 근처를 크게 확대하면 곡선과 접선이 거의 겹친다. 아주 좁게 보면 곡선도 직선처럼 보인다!"),
            Phase("outro", 4.0, "미분계수 = 간격 h를 0으로 보낼 때 할선 기울기의 극한"),
        ]

    @staticmethod
    def _fmt(v):
        return f"{v:g}" if abs(v - round(v)) < 1e-9 else f"{v:.4f}"

    # ------------------------------------------------------------------ 그림 틀
    def build(self):
        fig = self.fig
        self.ax = ax = fig.add_axes([0.06, 0.17, 0.57, 0.70])
        ax.set_xlim(*self.xr)
        ax.set_ylim(*self.yr)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        (self.curve,) = ax.plot([], [], color=style.CURVE, lw=3, label=self.label, zorder=3)
        (self.secant,) = ax.plot([], [], color=style.SECANT, lw=2.2, label="할선 (P와 Q를 잇는 직선)", zorder=4)
        (self.tangent,) = ax.plot([], [], color=style.TANGENT, lw=2.6, label="접선", zorder=5, alpha=0)
        (self.dx_line,) = ax.plot([], [], color=style.TEXT_2, lw=1.5, ls="--", zorder=4)
        (self.dy_line,) = ax.plot([], [], color=style.TEXT_2, lw=1.5, ls="--", zorder=4)
        self.dx_text = ax.text(0, 0, "", ha="center", va="top", fontsize=14, color=style.TEXT_2)
        self.dy_text = ax.text(0, 0, "", ha="left", va="center", fontsize=14, color=style.TEXT_2)
        (self.p_dot,) = ax.plot([self.a], [self.fa], "o", color=style.TEXT, ms=10, zorder=7,
                                mec="white", mew=2)
        (self.q_dot,) = ax.plot([], [], "o", color=style.SECANT, ms=10, zorder=7, mec="white", mew=2)
        self.p_text = ax.text(self.a, self.fa, f"  P({self.a:g}, {self.fa:g})", fontsize=15, fontweight="bold",
                              va="top", ha="left", color=style.TEXT, zorder=8)
        self.q_text = ax.text(0, 0, "", fontsize=15, fontweight="bold", va="bottom", ha="right",
                              color=style.SECANT, zorder=8)
        handles = [Line2D([], [], color=style.CURVE, lw=3), Line2D([], [], color=style.SECANT, lw=2.2),
                   Line2D([], [], color=style.TANGENT, lw=2.6)]
        ax.legend(handles, [self.label, "할선 (P와 Q를 잇는 직선)", "접선 (P에서 곡선에 딱 붙는 직선)"],
                  loc="upper left", fontsize=12, frameon=False)
        self.info = style.info_box(ax, 0.03, 0.72)

        # 오른쪽: h와 할선 기울기 표
        self.tab = tab = fig.add_axes([0.67, 0.17, 0.30, 0.70])
        tab.axis("off")
        tab.set_xlim(0, 1)
        tab.set_ylim(0, 1)
        tab.set_autoscale_on(False)
        tab.text(0.02, 0.97, "h를 줄여 보면…", fontsize=17, fontweight="bold", color=style.TEXT, va="top")
        tab.text(0.06, 0.86, "간격 h", fontsize=15, fontweight="bold", color=style.TEXT_2)
        tab.text(0.52, 0.86, "할선 기울기", fontsize=15, fontweight="bold", color=style.TEXT_2)
        tab.plot([0.02, 0.98], [0.84, 0.84], color="#cccccc", lw=1)
        self.rows = []
        for i, h in enumerate(self.h_table):
            y = 0.77 - i * 0.085
            slope = float(forward_diff(self.f, self.a, h))
            t1 = tab.text(0.06, y, f"{h:g}", fontsize=16, color=style.TEXT, alpha=0)
            t2 = tab.text(0.52, y, f"{slope:.4f}", fontsize=16, color=style.SECANT, alpha=0)
            self.rows.append((h, t1, t2))
        y_lim = 0.77 - len(self.h_table) * 0.085
        self.limit_row = (
            tab.text(0.06, y_lim, "→ 0", fontsize=17, fontweight="bold", color=style.TANGENT, alpha=0),
            tab.text(0.52, y_lim, f"→ {self._fmt(self.exact)}", fontsize=17, fontweight="bold",
                     color=style.TANGENT, alpha=0),
        )
        self.formula = tab.text(
            0.5, 0.06, r"$f\,'(a)=\lim_{h\to 0}\ \dfrac{f(a+h)-f(a)}{h}$", fontsize=19, ha="center",
            va="center", color=style.TEXT, alpha=0,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1eefc", edgecolor=style.TANGENT, alpha=0),
        )

    # ------------------------------------------------------------------ 프레임 갱신
    def _view(self, zoom_p):
        """확대 진행도 zoom_p(0~1)에 따른 보기 범위: 중심은 P로, 폭은 1/zoom로."""
        k = self.zoom ** (-ease(zoom_p))
        cx0, cy0 = np.mean(self.xr), np.mean(self.yr)
        w, hgt = (self.xr[1] - self.xr[0]) / 2, (self.yr[1] - self.yr[0]) / 2
        e = ease(zoom_p)
        cx, cy = cx0 + (self.a - cx0) * e, cy0 + (self.fa - cy0) * e
        return (cx - w * k, cx + w * k), (cy - hgt * k, cy + hgt * k)

    def _current_h(self, phase, p):
        if phase.name in ("intro", "secant"):
            return self.h_start
        if phase.name == "shrink":
            # 로그 눈금으로 일정하게 줄인다: 1.5 -> 0.15 -> 0.015 ...
            return self.h_start * (self.h_end / self.h_start) ** ease(p)
        return self.h_end

    def draw(self, phase, p, frame):
        name = phase.name
        zoom_p = p if name == "zoom" else (1.0 if name == "outro" else 0.0)
        (x0, x1), (y0, y1) = self._view(zoom_p)
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)
        xs = np.linspace(x0, x1, 600)
        self.curve.set_data(xs, self.f(xs))

        h = self._current_h(phase, p)
        qx, qy = self.a + h, float(self.f(self.a + h))
        slope = float(forward_diff(self.f, self.a, h))  # 할선 기울기 = 전진 차분

        # 할선·Q점: secant 단계에서 나타나고 tangent 단계에서 사라진다
        if name == "intro":
            sec_alpha = 0.0
        elif name == "secant":
            sec_alpha = ease(p * 2)
        elif name == "tangent":
            sec_alpha = 1.0 - ease(p)
        elif name in ("zoom", "outro"):
            sec_alpha = 0.0
        else:
            sec_alpha = 1.0
        self.secant.set_data(xs, self.fa + slope * (xs - self.a))
        self.secant.set_alpha(sec_alpha)
        self.q_dot.set_data([qx], [qy])
        self.q_dot.set_alpha(sec_alpha)
        self.q_text.set_position((qx, qy))
        self.q_text.set_text("Q  " if sec_alpha > 0 else "")
        self.q_text.set_alpha(sec_alpha)

        # Δx, Δy 표시: 간격이 화면 폭에 비해 충분히 클 때만 보인다
        width = x1 - x0
        tri_alpha = sec_alpha * min(1.0, max(0.0, (h / width - 0.03) / 0.05))
        self.dx_line.set_data([self.a, qx], [self.fa, self.fa])
        self.dy_line.set_data([qx, qx], [self.fa, qy])
        for artist in (self.dx_line, self.dy_line, self.dx_text, self.dy_text):
            artist.set_alpha(tri_alpha)
        self.dx_text.set_position(((self.a + qx) / 2, self.fa - 0.015 * (y1 - y0)))
        self.dx_text.set_text(f"Δx = h = {h:.3f}")
        self.dy_text.set_position((qx + 0.01 * width, (self.fa + qy) / 2))
        self.dy_text.set_text(f" Δy = {qy - self.fa:.3f}")

        # 접선
        tan_alpha = {"tangent": ease(p), "zoom": 1.0, "outro": 1.0}.get(name, 0.0)
        self.tangent.set_data(xs, self.fa + self.exact * (xs - self.a))
        self.tangent.set_alpha(tan_alpha)

        # 수치 상자
        if name == "intro":
            self.info.set_text(f"P({self.a:g}, {self.fa:g})에서의 기울기 = ?")
        elif name in ("secant", "shrink"):
            self.info.set_text(f"간격  h = {h:.4f}\n할선 기울기  Δy/Δx = {slope:.4f}")
        else:
            self.info.set_text(f"h → 0\n접선 기울기  f′({self.a:g}) = {self._fmt(self.exact)}")
        self.info.set_color(style.TANGENT if name in ("tangent", "zoom", "outro") else style.TEXT)

        # 오른쪽 표: h가 표의 값을 지나면 그 줄이 나타난다
        shown = name in ("shrink", "tangent", "zoom", "outro")
        for h_row, t1, t2 in self.rows:
            visible = shown and h <= h_row * (1 + 1e-9)
            t1.set_alpha(1.0 if visible else 0.0)
            t2.set_alpha(1.0 if visible else 0.0)
        lim_alpha = tan_alpha
        for t in self.limit_row:
            t.set_alpha(lim_alpha)
        self.formula.set_alpha(lim_alpha)
        self.formula.get_bbox_patch().set_alpha(lim_alpha)

        if name in ("secant", "shrink", "tangent", "zoom", "outro"):
            err = abs(slope - self.exact)
            self.record(frame, phase=name, h=h, secant_slope=slope, exact_slope=self.exact,
                        abs_error=err, rel_error=err / abs(self.exact) if self.exact else err)
