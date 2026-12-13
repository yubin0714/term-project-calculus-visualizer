"""장면① 할선이 접선이 되는 순간 (미분계수의 정의).

보여 주는 것
  - 곡선 위의 점 P(a, f(a))와 Q(a+h, f(a+h))를 잇는 직선(할선)의 기울기 Δy/Δx
  - 간격 h를 1.5 → 0.001로 줄이면 할선 기울기가 어떤 값(f'(a))으로 다가가는 모습
  - h → 0 이면 할선이 접선이 되고, 그 기울기가 미분계수 f'(a)라는 결론
  - 마지막에 P 근처를 40배 확대하면 곡선과 접선이 거의 겹친다 (국소 선형성)

할선 기울기 = numerics.forward_diff (전진 차분).  교과서의 미분계수 정의식과 같은 식이라
학생이 화면의 숫자를 직접 계산해 확인할 수 있다.  예) f(x) = x², a = 1 이면 기울기 = 2 + h

화면 구성: 왼쪽 = 곡선·할선·접선 그래프,  오른쪽 = h와 할선 기울기 표
"""
import numpy as np
from matplotlib.lines import Line2D

import style
from functions import make_function, pretty
from numerics import central_diff, forward_diff
from scene_base import Scene
from style import Phase, ease

# 설정 파일에 도함수(df)가 없을 때 정답 대신 쓸 기준 기울기를 구하는 아주 작은 간격
REFERENCE_H = 1e-5
# Δx·Δy 표시를 보여 줄지 정하는 기준: 간격 h가 화면 폭의 3%보다 작아지면 사라지기 시작해
# 8%(= 3% + 5%) 이상일 때 완전히 보인다. 간격이 너무 좁으면 글자가 겹치기 때문이다.
DELTA_FADE_START = 0.03
DELTA_FADE_WIDTH = 0.05
# 오른쪽 표의 줄 위치 (표 영역 안의 비율): 첫 줄의 높이와 줄 간격
TABLE_TOP = 0.77
TABLE_ROW_GAP = 0.085


def auto_range(f, lo, hi, pad=0.12):
    """x 구간 [lo, hi]에서 곡선이 화면에 다 들어오도록 y 범위를 정한다 (위아래로 12% 여유)."""
    ys = f(np.linspace(lo, hi, 400))
    span = ys.max() - ys.min() or 1.0     # 상수 함수라 폭이 0이면 1로
    return ys.min() - pad * span, ys.max() + pad * span


class SecantScene(Scene):
    key = "secant"
    title = "할선이 접선이 되는 순간"
    step = "①"

    def __init__(self, cfg, video_cfg):
        """설정(data/scenes.json 의 "secant")을 읽어 계산에 필요한 값을 준비한다."""
        super().__init__(cfg, video_cfg)
        self.f = make_function(cfg["f"])          # 곡선 함수 (기본: x²)
        self.a = float(cfg["a"])                   # 기울기를 구할 점의 x 좌표 (기본: 1)
        self.fa = float(self.f(self.a))            # 점 P의 y 좌표 f(a)
        if cfg.get("df"):                          # 도함수를 알면 그 값이 정답 기울기 (2x → 2)
            self.exact = float(make_function(cfg["df"])(self.a))
        else:                                      # 모르면(--func 사용 시) 아주 작은 h의 중앙 차분을 기준값으로
            self.exact = float(central_diff(self.f, self.a, REFERENCE_H))
        self.h_start = float(cfg["h_start"])       # 처음 간격 (1.5)
        self.h_end = float(cfg["h_end"])           # 마지막 간격 (0.001)
        self.h_table = [float(h) for h in cfg["h_table"]]   # 오른쪽 표에 보여 줄 h 값들
        self.label = cfg.get("label") or f"f(x) = {pretty(cfg['f'])}"
        # 화면 범위: 설정에 없으면 P 왼쪽 1.5부터 처음 Q 오른쪽 1.0까지, y는 곡선에 맞춰 자동
        self.xr = tuple(cfg.get("x_range") or (self.a - 1.5, self.a + self.h_start + 1.0))
        self.yr = tuple(cfg.get("y_range") or auto_range(self.f, *self.xr))
        self.zoom = float(cfg.get("zoom_factor", 40))       # 마지막에 확대할 배율

    def phases(self):
        """6단계: 질문 → 할선 등장 → h 줄이기 → 접선으로 → 확대 → 정리 (총 34초)."""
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
        """정수에 가까우면 '2'처럼, 아니면 소수 넷째 자리까지 표시한다."""
        return f"{v:g}" if abs(v - round(v)) < 1e-9 else f"{v:.4f}"

    # ================================================================== 그림 틀 (처음 한 번)
    def build(self):
        """왼쪽 그래프와 오른쪽 표를 만든다. 처음에 안 보여야 하는 것은 투명(alpha=0)으로 만들어 둔다."""
        self._build_graph()
        self._build_table()

    def _build_graph(self):
        """왼쪽: 곡선, 할선, 접선, Δx·Δy 점선, 점 P·Q, 범례, 수치 상자."""
        self.ax = ax = self.fig.add_axes([0.06, 0.17, 0.57, 0.70])   # [왼쪽, 아래, 폭, 높이] (그림 전체 대비 비율)
        ax.set_xlim(*self.xr)
        ax.set_ylim(*self.yr)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        # 데이터가 빈 선들을 먼저 만들어 두고, draw()에서 set_data로 좌표를 채운다. zorder가 클수록 위에 그려진다.
        (self.curve,) = ax.plot([], [], color=style.CURVE, lw=3, label=self.label, zorder=3)
        (self.secant,) = ax.plot([], [], color=style.SECANT, lw=2.2, zorder=4)
        (self.tangent,) = ax.plot([], [], color=style.TANGENT, lw=2.6, zorder=5, alpha=0)
        (self.dx_line,) = ax.plot([], [], color=style.TEXT_2, lw=1.5, ls="--", zorder=4)   # Δx 가로 점선
        (self.dy_line,) = ax.plot([], [], color=style.TEXT_2, lw=1.5, ls="--", zorder=4)   # Δy 세로 점선
        self.dx_text = ax.text(0, 0, "", ha="center", va="top", fontsize=14, color=style.TEXT_2)
        self.dy_text = ax.text(0, 0, "", ha="left", va="center", fontsize=14, color=style.TEXT_2)
        (self.p_dot,) = ax.plot([self.a], [self.fa], "o", color=style.TEXT, ms=10, zorder=7, mec="white", mew=2)
        (self.q_dot,) = ax.plot([], [], "o", color=style.SECANT, ms=10, zorder=7, mec="white", mew=2)
        self.p_text = ax.text(self.a, self.fa, f"  P({self.a:g}, {self.fa:g})", fontsize=15, fontweight="bold",
                              va="top", ha="left", color=style.TEXT, zorder=8)
        self.q_text = ax.text(0, 0, "", fontsize=15, fontweight="bold", va="bottom", ha="right",
                              color=style.SECANT, zorder=8)
        # 접선은 처음에 투명하므로, 범례에는 따로 만든 '보이는' 선 모양(Line2D)을 넣는다.
        handles = [Line2D([], [], color=style.CURVE, lw=3), Line2D([], [], color=style.SECANT, lw=2.2),
                   Line2D([], [], color=style.TANGENT, lw=2.6)]
        ax.legend(handles, [self.label, "할선 (P와 Q를 잇는 직선)", "접선 (P에서 곡선에 딱 붙는 직선)"],
                  loc="upper left", fontsize=12, frameon=False)
        self.info = style.info_box(ax, 0.03, 0.72)

    def _build_table(self):
        """오른쪽: h와 할선 기울기 표. 값은 미리 계산해 두고 투명하게 숨겼다가 h가 지나가면 보이게 한다."""
        self.tab = tab = self.fig.add_axes([0.67, 0.17, 0.30, 0.70])
        tab.axis("off")                    # 표 영역은 축·눈금 없이 글자만
        tab.set_xlim(0, 1)                 # 글자 위치를 0~1 비율로 쓰기 위해 범위 고정
        tab.set_ylim(0, 1)
        tab.set_autoscale_on(False)        # 선을 그려도 범위가 자동으로 바뀌지 않게
        tab.text(0.02, 0.97, "h를 줄여 보면…", fontsize=17, fontweight="bold", color=style.TEXT, va="top")
        tab.text(0.06, 0.86, "간격 h", fontsize=15, fontweight="bold", color=style.TEXT_2)
        tab.text(0.52, 0.86, "할선 기울기", fontsize=15, fontweight="bold", color=style.TEXT_2)
        tab.plot([0.02, 0.98], [0.84, 0.84], color="#cccccc", lw=1)   # 머리글 아래 구분선

        # 표의 각 줄: (h 값, h 글자, 기울기 글자). 기울기는 전진 차분으로 미리 계산한다.
        self.rows = []
        for i, h in enumerate(self.h_table):
            y = TABLE_TOP - i * TABLE_ROW_GAP
            slope = float(forward_diff(self.f, self.a, h))
            t1 = tab.text(0.06, y, f"{h:g}", fontsize=16, color=style.TEXT, alpha=0)
            t2 = tab.text(0.52, y, f"{slope:.4f}", fontsize=16, color=style.SECANT, alpha=0)
            self.rows.append((h, t1, t2))

        # 마지막 줄 "h → 0  |  → 정답 기울기" 와 미분계수 정의 공식 (접선 단계에서 나타남)
        y_lim = TABLE_TOP - len(self.h_table) * TABLE_ROW_GAP
        self.limit_row = (
            tab.text(0.06, y_lim, "→ 0", fontsize=17, fontweight="bold", color=style.TANGENT, alpha=0),
            tab.text(0.52, y_lim, f"→ {self._fmt(self.exact)}", fontsize=17, fontweight="bold",
                     color=style.TANGENT, alpha=0),
        )
        self.formula = tab.text(
            0.5, 0.06, r"$f\,'(a)=\lim_{h\to 0}\ \dfrac{f(a+h)-f(a)}{h}$", fontsize=19, ha="center",
            va="center", color=style.TEXT, alpha=0, bbox=style.formula_bbox(),
        )

    # ================================================================== 프레임마다 바뀌는 값
    def _view(self, zoom_p):
        """확대 진행도 zoom_p(0~1)에 따른 화면 범위를 돌려준다.

        화면 폭은 1 → 1/zoom(= 1/40)로 줄고, 화면 중심은 원래 중심에서 점 P로 옮겨 간다.
        반환값: ((x 최소, x 최대), (y 최소, y 최대))
        """
        e = ease(zoom_p)
        k = self.zoom ** (-e)                                            # 현재 배율의 역수 (1 → 1/40)
        cx0, cy0 = np.mean(self.xr), np.mean(self.yr)                    # 원래 화면 중심
        w, hgt = (self.xr[1] - self.xr[0]) / 2, (self.yr[1] - self.yr[0]) / 2   # 원래 화면의 반폭·반높이
        cx, cy = cx0 + (self.a - cx0) * e, cy0 + (self.fa - cy0) * e     # 중심을 P 쪽으로 e만큼 이동
        return (cx - w * k, cx + w * k), (cy - hgt * k, cy + hgt * k)

    def _current_h(self, phase, p):
        """지금 프레임의 간격 h.

        shrink 단계에서는 h = h_start × (h_end / h_start)^ease(p) 로 줄인다.
        → p = 0 이면 1.5, p = 1 이면 0.001이고, 같은 시간마다 같은 '비율'로 줄어든다 (로그 눈금).
          일정한 속도로 빼면 0.1 이하 구간이 순식간에 지나가서 극한에 다가가는 모습이 안 보이기 때문이다.
        """
        if phase.name in ("intro", "secant"):
            return self.h_start
        if phase.name == "shrink":
            return self.h_start * (self.h_end / self.h_start) ** ease(p)
        return self.h_end

    @staticmethod
    def _secant_alpha(name, p):
        """할선·점 Q의 투명도: secant 단계에서 나타나고, tangent 단계에서 사라진다."""
        if name == "secant":
            return ease(p * 2)          # 단계의 앞 절반 동안 서서히 나타남
        if name == "shrink":
            return 1.0
        if name == "tangent":
            return 1.0 - ease(p)        # 접선이 나타나는 동안 서서히 사라짐
        return 0.0                      # intro, zoom, outro 에서는 보이지 않음

    def draw(self, phase, p, frame):
        """한 프레임 그리기: 화면 범위 → 할선 → Δx·Δy → 접선 → 수치 상자 → 표 → 값 기록."""
        name = phase.name
        # zoom 단계에서만 확대가 진행되고, outro에서는 확대된 상태를 유지한다.
        zoom_p = p if name == "zoom" else (1.0 if name == "outro" else 0.0)
        (x0, x1), (y0, y1) = self._view(zoom_p)
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)
        xs = np.linspace(x0, x1, 600)                 # 현재 화면 범위에서 곡선을 그릴 x 좌표
        self.curve.set_data(xs, self.f(xs))

        h = self._current_h(phase, p)
        slope = float(forward_diff(self.f, self.a, h))   # ★ 할선 기울기 = 전진 차분 (f(a+h) - f(a)) / h
        sec_alpha = self._secant_alpha(name, p)

        self._update_secant(xs, h, slope, sec_alpha)
        self._update_deltas(h, sec_alpha, x1 - x0, y1 - y0)
        tan_alpha = {"tangent": ease(p), "zoom": 1.0, "outro": 1.0}.get(name, 0.0)
        self.tangent.set_data(xs, self.fa + self.exact * (xs - self.a))   # 접선: 기울기가 정답인 직선
        self.tangent.set_alpha(tan_alpha)
        self._update_info(name, h, slope)
        self._update_table(name, h, tan_alpha)

        # 화면에 할선 기울기가 표시되는 단계부터 값을 기록 (검증용 CSV)
        if name != "intro":
            err = abs(slope - self.exact)
            self.record(frame, phase=name, h=h, secant_slope=slope, exact_slope=self.exact,
                        abs_error=err, rel_error=err / abs(self.exact) if self.exact else err)

    def _update_secant(self, xs, h, slope, alpha):
        """할선(P를 지나고 기울기가 slope인 직선)과 점 Q(a+h, f(a+h))를 그린다."""
        qx, qy = self.a + h, float(self.f(self.a + h))
        self.secant.set_data(xs, self.fa + slope * (xs - self.a))   # 직선의 방정식 y = f(a) + 기울기 × (x - a)
        self.secant.set_alpha(alpha)
        self.q_dot.set_data([qx], [qy])
        self.q_dot.set_alpha(alpha)
        self.q_text.set_position((qx, qy))
        self.q_text.set_text("Q  " if alpha > 0 else "")
        self.q_text.set_alpha(alpha)

    def _update_deltas(self, h, sec_alpha, width, height):
        """Δx(가로 간격)와 Δy(세로 차이)를 점선과 글자로 표시한다.

        간격 h가 화면 폭에 비해 작아지면 글자가 겹치므로 서서히 사라지게 한다.
        """
        qx, qy = self.a + h, float(self.f(self.a + h))
        ratio = h / width                                      # 화면 폭 대비 간격의 비율
        tri_alpha = sec_alpha * min(1.0, max(0.0, (ratio - DELTA_FADE_START) / DELTA_FADE_WIDTH))
        self.dx_line.set_data([self.a, qx], [self.fa, self.fa])     # P에서 오른쪽으로 h만큼
        self.dy_line.set_data([qx, qx], [self.fa, qy])              # 그 끝에서 Q까지 위로
        for artist in (self.dx_line, self.dy_line, self.dx_text, self.dy_text):
            artist.set_alpha(tri_alpha)
        self.dx_text.set_position(((self.a + qx) / 2, self.fa - 0.015 * height))
        self.dx_text.set_text(f"Δx = h = {h:.3f}")
        self.dy_text.set_position((qx + 0.01 * width, (self.fa + qy) / 2))
        self.dy_text.set_text(f" Δy = {qy - self.fa:.3f}")

    def _update_info(self, name, h, slope):
        """왼쪽 수치 상자: 질문 → 현재 h와 할선 기울기 → 접선 기울기(정답) 순서로 바뀐다."""
        if name == "intro":
            self.info.set_text(f"P({self.a:g}, {self.fa:g})에서의 기울기 = ?")
        elif name in ("secant", "shrink"):
            self.info.set_text(f"간격  h = {h:.4f}\n할선 기울기  Δy/Δx = {slope:.4f}")
        else:
            self.info.set_text(f"h → 0\n접선 기울기  f′({self.a:g}) = {self._fmt(self.exact)}")
        self.info.set_color(style.TANGENT if name in ("tangent", "zoom", "outro") else style.TEXT)

    def _update_table(self, name, h, tan_alpha):
        """오른쪽 표: 현재 h가 그 줄의 h 이하로 줄어들면 그 줄을 보여 준다 → h가 줄면서 표가 한 줄씩 채워진다."""
        shown = name in ("shrink", "tangent", "zoom", "outro")
        for h_row, t1, t2 in self.rows:
            visible = shown and h <= h_row * (1 + 1e-9)    # 1e-9: 부동소수점 비교 여유 (h가 정확히 같을 때도 보이게)
            t1.set_alpha(1.0 if visible else 0.0)
            t2.set_alpha(1.0 if visible else 0.0)
        # 극한 줄과 공식은 접선과 함께 나타난다.
        for t in self.limit_row:
            t.set_alpha(tan_alpha)
        style.set_box_alpha(self.formula, tan_alpha)
