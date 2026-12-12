"""그래프·애니메이션 공통 스타일: 한글 글꼴, 색, 자막, 장면 진행(타임라인) 도우미."""
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ------------------------------------------------------------------ 색 (역할별로 고정)
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
CURVE = "#257de0"     # 함수 곡선 (파랑)
SECANT = "#f47230"    # 할선 (주황)
TANGENT = "#6a4ce2"   # 접선 (보라)
POSITIVE = "#00b894"  # 증가·양수 넓이 (청록)
NEGATIVE = "#ec4647"  # 감소·음수 넓이·오차 (빨강)
HIGHLIGHT = "#f2a600" # 강조 (노랑)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # 비교 그래프 순서 고정
MARKERS = ["o", "s", "^", "D", "v"]

KOREAN_FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]


def setup_korean_font():
    """설치된 한글 글꼴 중 첫 번째를 찾아 matplotlib 기본 글꼴로 지정한다."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in KOREAN_FONTS:
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    else:
        print("[경고] 한글 글꼴을 찾지 못했습니다. 글자가 네모로 보이면 맑은 고딕이나 나눔고딕을 설치하세요.")
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 13,
        "mathtext.fontset": "dejavusans",
    })


def use_offscreen_backend():
    """화면 창 없이 파일로만 그리도록 설정 (영상 저장 속도가 빠르고 서버에서도 동작)."""
    matplotlib.use("Agg")


# ------------------------------------------------------------------ 장면 진행 도우미
@dataclass
class Phase:
    """장면의 한 단계: 이름, 길이(초), 자막."""
    name: str
    seconds: float
    caption: str = ""


def ease(p):
    """0~1 진행도를 부드럽게 (처음과 끝을 천천히) 바꾼다."""
    p = min(max(p, 0.0), 1.0)
    return p * p * (3.0 - 2.0 * p)


def add_title(fig, text, step=None):
    """화면 위쪽 제목. step은 '① ' 같은 번호."""
    label = f"{step}  {text}" if step else text
    return fig.text(0.03, 0.955, label, fontsize=21, fontweight="bold", color=TEXT, va="top")


def add_caption(fig):
    """화면 아래쪽 자막 상자. 반환한 Text 객체의 set_text로 내용을 바꾼다."""
    return fig.text(
        0.5, 0.035, "", ha="center", va="center", fontsize=16, color=TEXT, wrap=True,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f4f6fa", edgecolor="#d5dbe5"),
    )


def info_box(ax, x, y, **kw):
    """그래프 안의 수치 표시 상자 (기울기·넓이 값 등)."""
    style = dict(fontsize=15, color=TEXT, va="top", ha="left", transform=ax.transAxes, linespacing=1.5,
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc", alpha=0.95))
    style.update(kw)
    return ax.text(x, y, "", **style)
