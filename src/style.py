"""그래프·애니메이션 공통 스타일과 도우미.

여러 장면(scene_*.py)과 분석(analysis.py)이 똑같이 쓰는 것들을 한곳에 모았다.
  - 색: 역할마다 색을 고정해서 장면이 바뀌어도 같은 의미는 같은 색으로 보이게 한다.
  - 글꼴: 한글 글꼴 자동 선택 + 한글 글꼴에 없는 수학 기호는 다른 글꼴로 대신 그리기
  - 부호 판정: 기울기·속도가 +, -, 0 중 무엇인지와 그에 맞는 색
  - 장면 진행: 단계(Phase), 부드러운 움직임(ease)
  - 화면 요소: 제목, 자막 상자, 수치 상자, 공식 상자
"""
import math
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

# ====================================================================== 색 (역할별로 고정)
TEXT = "#191919"       # 기본 글자
TEXT_2 = "#666666"     # 보조 글자 (설명, 눈금)
GRID = "#e6e6e6"       # 격자선
SURFACE = "#ffffff"    # 배경
CURVE = "#257de0"      # 함수 곡선 (파랑)
SECANT = "#f47230"     # 할선 (주황)
TANGENT = "#6a4ce2"    # 접선·정답 (보라)
POSITIVE = "#00b894"   # 증가·양수 넓이 (청록)
NEGATIVE = "#ec4647"   # 감소·음수 넓이·오차 (빨강)
HIGHLIGHT = "#f2a600"  # 강조·기울기 0 (노랑)
BAR = "#9cc3f0"        # 장면③ 직사각형 (연한 파랑)
FORMULA_BG = "#f1eefc" # 공식 상자 배경 (연한 보라)
AXIS_LINE = "#999999"  # y = 0 기준선
# 비교 그래프(분석)의 선 색과 표식. 방법마다 순서를 고정해 그래프끼리 같은 방법은 같은 색이 되게 한다.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]

# ====================================================================== 글꼴
# 앞에서부터 찾아서 처음 발견한 한글 글꼴을 쓴다 (Windows → macOS → 리눅스 순).
KOREAN_FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]
# matplotlib에 기본으로 들어 있는 글꼴. 맑은 고딕에 없는 −, ≈, ′ 같은 기호를 대신 그린다.
SYMBOL_FONT = "DejaVu Sans"


def setup_korean_font():
    """한글 글꼴과 그래프 기본 모양을 설정한다. 그림을 그리기 전에 한 번 호출한다.

    font.family에 [한글 글꼴, DejaVu Sans] 두 개를 순서대로 지정하면,
    한글 글꼴에 없는 글자는 matplotlib이 자동으로 두 번째 글꼴에서 찾아 그린다.
    (Windows의 맑은 고딕에서 −, ≈ 기호가 네모로 깨지던 문제를 해결한 부분, PR #1)
    """
    installed = {f.name for f in font_manager.fontManager.ttflist}   # 이 컴퓨터에 설치된 글꼴 이름들
    for name in KOREAN_FONTS:
        if name in installed:
            plt.rcParams["font.family"] = [name, SYMBOL_FONT]
            break
    else:   # for 문이 break 없이 끝남 = 한글 글꼴을 하나도 찾지 못함
        print("[경고] 한글 글꼴을 찾지 못했습니다. 글자가 네모로 보이면 맑은 고딕이나 나눔고딕을 설치하세요.")

    # 모든 그래프에 공통으로 적용할 모양: 연한 격자, 위·오른쪽 테두리 없음, 흰 배경
    plt.rcParams.update({
        "axes.unicode_minus": False,      # 눈금의 마이너스를 일반 하이픈으로 (글꼴 호환성)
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
        "mathtext.fontset": "dejavusans",  # $...$ 수식은 DejaVu 글꼴로 (어느 컴퓨터에서나 같은 모양)
    })


def log_ticks(ax, x_base=10, y_base=10):
    """로그 축 눈금을 '10의 -8제곱' 같은 수식 모양으로 표시한다.

    matplotlib 기본 로그 눈금은 지수의 마이너스를 한글 글꼴로 그려서, 맑은 고딕처럼 '−' 기호가 없는
    글꼴에서는 네모로 깨진다. 눈금 글자를 $10^{-8}$ 같은 수식으로 직접 만들어 수식 글꼴로 그리게 한다.

    매개변수
        ax     : 눈금을 바꿀 그래프 축
        x_base : x축 로그의 밑 (2 또는 10). 0 또는 None이면 x축은 그대로 둔다.
        y_base : y축 로그의 밑. 0 또는 None이면 y축은 그대로 둔다.
    """
    def formatter(base):
        def fmt(value, _pos=None):
            if value <= 0:
                return ""
            exp = math.log(value, base)
            if abs(exp - round(exp)) > 1e-6:    # 밑의 정수 거듭제곱이 아닌 눈금은 글자를 생략
                return ""
            return rf"${base}^{{{int(round(exp))}}}$"
        return FuncFormatter(fmt)

    if x_base:
        ax.xaxis.set_major_formatter(formatter(x_base))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))   # 작은 눈금에는 글자를 쓰지 않음
    if y_base:
        ax.yaxis.set_major_formatter(formatter(y_base))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))


def use_offscreen_backend():
    """화면에 창을 띄우지 않고 파일로만 그리도록 설정한다 (Agg 방식).

    영상은 수백 장의 그림을 파일로 저장하는 작업이라 창이 필요 없고, 창을 띄우지 않으면 더 빠르다.
    pyplot을 쓰는 모듈을 import 하기 전에 호출해야 적용된다 (main.py 맨 위에서 호출).
    """
    matplotlib.use("Agg")


# ====================================================================== 부호 판정 (기울기·속도)
# 수치 계산 값은 정확히 0이 되기 어렵기 때문에, 절댓값이 이 값 이하이면 '0(수평, 멈춤)'으로 본다.
ZERO_TOL = 1e-3


def sign_of(value):
    """값의 부호를 +1(양수), -1(음수), 0(거의 0) 중 하나로 돌려준다 (기준: ZERO_TOL)."""
    if value > ZERO_TOL:
        return 1
    if value < -ZERO_TOL:
        return -1
    return 0


def sign_color(value):
    """부호에 맞는 색: 양수(증가) 초록, 음수(감소) 빨강, 0(수평·멈춤) 노랑."""
    return {1: POSITIVE, -1: NEGATIVE, 0: HIGHLIGHT}[sign_of(value)]


# ====================================================================== 장면 진행 도우미
@dataclass
class Phase:
    """장면의 한 단계.

    name    : 단계 이름 (draw 함수에서 단계별로 다르게 그릴 때 구분하는 데 씀)
    seconds : 단계의 길이(초). 초당 프레임 수를 곱하면 이 단계의 프레임 수가 된다.
    caption : 이 단계 동안 화면 아래에 보여 줄 자막
    """
    name: str
    seconds: float
    caption: str = ""


def ease(p):
    """0~1 진행도를 부드럽게 바꾼다:  p² (3 - 2p).

    진행도를 그대로 쓰면 움직임이 갑자기 시작해서 갑자기 멈춘다.
    이 식은 p = 0, 1 근처에서 변화가 느리고 가운데에서 빠르므로, 처음과 끝이 천천히 움직인다.
    p = 0 → 0,  p = 0.5 → 0.5,  p = 1 → 1.  범위 밖의 값은 0~1로 잘라서 쓴다.
    """
    p = min(max(p, 0.0), 1.0)
    return p * p * (3.0 - 2.0 * p)


# ====================================================================== 화면 요소
def add_title(fig, text, step=None):
    """화면 왼쪽 위에 장면 제목을 쓴다. step은 '①' 같은 장면 번호."""
    label = f"{step}  {text}" if step else text
    return fig.text(0.03, 0.955, label, fontsize=21, fontweight="bold", color=TEXT, va="top")


def add_caption(fig):
    """화면 아래 가운데에 자막 상자를 만든다. 반환한 글자 객체의 set_text로 내용을 바꾼다."""
    return fig.text(
        0.5, 0.035, "", ha="center", va="center", fontsize=16, color=TEXT, wrap=True,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f4f6fa", edgecolor="#d5dbe5"),
    )


def info_box(ax, x, y, **kw):
    """그래프 안에 수치 표시 상자(기울기·넓이 값 등)를 만든다.

    매개변수
        ax   : 상자를 넣을 그래프 축
        x, y : 상자의 왼쪽 위 위치 (축 안에서의 비율, 0~1)
        kw   : 글자 크기 등 바꾸고 싶은 설정 (예: fontsize=13)
    """
    options = dict(fontsize=15, color=TEXT, va="top", ha="left", transform=ax.transAxes, linespacing=1.5,
                   bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc", alpha=0.95))
    options.update(kw)
    return ax.text(x, y, "", **options)


def formula_bbox():
    """공식 상자의 테두리 모양 (연한 보라 배경). 처음에는 투명(alpha=0)했다가 장면 끝에 나타난다."""
    return dict(boxstyle="round,pad=0.6", facecolor=FORMULA_BG, edgecolor=TANGENT, alpha=0)


def set_box_alpha(text, alpha):
    """공식 상자처럼 테두리가 있는 글자를, 글자와 테두리 모두 같은 투명도로 만든다 (0: 안 보임, 1: 보임)."""
    text.set_alpha(alpha)
    text.get_bbox_patch().set_alpha(alpha)
