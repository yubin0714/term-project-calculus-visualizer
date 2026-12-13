"""모든 장면이 공통으로 쓰는 틀: 단계(Phase) 나누기, 프레임 그리기, 영상·CSV·캡처 저장.

애니메이션이 만들어지는 구조
  1) 장면은 단계(Phase)의 목록이다.  예) 장면①: intro 3.5초 → secant 3.5초 → shrink 12초 → ...
  2) 각 단계를 '초 × 초당 프레임 수'만큼의 프레임으로 펼친다.
     프레임마다 (어느 단계인지, 그 단계에서 몇 % 진행됐는지 = 진행도 p, 0~1) 를 표로 만든다.
  3) matplotlib의 FuncAnimation이 프레임 번호 0, 1, 2, ...를 차례로 넣어 _step()을 부르고,
     _step()은 표를 보고 자막을 바꾼 뒤 장면별 draw(phase, p)를 부른다.
  4) draw()는 그림을 새로 그리지 않고, 처음 build()에서 만든 선·글자의 위치(set_data)와
     투명도(set_alpha)만 바꾼다. 투명도 0 → 1로 바꾸면 '나타나기'가 된다.
  5) 그려진 그림들을 영상 파일(mp4 또는 gif)로 이어 붙인다.

장면 파일(scene_*.py)은 Scene을 상속받아 phases(), build(), draw() 세 가지만 만들면 되고,
영상 저장·CSV 저장·캡처 같은 공통 작업은 이 파일이 맡는다.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import animation

from style import add_caption, add_title


class Scene:
    """장면 하나 = 여러 단계(Phase)의 연속. 자식 클래스가 phases / build / draw 를 채운다.

    클래스 변수 (자식 클래스에서 정한다)
        key   : 장면을 구분하는 짧은 이름 (파일 이름에 사용). 예) "secant"
        title : 화면 위에 표시할 제목
        step  : 제목 앞의 번호. 예) "①"
    """

    key = "scene"
    title = ""
    step = ""

    def __init__(self, cfg, video_cfg):
        """매개변수
            cfg       : 이 장면의 설정 (data/scenes.json 의 해당 부분)
            video_cfg : 영상 설정 (fps 초당 프레임 수, dpi 해상도 배율, width·height 그림 크기(인치))
        """
        self.cfg = cfg
        self.fps = video_cfg["fps"]
        self.dpi = video_cfg["dpi"]
        self.size = (video_cfg["width"], video_cfg["height"])   # 12.8 × 7.2인치 × dpi 100 = 1280 × 720
        self.records = {}   # 프레임 번호 → 그 프레임에 화면에 표시한 값들 (나중에 CSV로 저장해 검증)
        self.fig = None     # matplotlib 그림판 (setup에서 만든다)
        self.caption = None # 자막 글자 객체
        self.plan = []      # 프레임 번호 → (단계, 진행도) 표

    # ---------------------------------------------------------------- 자식 클래스가 구현할 것
    def phases(self):
        """이 장면의 단계 목록 [Phase(이름, 길이(초), 자막), ...] 을 돌려준다."""
        raise NotImplementedError

    def build(self):
        """처음에 한 번만 그릴 것(축, 곡선, 빈 선, 글자 상자)을 만든다. self.fig 생성 후 호출된다."""
        raise NotImplementedError

    def draw(self, phase, p, frame):
        """phase 단계의 진행도 p(0~1)에 맞게 그림을 바꾼다. frame은 전체 프레임 번호."""
        raise NotImplementedError

    # ---------------------------------------------------------------- 공통 동작
    def setup(self):
        """그림판 만들기 → 제목·자막 → 장면별 build() → 프레임 표 만들기."""
        self.fig = plt.figure(figsize=self.size, dpi=self.dpi)
        add_title(self.fig, self.title, self.step)
        self.caption = add_caption(self.fig)
        self.build()
        self.plan = self._frame_plan()

    def _frame_plan(self):
        """단계 목록을 프레임 단위로 펼친 표를 만든다.

        예) 초당 30프레임에서 12초짜리 단계 → 360프레임,
            각 프레임의 진행도 p = 0/359, 1/359, ..., 359/359 (= 0에서 시작해 정확히 1에서 끝남)
        반환값
            [(단계, 진행도), (단계, 진행도), ...]  (리스트의 위치 = 프레임 번호)
        """
        plan = []
        for phase in self.phases():
            n = max(1, round(phase.seconds * self.fps))      # 이 단계의 프레임 수 (최소 1)
            for i in range(n):
                plan.append((phase, i / (n - 1) if n > 1 else 1.0))
        return plan

    def _step(self, frame):
        """프레임 하나를 그린다: 표에서 단계·진행도를 찾고 → 자막 바꾸기 → 장면별 draw()."""
        phase, p = self.plan[frame]
        self.caption.set_text(phase.caption)
        self.draw(phase, p, frame)
        return []   # FuncAnimation 규칙상 '바뀐 그림 요소 목록'을 돌려준다 (전체를 다시 그리므로 빈 목록)

    def record(self, frame, **values):
        """이 프레임에 화면에 표시한 값을 기록한다 (예: h, 할선 기울기, 정답, 오차).

        영상에 나온 숫자가 정말 맞는지 나중에 CSV로 검증하기 위한 것이다.
        """
        self.records[frame] = {"frame": frame, "time_s": round(frame / self.fps, 3), **values}

    def phase_frame(self, name, fraction=1.0):
        """name 단계 안에서 진행도 fraction(0~1) 위치에 해당하는 프레임 번호 (캡처할 순간 찾기용).

        예) phase_frame("shrink", 0.6) → shrink 단계를 60% 진행한 순간의 프레임 번호
        """
        frames = [i for i, (phase, _) in enumerate(self.plan) if phase.name == name]
        if not frames:
            raise KeyError(name)
        return frames[round(fraction * (len(frames) - 1))]

    def render(self, out_path, fmt="mp4"):
        """모든 프레임을 그려 영상 파일로 저장한다.

        매개변수
            out_path : 저장할 파일 경로
            fmt      : "mp4" (ffmpeg 필요, 용량이 작음) 또는 "gif" (추가 설치 없이 가능)
        """
        if self.fig is None:
            self.setup()
        total = len(self.plan)
        if fmt == "mp4":
            # libx264: 가장 널리 재생되는 동영상 형식. yuv420p는 대부분의 재생기와 호환되는 색 방식,
            # crf 23은 화질·용량의 기본 균형값, veryfast는 인코딩 속도 우선.
            writer = animation.FFMpegWriter(
                fps=self.fps, codec="libx264",
                extra_args=["-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast"],
            )
        else:
            writer = animation.PillowWriter(fps=self.fps)
        anim = animation.FuncAnimation(self.fig, self._step, frames=total, interval=1000 / self.fps, blit=False)

        def progress(i, n):
            """저장이 진행되는 동안 10% 단위로 진행 상황을 출력한다."""
            if i % max(1, n // 10) == 0:
                print(f"    {self.key}: {i}/{n} 프레임", flush=True)

        anim.save(str(out_path), writer=writer, dpi=self.dpi, progress_callback=progress)
        print(f"  저장: {out_path}  ({total} 프레임, {total / self.fps:.1f}초)")

    def save_frame(self, frame, out_path):
        """특정 프레임 하나를 PNG 그림으로 저장한다 (발표자료·README용 캡처)."""
        if self.fig is None:
            self.setup()
        self._step(frame)
        self.fig.savefig(out_path, dpi=self.dpi)

    def save_records(self, out_path):
        """record()로 모은 프레임별 표시값을 CSV 파일로 저장한다 (엑셀에서 한글이 보이도록 utf-8-sig)."""
        rows = [self.records[k] for k in sorted(self.records)]
        if not rows:
            return
        with open(out_path, "w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"  저장: {out_path}  (프레임별 표시값 {len(rows)}행)")

    def close(self):
        """그림판을 닫아 메모리를 돌려준다 (장면 4개를 연속으로 만들 때 필요)."""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None


# ====================================================================== '멈췄다 가는' 이동 도우미
# 장면②(접선이 x축 방향으로 이동)와 장면④(시간이 흐름)가 함께 쓴다.
# 일정한 속도로 start → end 로 움직이다가, stops 목록의 지점에 도착하면 pause_seconds 동안 멈춘다.
# (장면②: 기울기가 0인 꼭대기·골짜기에서 멈춤,  장면④: 속도가 0이 되어 자동차가 서는 순간에 멈춤)

def sweep_seconds(n_stops, move_seconds, pause_seconds):
    """멈춤을 포함한 이동 전체에 걸리는 시간(초) = 움직이는 시간 + 멈춤 횟수 × 멈추는 시간."""
    return move_seconds + pause_seconds * n_stops


def paused_sweep(p, start, end, stops, move_seconds, pause_seconds):
    """이동 단계의 진행도 p(0~1) → 현재 위치.

    매개변수
        p             : 이동 단계의 진행도 (0이면 출발, 1이면 도착)
        start, end    : 출발 위치와 도착 위치
        stops         : 멈출 위치 목록 (start와 end 사이, 작은 것부터)
        move_seconds  : 멈춘 시간을 뺀, 실제로 움직이는 데 걸리는 시간
        pause_seconds : 한 지점에서 멈춰 있는 시간
    반환값
        현재 위치

    계산 방법: 진행도를 '경과 시간'으로 바꾼 뒤, 멈춤 지점을 하나씩 지나가며
               (1) 아직 그 지점까지 가는 중이면 → 이동한 거리만큼의 위치
               (2) 그 지점에 도착해 멈춰 있는 중이면 → 그 지점
               (3) 멈춤도 끝났으면 → 남은 시간을 다음 구간으로 넘긴다.
    """
    t = p * sweep_seconds(len(stops), move_seconds, pause_seconds)  # 이동 단계 시작 후 흐른 시간(초)
    speed = (end - start) / move_seconds                            # 1초에 움직이는 거리
    last = start                                                     # 마지막으로 지나온 지점
    for stop in stops:
        move = (stop - last) / speed        # 마지막 지점에서 이 멈춤 지점까지 가는 데 걸리는 시간
        if t <= move:                       # (1) 아직 가는 중
            return last + t * speed
        t -= move
        if t <= pause_seconds:              # (2) 도착해서 멈춰 있는 중
            return stop
        t -= pause_seconds                  # (3) 멈춤이 끝나 다시 출발
        last = stop
    return min(end, last + t * speed)       # 마지막 멈춤 뒤의 구간 (도착 위치를 넘지 않게)


# ====================================================================== 캡처 이어 붙이기
def keyframe_strip(scene, moments, out_path, capture_dir=None):
    """장면의 여러 순간을 캡처해서 가로로 이어 붙인 그림 한 장을 만든다 (README·결과 정리용).

    매개변수
        scene       : 캡처할 장면 (setup이 끝난 상태)
        moments     : 캡처할 순간 목록 [(단계 이름, 단계 안 진행도), ...]
        out_path    : 이어 붙인 그림을 저장할 경로
        capture_dir : 지정하면 낱장 PNG도 이 폴더에 남긴다 (지정하지 않으면 임시 파일로 쓰고 지움)
    """
    import matplotlib.image as mpimg

    # 1) 순간마다 낱장 PNG로 저장
    tmp_paths = []
    for i, (name, fraction) in enumerate(moments):
        if capture_dir is not None:
            tmp = Path(capture_dir) / f"{scene.key}_{i + 1}_{name}.png"
        else:
            tmp = Path(out_path).with_name(f"_tmp_{scene.key}_{i}.png")
        scene.save_frame(scene.phase_frame(name, fraction), tmp)
        tmp_paths.append(tmp)

    # 2) 낱장들을 불러와 가로로 나란히 배치한 새 그림으로 저장
    fig, axes = plt.subplots(1, len(tmp_paths), figsize=(6.4 * len(tmp_paths), 3.75), dpi=100)
    for ax, path in zip(axes, tmp_paths):
        ax.imshow(mpimg.imread(path))
        ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01, wspace=0.02)
    fig.savefig(out_path)
    plt.close(fig)

    # 3) 낱장을 남기지 않는 경우 임시 파일 삭제
    if capture_dir is None:
        for path in tmp_paths:
            path.unlink()
    print(f"  저장: {out_path}")
