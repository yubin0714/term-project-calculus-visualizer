"""모든 장면이 공통으로 쓰는 틀: 단계(Phase) 나누기, 프레임 그리기, 영상·CSV·캡처 저장."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import animation

from style import add_caption, add_title


class Scene:
    """장면 하나 = 여러 단계(Phase)의 연속. 자식 클래스가 phases/build/draw를 채운다."""

    key = "scene"
    title = ""
    step = ""

    def __init__(self, cfg, video_cfg):
        self.cfg = cfg
        self.fps = video_cfg["fps"]
        self.dpi = video_cfg["dpi"]
        self.size = (video_cfg["width"], video_cfg["height"])
        self.records = {}  # frame -> 그 프레임에 화면에 표시한 값 (CSV로 저장)
        self.fig = None
        self.caption = None
        self.plan = []

    # --- 자식 클래스가 구현 -------------------------------------------------
    def phases(self):
        """[Phase(name, seconds, caption), ...]"""
        raise NotImplementedError

    def build(self):
        """그림 틀(축, 선, 텍스트)을 만든다. self.fig 생성 후 호출된다."""
        raise NotImplementedError

    def draw(self, phase, p, frame):
        """phase 단계의 진행도 p(0~1)에 맞게 그림을 갱신한다."""
        raise NotImplementedError

    # --- 공통 동작 -----------------------------------------------------------
    def setup(self):
        self.fig = plt.figure(figsize=self.size, dpi=self.dpi)
        add_title(self.fig, self.title, self.step)
        self.caption = add_caption(self.fig)
        self.build()
        self.plan = self._frame_plan()

    def _frame_plan(self):
        """프레임 번호 -> (단계, 단계 안 진행도) 표를 만든다."""
        plan = []
        for phase in self.phases():
            n = max(1, round(phase.seconds * self.fps))
            for i in range(n):
                plan.append((phase, i / (n - 1) if n > 1 else 1.0))
        return plan

    def _step(self, frame):
        phase, p = self.plan[frame]
        self.caption.set_text(phase.caption)
        self.draw(phase, p, frame)
        return []

    def record(self, frame, **values):
        self.records[frame] = {"frame": frame, "time_s": round(frame / self.fps, 3), **values}

    def phase_frame(self, name, fraction=1.0):
        """name 단계 안에서 진행도 fraction(0~1) 위치의 프레임 번호 (캡처용)."""
        frames = [i for i, (phase, _) in enumerate(self.plan) if phase.name == name]
        if not frames:
            raise KeyError(name)
        return frames[round(fraction * (len(frames) - 1))]

    def phase_end_frame(self, name):
        return self.phase_frame(name, 1.0)

    def render(self, out_path, fmt="mp4"):
        """영상 저장. fmt: 'mp4'(ffmpeg 필요) 또는 'gif'."""
        if self.fig is None:
            self.setup()
        total = len(self.plan)
        if fmt == "mp4":
            writer = animation.FFMpegWriter(
                fps=self.fps, codec="libx264",
                extra_args=["-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast"],
            )
        else:
            writer = animation.PillowWriter(fps=self.fps)
        anim = animation.FuncAnimation(self.fig, self._step, frames=total, interval=1000 / self.fps, blit=False)

        def progress(i, n):
            if i % max(1, n // 10) == 0:
                print(f"    {self.key}: {i}/{n} 프레임", flush=True)

        anim.save(str(out_path), writer=writer, dpi=self.dpi, progress_callback=progress)
        print(f"  저장: {out_path}  ({total} 프레임, {total / self.fps:.1f}초)")

    def save_frame(self, frame, out_path):
        """특정 프레임을 PNG로 저장 (발표자료·결과 캡처용)."""
        if self.fig is None:
            self.setup()
        self._step(frame)
        self.fig.savefig(out_path, dpi=self.dpi)

    def save_records(self, out_path):
        rows = [self.records[k] for k in sorted(self.records)]
        if not rows:
            return
        with open(out_path, "w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"  저장: {out_path}  (프레임별 표시값 {len(rows)}행)")

    def final_record(self):
        if not self.records:
            return None
        return self.records[max(self.records)]

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None


def keyframe_strip(scene, moments, out_path, capture_dir=None):
    """여러 순간의 화면을 가로로 이어 붙인 캡처 이미지를 만든다.

    moments: [(단계 이름, 단계 안 진행도), ...]. capture_dir를 주면 낱장 PNG도 남긴다.
    """
    import matplotlib.image as mpimg

    tmp_paths = []
    for i, (name, fraction) in enumerate(moments):
        if capture_dir is not None:
            tmp = Path(capture_dir) / f"{scene.key}_{i + 1}_{name}.png"
        else:
            tmp = Path(out_path).with_name(f"_tmp_{scene.key}_{i}.png")
        scene.save_frame(scene.phase_frame(name, fraction), tmp)
        tmp_paths.append(tmp)
    fig, axes = plt.subplots(1, len(tmp_paths), figsize=(6.4 * len(tmp_paths), 3.75), dpi=100)
    for ax, path in zip(axes, tmp_paths):
        ax.imshow(mpimg.imread(path))
        ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01, wspace=0.02)
    fig.savefig(out_path)
    plt.close(fig)
    if capture_dir is None:
        for path in tmp_paths:
            path.unlink()
    print(f"  저장: {out_path}")
