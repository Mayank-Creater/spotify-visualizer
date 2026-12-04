import math
import subprocess
import sys
import threading

import numpy as np

from PyQt6.QtCore import (
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    pyqtSignal,
    QObject,
)
from PyQt6.QtGui import (
    QColor,
    QConicalGradient,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

SAMPLE_RATE = 44100
CHUNK = 1024
NUM_BARS = 196
WINDOW_SIZE = 720
DISC_RADIUS = 50
BAR_MIN_LENGTH = 8
BAR_MAX_LENGTH = 28
BAR_WIDTH = 4
BAR_GAP = 1

SPOTIFY_GREEN = QColor(30, 215, 96)
SPOTIFY_GREEN_DIM = QColor(30, 215, 96, 110)
PANEL_BG = QColor(20, 20, 25, 210)
TEXT_COLOR = QColor(235, 235, 240)


class AudioWorker(QObject):
    levelsReady = pyqtSignal(object)

    def __init__(self, num_bars=NUM_BARS, sample_rate=SAMPLE_RATE, chunk=CHUNK):
        super().__init__()
        self.num_bars = num_bars
        self.sample_rate = sample_rate
        self.chunk = chunk
        self._running = False
        self._thread = None
        self._proc = None

        window = np.hanning(chunk)
        freqs = np.fft.rfftfreq(chunk, d=1.0 / sample_rate)
        edges = np.geomspace(60, 16000, num_bars + 1)
        self._bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            idx = np.where((freqs >= lo) & (freqs < hi))[0]
            if len(idx) == 0:
                idx = np.array([np.argmin(np.abs(freqs - lo))])
            self._bins.append(idx)

        self._levels = np.zeros(num_bars, dtype=np.float32)

    def start(self):
        if self._running:
            return
        self._running = True
        try:
            default_sink = subprocess.check_output(
                ["pactl", "get-default-sink"], text=True
            ).strip()
        except Exception:
            default_sink = ""

        monitor = f"{default_sink}.monitor" if default_sink else "default.monitor"
        self._proc = subprocess.Popen(
            [
                "parec",
                "-d", monitor,
                "--format=s16le",
                f"--rate={self.sample_rate}",
                "--channels=1",
                "--latency-msec=20",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _loop(self):
        while self._running:
            raw = self._proc.stdout.read(self.chunk * 2) if self._proc else b""
            if len(raw) < self.chunk * 2:
                continue
            new_levels = self._compute_bars(raw)
            attack = new_levels > self._levels
            self._levels = np.where(
                attack,
                self._levels * 0.35 + new_levels * 0.65,
                self._levels * 0.80,
            )
            self.levelsReady.emit(self._levels.copy())

    def _compute_bars(self, raw_bytes):
        samples = (
            np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )
        fft_mag = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
        bars = np.array([np.mean(fft_mag[idx]) for idx in self._bins])
        return np.clip(np.log1p(bars * 10.0) / 3.5, 0.0, 1.0)


class SpotifyInfo:
    @staticmethod
    def current():
        try:
            players = subprocess.check_output(
                ["playerctl", "-l"], text=True, timeout=3
            ).splitlines()
            player = next(
                (p for p in players if any(k in p for k in ("spotify", "brave", "chromium"))),
                players[0] if players else None,
            )
            if not player:
                return None, None, None
            fmt = (
                "{{title}}|||{{artist}}|||{{mpris:artUrl}}"
            )
            raw = subprocess.check_output(
                ["playerctl", "-p", player, "metadata", "--format", fmt],
                text=True, timeout=3,
            ).strip()
            parts = raw.split("|||")
            title = parts[0] if len(parts) > 0 and parts[0] else None
            artist = parts[1] if len(parts) > 1 and parts[1] else None
            art_url = parts[2] if len(parts) > 2 and parts[2] else None
            return title, artist, art_url
        except Exception:
            return None, None, None


class VisualizerWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(QSize(WINDOW_SIZE, WINDOW_SIZE))

        self.worker = AudioWorker()
        self.worker.levelsReady.connect(self._on_levels)
        self.levels = np.zeros(NUM_BARS, dtype=np.float32)

        self.pixmap = None
        self.title = ""
        self.artist = ""
        self._art_refresh_timer = QTimer(self)
        self._art_refresh_timer.timeout.connect(self._refresh_song_info)
        self._art_refresh_timer.start(3000)
        self._refresh_song_info()

        self._paint_timer = QTimer(self)
        self._paint_timer.timeout.connect(self.update)
        self._paint_timer.start(16)

        self._drag_pos = None

    def _on_levels(self, levels):
        self.levels = levels

    def _refresh_song_info(self):
        title, artist, art_url = SpotifyInfo.current()
        changed = False
        if title and title != self.title:
            self.title = title
            changed = True
        if artist and artist != self.artist:
            self.artist = artist
            changed = True
        if art_url and art_url != getattr(self, "_last_art_url", None):
            self._last_art_url = art_url
            self._load_art(art_url)
            changed = True
        if changed:
            self.update()

    def _load_art(self, url):
        pixmap = QPixmap()
        if url and url.startswith("file://"):
            path = url[len("file://"):]
            pixmap.load(path)
        elif url and (url.startswith("http://") or url.startswith("https://")):
            data = self._fetch_bytes(url)
            if data:
                pixmap.loadFromData(data)
        if not pixmap.isNull():
            self.pixmap = pixmap.scaled(
                DISC_RADIUS * 2, DISC_RADIUS * 2,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
        else:
            self.pixmap = None
        self.update()

    @staticmethod
    def _fetch_bytes(url):
        try:
            import urllib.request
            with urllib.request.urlopen(url, timeout=5) as r:
                return r.read()
        except Exception:
            return None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        cx = self.width() / 2.0
        cy = self.height() / 2.0

        self._draw_background_glow(painter, cx, cy)
        self._draw_bars(painter, cx, cy)
        self._draw_disc(painter, cx, cy)
        self._draw_text(painter, cx, cy)

    def _draw_background_glow(self, painter, cx, cy):
        grad = QRadialGradient(QPointF(cx, cy), WINDOW_SIZE * 0.6)
        grad.setColorAt(0.0, QColor(30, 215, 96, 28))
        grad.setColorAt(0.45, QColor(30, 215, 96, 6))
        grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawEllipse(QPointF(cx, cy), WINDOW_SIZE * 0.6, WINDOW_SIZE * 0.6)

    def _draw_bars(self, painter, cx, cy):
        base_radius = DISC_RADIUS + 6
        angle_step = 2.0 * math.pi / NUM_BARS
        start_angle = -math.pi / 2.0

        half_w = BAR_WIDTH / 2.0

        for i, level in enumerate(self.levels):
            angle = start_angle + i * angle_step
            length = BAR_MIN_LENGTH + level * BAR_MAX_LENGTH

            hue = int((i / NUM_BARS) * 360)
            val = int((0.5 + 0.5 * level) * 255)
            alpha = 160 + int(95 * level)
            color = QColor()
            color.setHsv(hue, 229, val, alpha)

            painter.save()
            painter.translate(cx, cy)
            painter.rotate(math.degrees(angle))
            rect = QRectF(base_radius, -half_w, length, BAR_WIDTH)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(rect, 3, 3)
            painter.restore()

        pen = QPen(QColor(255, 255, 255, 40))
        pen.setWidthF(1.5)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), base_radius, base_radius)

    def _draw_disc(self, painter, cx, cy):
        r = DISC_RADIUS
        path = QPainterPath()
        path.addEllipse(QPointF(cx, cy), r, r)

        border_pen = QPen(QColor(255, 255, 255, 90))
        border_pen.setWidthF(3)
        painter.setPen(border_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

        painter.setClipPath(path)

        if self.pixmap is not None and not self.pixmap.isNull():
            sz = min(self.pixmap.width(), self.pixmap.height())
            x = (self.pixmap.width() - sz) / 2
            y = (self.pixmap.height() - sz) / 2
            square = self.pixmap.copy(int(x), int(y), int(sz), int(sz))
            target = QRect(int(cx - r), int(cy - r), int(r * 2), int(r * 2))
            painter.drawPixmap(target, square)
        else:
            grad = QConicalGradient(QPointF(cx, cy), 0)
            grad.setColorAt(0.0, QColor(60, 60, 70))
            grad.setColorAt(0.5, QColor(35, 35, 45))
            grad.setColorAt(1.0, QColor(60, 60, 70))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(grad)
            painter.drawEllipse(QPointF(cx, cy), r - 2, r - 2)

            painter.setPen(QPen(QColor(160, 160, 170), 2))
            painter.setFont(QFont("DejaVu Sans", int(r * 0.45), QFont.Weight.Bold))
            painter.drawText(QRectF(cx - r, cy - r, r * 2, r * 2),
                             Qt.AlignmentFlag.AlignCenter, "♪")

        painter.setClipping(False)

        highlight = QRadialGradient(QPointF(cx, cy), r)
        highlight.setColorAt(0.0, QColor(255, 255, 255, 0))
        highlight.setColorAt(0.85, QColor(255, 255, 255, 0))
        highlight.setColorAt(1.0, QColor(255, 255, 255, 22))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(highlight)
        painter.drawEllipse(QPointF(cx, cy), r, r)

    def _draw_text(self, painter, cx, cy):
        text_y = cy + DISC_RADIUS + 24
        painter.setPen(QPen(TEXT_COLOR))
        painter.setFont(QFont("DejaVu Sans", 9, QFont.Weight.Medium))
        if self.title:
            painter.drawText(
                QRectF(cx - 260, text_y - 14, 520, 20),
                Qt.AlignmentFlag.AlignCenter, self.title,
            )
            painter.setPen(QPen(QColor(160, 160, 170)))
            painter.setFont(QFont("DejaVu Sans", 9))
            if self.artist:
                painter.drawText(
                    QRectF(cx - 260, text_y + 8, 520, 18),
                    Qt.AlignmentFlag.AlignCenter,
                    f"by {self.artist}",
                )
        else:
            painter.setFont(QFont("DejaVu Sans", 9))
            painter.drawText(
                QRectF(cx - 200, text_y - 10, 400, 20),
                Qt.AlignmentFlag.AlignCenter, "Spotify Visualizer",
            )

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        self._drag_pos = None

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()


class SpotifyVisualizer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spotify Visualizer")
        self.resize(QSize(WINDOW_SIZE, WINDOW_SIZE))

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.widget = VisualizerWidget(self)
        layout.addWidget(self.widget, alignment=Qt.AlignmentFlag.AlignCenter)

        self.widget.worker.start()

    def closeEvent(self, event):
        self.widget.worker.stop()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)
    win = SpotifyVisualizer()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
