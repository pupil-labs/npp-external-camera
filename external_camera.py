# /// script
# requires-python = ">=3.12"
# dependencies = [
# ]
# ///
import contextlib
import functools
import logging
import math
from collections.abc import Callable
from enum import Flag, StrEnum, auto
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pupil_apriltags
import pupil_labs.video as plv
from pupil_labs.neon_player import Plugin, action
from pupil_labs.neon_player.ui import ListPropertyAppenderAction
from pupil_labs.neon_recording import NeonRecording, match_ts
from PySide6.QtCore import QObject, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QShortcut,
    QTransform,
)
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSizePolicy,
    QWidget,
)
from qt_property_widgets.utilities import (
    PersistentPropertiesMixin,
    action_params,
    property_params,
)
from qt_property_widgets.widgets import DynamicComboWidget

from pupil_labs import neon_player

logger = logging.getLogger(__name__)
VIDEO_SUFFIXES = (".mov", ".mp4")
SCENE_CROP_LABEL = "Scene Camera (Crop)"
OverlayPainter = Callable[[QPainter, float, float, int, str], None]


class DockLabel(QWidget):
    def __init__(self, camera: "ExternalCamera", plugin: "ExternalCameraPlugin"):
        super().__init__()
        self.camera = camera
        self.plugin = plugin
        self._image: QImage | None = None
        self._time_ns: int = 0
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def minimumSizeHint(self) -> QSize:
        return QSize(120, 120)

    def sizeHint(self) -> QSize:
        return QSize(320, 240)

    def set_frame(self, image: QImage | None, time_ns: int) -> None:
        self._image = image
        self._time_ns = time_ns
        self.update()

    def paintEvent(self, event) -> None:
        if self._image is None or self._image.isNull():
            return

        w, h = float(self.width()), float(self.height())
        iw, ih = float(self._image.width()), float(self._image.height())
        if w <= 0 or h <= 0 or iw <= 0 or ih <= 0:
            return

        rad = math.radians(self.camera.rotation)
        cos_a = abs(math.cos(rad))
        sin_a = abs(math.sin(rad))
        rot_w = iw * cos_a + ih * sin_a
        rot_h = iw * sin_a + ih * cos_a
        if rot_w <= 0 or rot_h <= 0:
            return

        fit = min(w / rot_w, h / rot_h)
        base_w = iw * fit
        base_h = ih * fit

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setOpacity(self.camera.opacity)

        painter.translate(w / 2.0, h / 2.0)
        painter.rotate(self.camera.rotation)

        rect = QRectF(-base_w / 2.0, -base_h / 2.0, base_w, base_h)
        painter.drawImage(rect, self._image)

        if self.plugin and self.plugin._overlays:
            painter.translate(rect.topLeft())
            for overlay in self.plugin._overlays:
                overlay(painter, base_w, base_h, self._time_ns, self.camera.name)

        painter.end()


class ModifyDirection(Flag):
    NONE = 0
    CORNER = auto()
    MOVE = auto()


class DisplayMode(StrEnum):
    OFF = "Off"
    PIP = "Picture-in-Picture"
    DOCKED = "Docked Window"


def patch_pl_video():
    try:
        if hasattr(plv.Reader, "_is_patched_for_mov"):
            return

        target = plv.Reader._container
        if not hasattr(target, "func"):
            logger.warning(
                "ExternalCameraPlugin: Could not find .func on plv.Reader._container. Monkey-patch skipped."
            )
            return

        old_func = target.func

        @functools.wraps(old_func)
        def patched_func(self):
            if str(self.source).lower().endswith(VIDEO_SUFFIXES):
                container = av.open(str(self.source), format=None)
                for stream in container.streams.video:
                    stream.thread_type = "FRAME"
                return container
            return old_func(self)

        new_cached_prop = functools.cached_property(patched_func)
        new_cached_prop.__set_name__(plv.Reader, "_container")

        plv.Reader._container = new_cached_prop
        plv.Reader._is_patched_for_mov = True

        logger.info(
            "ExternalCameraPlugin: Successfully patched plv.Reader to support .mov and .mp4 files."
        )
    except Exception:
        logger.exception("ExternalCameraPlugin: Failed to patch plv.Reader")


patch_pl_video()


def _make_patched_surface_render(orig_render: Callable, mm_utils: Any) -> Callable:
    @functools.wraps(orig_render)
    def patched_render(self, painter: QPainter, time_in_recording: int = -1) -> None:
        ext = Plugin.get_instance_by_name("ExternalCameraPlugin")
        ext_crop = (
            ext._crop_surface_from_external(self, time_in_recording)
            if ext is not None and getattr(ext, "_surface_camera_name", "")
            else None
        )
        if ext_crop is None:
            orig_render(self, painter, time_in_recording)
            return
        cam = self.tracker_plugin.camera
        orig_undist = cam.undistort_image
        orig_crop = mm_utils.crop_image
        cam.undistort_image = lambda _img: ext_crop
        mm_utils.crop_image = lambda *_a, **_kw: ext_crop
        try:
            orig_render(self, painter, time_in_recording)
        finally:
            cam.undistort_image = orig_undist
            mm_utils.crop_image = orig_crop

    return patched_render


def _patch_surface_tracking() -> None:
    """Hook SurfaceTrackingPlugin to optionally use a cropped external camera."""
    try:
        from pupil_labs.marker_mapper import utils as mm_utils
        from pupil_labs.neon_player.plugins.surface_tracking.tracked_surface import (
            TrackedSurface,
        )
        from pupil_labs.neon_player.plugins.surface_tracking.ui import (
            SurfaceViewWindow,
        )
        from pupil_labs.neon_player.ui.settings_panel import SettingsPanel
    except ImportError:
        logger.debug("ExternalCameraPlugin: SurfaceTrackingPlugin not available.")
        return

    if getattr(TrackedSurface, "_is_patched_for_external_camera", False):
        return

    TrackedSurface.render = _make_patched_surface_render(
        TrackedSurface.render, mm_utils
    )
    TrackedSurface._is_patched_for_external_camera = True

    orig_view_init = SurfaceViewWindow.__init__

    @functools.wraps(orig_view_init)
    def patched_view_init(self, surface: Any) -> None:
        orig_view_init(self, surface)
        ext = Plugin.get_instance_by_name("ExternalCameraPlugin")
        if ext is not None:
            ext._attach_surface_view_selector(self)

    SurfaceViewWindow.__init__ = patched_view_init

    orig_add_settings = SettingsPanel.add_plugin_settings

    @functools.wraps(orig_add_settings)
    def patched_add_settings(self, instance: Plugin) -> None:
        orig_add_settings(self, instance)
        if instance.__class__.__name__ == "SurfaceTrackingPlugin":
            ext = Plugin.get_instance_by_name("ExternalCameraPlugin")
            if ext is not None:
                ext._attach_surface_sidebar_selector()

    SettingsPanel.add_plugin_settings = patched_add_settings
    logger.info(
        "ExternalCameraPlugin: Hooked SurfaceTrackingPlugin for external camera video."
    )


_patch_surface_tracking()


class ExternalCamera(PersistentPropertiesMixin, QObject):
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._video_path: str = ""
        self._display_mode = DisplayMode.DOCKED
        self._alpha = 1.0
        self._scale = 1.0
        self._rotation = 0.0
        self._offset_x = 0.02
        self._offset_y = 0.02
        self._anchor_right = True
        self._anchor_bottom = True

        self.reader: plv.Reader | None = None
        self.timestamps: np.ndarray = np.zeros(0, dtype=np.int64)
        self.frame_duration_ns = 5_000_000
        self.last_rect: QRectF | None = None

        self._last_idx = -1
        self._last_frame: plv.VideoFrame | None = None
        self._dock: QDockWidget | None = None
        self._label: DockLabel | None = None
        self._dock_state: tuple | None = None

        self._adopt_first_detected()

    def _adopt_first_detected(self) -> None:
        plugin = Plugin.get_instance_by_name("ExternalCameraPlugin")
        if plugin is None or plugin.recording is None:
            return

        detected = plugin.detected_videos()
        if detected is None:
            return
        if detected:
            self.video_path = str(detected[0])
        else:
            QMessageBox.warning(
                plugin.app.main_window,
                "No External Cameras",
                "No recording_*.mov/.mp4 with a matching .time file was found.",
            )

    @property
    @property_params(widget=None)
    def name(self) -> str:
        return Path(self._video_path).name if self._video_path else "(no video)"

    @property
    @property_params(
        label="Video",
        widget=DynamicComboWidget,
        options_source="_video_options",
        options_changed_signal="changed",
    )
    def video_path(self) -> str:
        return self._video_path

    @video_path.setter
    def video_path(self, value: str) -> None:
        value = str(value)
        if value == self._video_path:
            return
        self._video_path = value
        self.open()
        self.changed.emit()

    def _video_options(self) -> list[tuple[str, str]]:
        plugin = Plugin.get_instance_by_name("ExternalCameraPlugin")
        videos = (plugin.detected_videos() or []) if plugin else []
        return [(v.name, str(v)) for v in videos]

    @property
    @property_params(label="Display")
    def display_mode(self) -> DisplayMode:
        return self._display_mode

    @display_mode.setter
    def display_mode(self, value: DisplayMode) -> None:
        self._display_mode = DisplayMode(value)
        plugin = Plugin.get_instance_by_name("ExternalCameraPlugin")
        if plugin is not None:
            self.sync_dock(plugin.app.main_window)
        self.changed.emit()

    @property
    @property_params(label="Opacity", min=0.1, max=1.0, step=0.05)
    def opacity(self) -> float:
        return self._alpha

    @opacity.setter
    def opacity(self, value: float):
        self._alpha = float(value)
        self.changed.emit()

    @property
    @property_params(label="Scale", min=0.1, max=5.0, step=0.1)
    def scale(self) -> float:
        return self._scale

    @scale.setter
    def scale(self, value: float):
        self._scale = float(value)
        self.changed.emit()

    @property
    @property_params(label="Rotation (degrees)", min=-180.0, max=180.0, step=1.0)
    def rotation(self) -> float:
        return self._rotation

    @rotation.setter
    def rotation(self, value: float):
        self._rotation = float(value)
        self.changed.emit()

    def open(self) -> None:
        self.reader = None
        self.timestamps = np.zeros(0, dtype=np.int64)
        self._last_idx = -1
        self._last_frame = None
        self._dock_state = None
        if self._label is not None:
            self._label.set_frame(None, 0)

        if not self._video_path:
            return

        mov_path = Path(self._video_path)
        time_path = mov_path.with_suffix(".time")
        if not mov_path.exists() or not time_path.exists():
            return

        try:
            self.reader = plv.Reader(str(mov_path), stream="video")
            self.timestamps = np.loadtxt(str(time_path), dtype=np.int64)
            diffs = np.diff(self.timestamps)
            self.frame_duration_ns = (
                int(np.median(diffs)) if len(diffs) > 0 else 5_000_000
            )
            logger.info(
                f"ExternalCamera: Opened {mov_path.name} (frame duration: {self.frame_duration_ns}ns)"
            )
        except Exception:
            logger.exception(f"ExternalCamera: Failed to open {mov_path.name}")
            self.reader = None

    def close_dock(self, main_window) -> None:
        self._dock_state = None
        if self._dock:
            main_window.removeDockWidget(self._dock)
            self._dock.deleteLater()
            self._dock = None
            self._label = None

    def sync_dock(self, main_window) -> None:
        if self._display_mode == DisplayMode.DOCKED:
            if not self._dock:
                self._dock_state = None
                self._dock = QDockWidget("External Camera", main_window)
                plugin = Plugin.get_instance_by_name("ExternalCameraPlugin")
                self._label = DockLabel(self, plugin)
                self._dock.setWidget(self._label)
                main_window.addDockWidget(
                    Qt.DockWidgetArea.RightDockWidgetArea, self._dock
                )
                self._dock.show()
                with contextlib.suppress(Exception):
                    main_window.resizeDocks(
                        [self._dock], [320], Qt.Orientation.Horizontal
                    )
                if plugin is not None:
                    QTimer.singleShot(
                        0,
                        lambda p=plugin: p._render_docked(self, p._last_rendered_time),
                    )
        else:
            self.close_dock(main_window)

    def sample(
        self, timestamps_ns: list[int] | np.ndarray, method: str = "backward"
    ) -> list[Any]:

        indices = match_ts(timestamps_ns, self.timestamps, method)

        frames = []
        for idx in indices:
            idx = int(idx)
            if idx != self._last_idx:
                try:
                    self._last_frame = self.reader[idx]
                    self._last_idx = idx
                except Exception:
                    logger.exception(f"ExternalCamera: Error reading frame {idx}")
                    self._last_frame = None
            frames.append(self._last_frame)

        return frames

    def current_image(self, time_in_recording: int) -> tuple[int, Any] | None:
        if self.reader is None or len(self.timestamps) == 0:
            return None

        idx = np.searchsorted(self.timestamps, time_in_recording)
        if idx >= len(self.timestamps):
            idx = len(self.timestamps) - 1
        elif idx > 0 and self.timestamps[idx] > time_in_recording:
            idx -= 1

        if idx != self._last_idx:
            try:
                self._last_frame = self.reader[idx]
                self._last_idx = idx
            except Exception:
                logger.exception(f"ExternalCamera: Error reading frame {idx}")
                return None

        if self._last_frame is None:
            return None

        bgr = np.ascontiguousarray(self._last_frame.bgr)
        h, w, ch = bgr.shape
        img = QImage(
            bgr.tobytes(), w, h, w * ch, QImage.Format.Format_BGR888
        ).convertToFormat(QImage.Format.Format_RGB32)
        if img.isNull():
            return None

        return idx, img

    @property
    @property_params(widget=None)
    def offset_x(self) -> float:
        return self._offset_x

    @offset_x.setter
    def offset_x(self, value: float) -> None:
        self._offset_x = value

    @property
    @property_params(widget=None)
    def offset_y(self) -> float:
        return self._offset_y

    @offset_y.setter
    def offset_y(self, value: float) -> None:
        self._offset_y = value

    @property
    @property_params(widget=None)
    def anchor_right(self) -> bool:
        return self._anchor_right

    @property
    @property_params(widget=None)
    def anchor_bottom(self) -> bool:
        return self._anchor_bottom


class ExternalCameraPlugin(Plugin):
    label = "External Camera"

    def __init__(self) -> None:
        super().__init__()
        self._cameras: list[ExternalCamera] = []
        self._detected_videos: list[Path] | None = None
        self._overlays: list[OverlayPainter] = []
        self._overlay_revision = 0

        self._mouse_mode = ModifyDirection.NONE
        self._drag_start_pos = None
        self._start_geometry = QRectF()
        self._start_rotation = 0.0
        self._start_scale = 1.0
        self._drag_camera: ExternalCamera | None = None
        self._last_rendered_time = 0
        self._dock_update_pending = False
        self._signals_connected = False

        self._shortcut_h: QShortcut | None = None
        self._shortcut_l: QShortcut | None = None

        self._surface_camera_name: str = ""
        self._surface_selectors: list[tuple[QWidget, QComboBox]] = []
        self._apriltag_detector: Any = None
        self._ext_marker_cache: dict[str, tuple[int, list[Any]]] = {}
        self._ext_homography_cache: dict[
            tuple[str, str, tuple[int, int]], np.ndarray
        ] = {}
        self._ext_surf_to_cam_cache: dict[tuple[str, str], np.ndarray] = {}

        self.header_action = ListPropertyAppenderAction("cameras", "+ Add Camera")
        self.add_overlay(self._render_surface_gaze_overlay)

    @property
    @property_params(widget=None)
    def surface_camera_name(self) -> str:
        return self._surface_camera_name

    @surface_camera_name.setter
    def surface_camera_name(self, value: str) -> None:
        val = str(value) if value else ""
        if val == self._surface_camera_name:
            return
        self._surface_camera_name = val
        self._sync_surface_combos()
        self.invalidate_overlays()
        self._refresh_surface_views()
        self.changed.emit()

    @property
    @property_params(
        primary=True,
        prevent_add=True,
        item_params={"label_field": "name"},
    )
    def cameras(self) -> list[ExternalCamera]:
        return self._cameras

    @cameras.setter
    def cameras(self, value: list[ExternalCamera]) -> None:
        main_window = getattr(self.app, "main_window", None)
        for camera in self._cameras:
            with contextlib.suppress(RuntimeError):
                camera.changed.disconnect(self.on_cameras_changed)
            if main_window is not None and camera not in value:
                camera.close_dock(main_window)

        self._cameras = value

        for camera in self._cameras:
            if camera.reader is None:
                camera.open()
            camera.changed.connect(self.on_cameras_changed)
            camera.changed.emit()

        self.on_cameras_changed()

    def on_cameras_changed(self) -> None:
        main_window = getattr(self.app, "main_window", None)
        if main_window is not None:
            for camera in self._cameras:
                camera.sync_dock(main_window)
        self._refresh_surface_combos()
        self.changed.emit()

    def add_overlay(self, painter: OverlayPainter) -> None:
        if painter not in self._overlays:
            self._overlays.append(painter)

    def remove_overlay(self, painter: OverlayPainter) -> None:
        if painter in self._overlays:
            self._overlays.remove(painter)
            self.invalidate_overlays()

    def invalidate_overlays(self) -> None:
        """Mark cached dock pixmaps stale after an overlay's content changes."""
        self._overlay_revision += 1

    def detected_videos(self) -> list[Path] | None:
        return self._detected_videos

    def _make_camera(self, path: Path) -> ExternalCamera:
        cam = ExternalCamera()
        cam.video_path = str(path)
        return cam

    def on_recording_loaded(self, recording: NeonRecording) -> None:
        rec_path = Path(self.recording._rec_dir)
        self._detected_videos = sorted(
            path
            for suffix in VIDEO_SUFFIXES
            for path in rec_path.glob(f"recording_*{suffix}")
            if path.with_suffix(".time").exists()
        )

        known = {c.video_path for c in self._cameras}
        added = [
            self._make_camera(path)
            for path in self._detected_videos
            if str(path) not in known
        ]
        if added:
            self.cameras = self._cameras + added
            logger.info(
                f"ExternalCameraPlugin: found {len(added)} new stream(s): "
                f"{', '.join(c.name for c in added)}"
            )
        else:
            self.cameras = self._cameras

        vw = self.app.main_window.video_widget
        if not getattr(self, "_signals_connected", False):
            vw.mouse_pressed.connect(self.on_mouse_pressed)
            vw.mouse_moved.connect(self.on_mouse_moved)
            vw.mouse_released.connect(self.on_mouse_released)
            self._signals_connected = True

        self._shortcut_h = QShortcut(QKeySequence("Shift+H"), self.app.main_window)
        self._shortcut_h.activated.connect(self.previous_frame)

        self._shortcut_l = QShortcut(QKeySequence("Shift+L"), self.app.main_window)
        self._shortcut_l.activated.connect(self.next_frame)

        self._attach_surface_sidebar_selector()

    def get_shortcuts(self) -> dict[str, str]:
        return {
            "Previous external camera frame": "Shift+H",
            "Next external camera frame": "Shift+L",
        }

    def on_disabled(self) -> None:
        main_window = getattr(self.app, "main_window", None)
        if main_window is not None:
            for camera in self._cameras:
                camera.close_dock(main_window)

        if getattr(self, "_signals_connected", False):
            try:
                vw = self.app.main_window.video_widget
                vw.mouse_pressed.disconnect(self.on_mouse_pressed)
                vw.mouse_moved.disconnect(self.on_mouse_moved)
                vw.mouse_released.disconnect(self.on_mouse_released)
            except Exception:
                pass  # ruff: ignore
            self._signals_connected = False

        if getattr(self, "_shortcut_h", None):
            self._shortcut_h.setEnabled(False)
            self._shortcut_h.deleteLater()
            self._shortcut_h = None

        if getattr(self, "_shortcut_l", None):
            self._shortcut_l.setEnabled(False)
            self._shortcut_l.deleteLater()
            self._shortcut_l = None

        self._detach_surface_tracker_ui()

    def render(self, painter: QPainter, time_in_recording: int) -> None:
        self._last_rendered_time = time_in_recording
        needs_dock_update = False
        for camera in self._cameras:
            if camera.display_mode == DisplayMode.DOCKED:
                needs_dock_update = True
            elif camera.display_mode == DisplayMode.PIP:
                try:
                    self._render_pip(painter, camera, time_in_recording)
                except Exception:
                    logger.exception("ExternalCameraPlugin: PiP render failed")
        if needs_dock_update and not self._dock_update_pending:
            self._dock_update_pending = True
            QTimer.singleShot(0, self._flush_docked_renders)

    def _flush_docked_renders(self) -> None:
        self._dock_update_pending = False
        ts = self._last_rendered_time
        for camera in self._cameras:
            if camera.display_mode == DisplayMode.DOCKED:
                try:
                    self._render_docked(camera, ts)
                except Exception:
                    logger.exception("ExternalCameraPlugin: Docked render failed")

    def _render_docked(self, camera: ExternalCamera, time_in_recording: int) -> None:
        if camera._label is None:
            return

        res = camera.current_image(time_in_recording)
        if not res:
            return
        idx, img = res

        scene_idx = (
            self.get_scene_idx_for_time(time_in_recording)
            if self.recording is not None
            else -1
        )
        state = (
            idx,
            scene_idx,
            camera.opacity,
            camera.rotation,
            self._overlay_revision,
        )
        if state == camera._dock_state:
            return
        camera._dock_state = state
        camera._label.set_frame(img, time_in_recording)

    def _render_pip(
        self, painter: QPainter, camera: ExternalCamera, time_in_recording: int
    ) -> None:
        res = camera.current_image(time_in_recording)
        if not res:
            return
        _, img = res

        sw, sh = self.recording.scene.width, self.recording.scene.height
        base_th = sh / 3.0
        th = base_th * camera.scale
        tw = th * (img.width() / img.height())

        x = (
            (sw - tw - camera.offset_x * sw)
            if camera.anchor_right
            else (camera.offset_x * sw)
        )
        y = (
            (sh - th - camera.offset_y * sh)
            if camera.anchor_bottom
            else (camera.offset_y * sh)
        )
        rect = QRectF(x, y, tw, th)
        camera.last_rect = rect

        painter.save()
        painter.setOpacity(camera.opacity)

        if camera.rotation != 0.0:
            cx, cy = rect.center().x(), rect.center().y()
            painter.translate(cx, cy)
            painter.rotate(camera.rotation)
            painter.translate(-cx, -cy)

        painter.drawImage(rect, img)

        if self._mouse_mode != ModifyDirection.NONE and self._drag_camera == camera:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#6D7BE0"), 4))
            painter.drawRect(rect)
        elif self._drag_camera == camera:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            painter.drawRect(rect)

        if self._overlays:
            painter.translate(rect.topLeft())
            for overlay in self._overlays:
                overlay(painter, tw, th, time_in_recording, camera.name)

        painter.restore()

    def _event_pos(self, vw, event):
        return (
            vw.map_point(event.position())
            if hasattr(event, "position")
            else vw.map_point(event.pos())
        )

    def _visible_cameras(self) -> list[ExternalCamera]:
        return [
            c
            for c in self._cameras
            if c.display_mode != DisplayMode.OFF and len(c.timestamps) > 0
        ]

    def _hit_test(self, pos) -> ExternalCamera | None:
        for camera in reversed(self._visible_cameras()):
            if camera.display_mode == DisplayMode.PIP and camera.last_rect:
                t = QTransform()
                cx, cy = camera.last_rect.center().x(), camera.last_rect.center().y()
                t.translate(cx, cy)
                t.rotate(camera.rotation)
                t.translate(-cx, -cy)
                poly = t.map(camera.last_rect)
                if poly.containsPoint(pos, Qt.FillRule.WindingFill):
                    return camera
        return None

    def on_mouse_pressed(self, event):
        pos = self._event_pos(self.app.main_window.video_widget, event)
        camera = self._hit_test(pos)
        if camera:
            self._drag_camera = camera
            self._drag_start_pos = pos
            self._start_geometry = camera.last_rect
            self._start_rotation = camera.rotation
            self._start_scale = camera.scale
            self.on_hover(event)
            event.accept()

    def on_mouse_moved(self, event):
        if event.buttons() == Qt.MouseButton.LeftButton:
            self.on_drag(event)
        else:
            self.on_hover(event)

    def on_mouse_released(self, event):
        self._mouse_mode = ModifyDirection.NONE
        self._drag_start_pos = None
        self._drag_camera = None
        self.app.main_window.video_widget.unsetCursor()
        self.changed.emit()

    def on_hover(self, event):
        vw = self.app.main_window.video_widget
        pos = self._event_pos(vw, event)

        camera = self._drag_camera or self._hit_test(pos)
        if not camera or not camera.last_rect:
            self._mouse_mode = ModifyDirection.NONE
            vw.unsetCursor()
            vw.update()
            return

        margin = max(30, camera.last_rect.width() * 0.15)
        t = QTransform()
        cx, cy = camera.last_rect.center().x(), camera.last_rect.center().y()
        t.translate(cx, cy)
        t.rotate(camera.rotation)
        t.translate(-cx, -cy)

        near_corner = False
        for corner in (
            camera.last_rect.topLeft(),
            camera.last_rect.topRight(),
            camera.last_rect.bottomLeft(),
            camera.last_rect.bottomRight(),
        ):
            screen_c = t.map(corner)
            if math.hypot(pos.x() - screen_c.x(), pos.y() - screen_c.y()) < margin:
                near_corner = True
                break

        if near_corner:
            self._mouse_mode = ModifyDirection.CORNER
            vw.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self._mouse_mode = ModifyDirection.MOVE
            vw.setCursor(Qt.CursorShape.SizeAllCursor)

        if self._drag_camera is None:
            self._drag_camera = camera
        vw.update()

    def on_drag(self, event):
        camera = self._drag_camera
        if (
            camera is None
            or self._mouse_mode == ModifyDirection.NONE
            or not self._drag_start_pos
        ):
            return

        vw = self.app.main_window.video_widget
        pos = self._event_pos(vw, event)

        sw, sh = self.recording.scene.width, self.recording.scene.height

        if self._mouse_mode == ModifyDirection.MOVE:
            dx = pos.x() - self._drag_start_pos.x()
            dy = pos.y() - self._drag_start_pos.y()

            camera.offset_x += -dx / sw if camera.anchor_right else dx / sw
            camera.offset_y += -dy / sh if camera.anchor_bottom else dy / sh

            self._drag_start_pos = pos

        elif self._mouse_mode == ModifyDirection.CORNER:
            center = self._start_geometry.center()
            cx, cy = center.x(), center.y()

            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                angle1 = math.degrees(
                    math.atan2(
                        self._drag_start_pos.y() - cy, self._drag_start_pos.x() - cx
                    )
                )
                angle2 = math.degrees(math.atan2(pos.y() - cy, pos.x() - cx))
                diff = (angle2 - angle1 + 180) % 360 - 180
                camera.rotation = (self._start_rotation + diff + 180) % 360 - 180
            else:
                transform = QTransform()
                transform.translate(cx, cy)
                transform.rotate(self._start_rotation)
                transform.translate(-cx, -cy)

                inverted, invertible = transform.inverted()
                if invertible:
                    local_pos = inverted.map(pos)
                    local_start = inverted.map(self._drag_start_pos)

                    dist_start = math.hypot(local_start.x() - cx, local_start.y() - cy)
                    dist_current = math.hypot(local_pos.x() - cx, local_pos.y() - cy)

                    if dist_start > 0:
                        camera.scale = max(
                            0.1, self._start_scale * dist_current / dist_start
                        )

        self.changed.emit()
        vw.update()

    def _step_frame(self, forward: bool) -> None:
        visible = self._visible_cameras()
        if not visible:
            return

        ts_array = visible[0].timestamps
        if len(ts_array) == 0:
            return

        if forward:
            idx = int(np.searchsorted(ts_array, self._last_rendered_time, side="right"))
            target_idx = min(len(ts_array) - 1, idx)
        else:
            idx = int(np.searchsorted(ts_array, self._last_rendered_time))
            target_idx = max(0, idx - 1)

        self.app.seek_to(int(ts_array[target_idx]))

    @action
    @action_params(compact=True, icon=QIcon.fromTheme("media-seek-backward"))
    def previous_frame(self):
        self._step_frame(forward=False)

    @action
    @action_params(compact=True, icon=QIcon.fromTheme("media-seek-forward"))
    def next_frame(self):
        self._step_frame(forward=True)

    # ------------------------------------------------------------------ #
    # Surface Tracker External Camera Addon                              #
    # ------------------------------------------------------------------ #

    def _make_surface_selector_widget(
        self, label_text: str
    ) -> tuple[QWidget, QComboBox]:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 2, 0, 4)
        layout.addWidget(QLabel(label_text))
        combo = QComboBox()
        layout.addWidget(combo, 1)
        self._populate_surface_combo(combo)
        combo.currentIndexChanged.connect(
            lambda idx, c=combo: self._on_surface_combo_changed(c, idx)
        )
        entry = (row, combo)
        self._surface_selectors.append(entry)
        row.destroyed.connect(lambda _=None, e=entry: self._drop_surface_selector(e))
        return row, combo

    def _drop_surface_selector(self, entry: tuple[QWidget, QComboBox]) -> None:
        with contextlib.suppress(ValueError):
            self._surface_selectors.remove(entry)

    def _populate_surface_combo(self, combo: QComboBox) -> None:
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem(SCENE_CROP_LABEL, "")
            for cam in self._cameras:
                if cam.video_path:
                    combo.addItem(cam.name, cam.name)
            idx = combo.findData(self._surface_camera_name)
            combo.setCurrentIndex(max(idx, 0))
        finally:
            combo.blockSignals(False)

    def _refresh_surface_combos(self) -> None:
        valid_names = {c.name for c in self._cameras if c.video_path}
        if self._surface_camera_name and self._surface_camera_name not in valid_names:
            self._surface_camera_name = ""
        for _row, combo in list(self._surface_selectors):
            with contextlib.suppress(RuntimeError):
                self._populate_surface_combo(combo)

    def _sync_surface_combos(self) -> None:
        for _row, combo in list(self._surface_selectors):
            with contextlib.suppress(RuntimeError):
                combo.blockSignals(True)
                try:
                    idx = combo.findData(self._surface_camera_name)
                    combo.setCurrentIndex(max(idx, 0))
                finally:
                    combo.blockSignals(False)

    def _on_surface_combo_changed(self, combo: QComboBox, idx: int) -> None:
        data = combo.itemData(idx)
        self.surface_camera_name = str(data) if data else ""

    def _refresh_surface_views(self) -> None:
        st = Plugin.get_instance_by_name("SurfaceTrackingPlugin")
        if st is None:
            return
        for surface in getattr(st, "surfaces", []):
            win = getattr(surface, "preview_window", None)
            if win is not None and hasattr(win, "view_widget"):
                with contextlib.suppress(RuntimeError):
                    win.view_widget.update()

    def _attach_surface_sidebar_selector(self) -> None:
        main_window = getattr(self.app, "main_window", None)
        panel = getattr(main_window, "settings_panel", None)
        expanders = getattr(panel, "plugin_class_expanders", None)
        if not expanders or "SurfaceTrackingPlugin" not in expanders:
            return
        expander = expanders["SurfaceTrackingPlugin"]
        content = getattr(expander, "content_widget", None)
        layout = content.layout() if content is not None else expander.layout()
        if layout is None or getattr(expander, "_ext_cam_selector", None) is not None:
            return
        row, _ = self._make_surface_selector_widget("Surface Video:")
        if isinstance(layout, QGridLayout):
            layout.addWidget(row, layout.rowCount(), 0, 1, max(1, layout.columnCount()))
        else:
            layout.addWidget(row)
        expander._ext_cam_selector = row

    def _attach_surface_view_selector(self, view_window: Any) -> None:
        layout = getattr(view_window, "options_container_layout", None)
        if (
            layout is None
            or getattr(view_window, "_ext_cam_selector", None) is not None
        ):
            return
        row, _ = self._make_surface_selector_widget("Video Source:")
        layout.insertWidget(0, row)
        view_window._ext_cam_selector = row

    def _detach_surface_tracker_ui(self) -> None:
        self._surface_camera_name = ""
        self._ext_marker_cache.clear()
        self._ext_homography_cache.clear()
        self._ext_surf_to_cam_cache.clear()
        for row, _combo in list(self._surface_selectors):
            with contextlib.suppress(RuntimeError):
                parent = row.parentWidget()
                if (
                    parent is not None
                    and getattr(parent, "_ext_cam_selector", None) is row
                ):
                    parent._ext_cam_selector = None
                row.setParent(None)
                row.deleteLater()
        self._surface_selectors.clear()
        main_window = getattr(self.app, "main_window", None)
        panel = getattr(main_window, "settings_panel", None)
        expanders = getattr(panel, "plugin_class_expanders", None)
        if expanders and "SurfaceTrackingPlugin" in expanders:
            expanders["SurfaceTrackingPlugin"]._ext_cam_selector = None
        self._refresh_surface_views()

    def _get_apriltag_detector(self) -> Any:
        if self._apriltag_detector is None:
            self._apriltag_detector = pupil_apriltags.Detector(
                families="tag36h11",
                nthreads=2,
                quad_decimate=2.0,
                decode_sharpening=1.0,
            )
        return self._apriltag_detector

    def _get_ext_frame_bgr(
        self, camera: ExternalCamera, time_in_recording: int
    ) -> tuple[int, np.ndarray] | None:
        if camera.reader is None or len(camera.timestamps) == 0:
            return None
        idx = int(np.searchsorted(camera.timestamps, time_in_recording))
        if idx >= len(camera.timestamps):
            idx = len(camera.timestamps) - 1
        elif idx > 0 and camera.timestamps[idx] > time_in_recording:
            idx -= 1
        if idx != camera._last_idx:
            try:
                camera._last_frame = camera.reader[idx]
                camera._last_idx = idx
            except Exception:
                logger.exception(f"ExternalCamera: Error reading frame {idx}")
                return None
        if (
            camera._last_frame is None
            or getattr(camera._last_frame, "bgr", None) is None
        ):
            return None
        return idx, camera._last_frame.bgr

    def _crop_surface_from_external(
        self, surface: Any, time_in_recording: int
    ) -> np.ndarray | None:
        if not self._surface_camera_name or surface.tracker_surface is None:
            return None
        camera = next(
            (c for c in self._cameras if c.name == self._surface_camera_name), None
        )
        if camera is None:
            return None

        render_w, render_h = surface.preview_options.render_size
        if render_w <= 0 or render_h <= 0:
            return None

        if time_in_recording == -1:
            time_in_recording = neon_player.instance().current_ts

        frame_res = self._get_ext_frame_bgr(camera, time_in_recording)
        if frame_res is None:
            return None
        ext_idx, bgr = frame_res

        h_key = (camera.video_path, surface.uid, (render_w, render_h))
        homography = self._ext_homography_cache.get(h_key)
        cached = self._ext_marker_cache.get(camera.video_path)
        need_detect = homography is None or (
            cached is None or abs(ext_idx - cached[0]) >= 30
        )

        if need_detect:
            if cached is not None and cached[0] == ext_idx:
                detections = cached[1]
            else:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                detections = self._get_apriltag_detector().detect(gray)
                self._ext_marker_cache[camera.video_path] = (ext_idx, detections)

            surf_markers = surface.tracker_surface.markers
            matched = [d for d in detections if d.tag_id in surf_markers]
            if matched:
                src_pts = np.vstack([d.corners for d in matched]).astype(np.float64)
                dst_pts = np.vstack([surf_markers[d.tag_id] for d in matched]).astype(
                    np.float64
                ) * np.array([render_w, render_h], dtype=np.float64)
                new_h, _ = cv2.findHomography(src_pts, dst_pts)
                if new_h is not None:
                    homography = new_h
                    self._ext_homography_cache[h_key] = new_h

        if homography is None:
            return None

        return cv2.warpPerspective(bgr, homography, (render_w, render_h))

    def _get_surface_to_ext_homography(
        self, camera: ExternalCamera, surface: Any, time_in_recording: int
    ) -> tuple[np.ndarray, int, int] | None:
        if surface.tracker_surface is None:
            return None
        frame_res = self._get_ext_frame_bgr(camera, time_in_recording)
        if frame_res is None:
            return None
        ext_idx, bgr = frame_res
        ext_h, ext_w = bgr.shape[:2]

        key = (camera.video_path, surface.uid)
        h_s2e = self._ext_surf_to_cam_cache.get(key)
        cached = self._ext_marker_cache.get(camera.video_path)
        need_detect = h_s2e is None or cached is None or abs(ext_idx - cached[0]) >= 30

        if need_detect:
            if cached is not None and cached[0] == ext_idx:
                detections = cached[1]
            else:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                detections = self._get_apriltag_detector().detect(gray)
                self._ext_marker_cache[camera.video_path] = (ext_idx, detections)

            surf_markers = surface.tracker_surface.markers
            matched = [d for d in detections if d.tag_id in surf_markers]
            if matched:
                surf_pts = np.vstack([surf_markers[d.tag_id] for d in matched]).astype(
                    np.float64
                )
                ext_pts = np.vstack([d.corners for d in matched]).astype(np.float64)
                new_h, _ = cv2.findHomography(surf_pts, ext_pts)
                if new_h is not None:
                    h_s2e = new_h
                    self._ext_surf_to_cam_cache[key] = new_h

        return (h_s2e, ext_w, ext_h) if h_s2e is not None else None

    def _render_surface_gaze_overlay(
        self,
        painter: QPainter,
        width: float,
        height: float,
        time_in_recording: int,
        cam_name: str,
    ) -> None:
        if (
            self.recording is None
            or not self._surface_camera_name
            or cam_name != self._surface_camera_name
        ):
            return
        st = Plugin.get_instance_by_name("SurfaceTrackingPlugin")
        gaze_plugin = Plugin.get_instance_by_name("GazeDataPlugin")
        if st is None or gaze_plugin is None or not getattr(st, "surfaces", None):
            return

        camera = next((c for c in self._cameras if c.name == cam_name), None)
        if camera is None:
            return

        scene_idx = self.get_scene_idx_for_time(time_in_recording)
        if scene_idx < 0 or scene_idx >= len(self.recording.scene):
            return

        scene_gazes = gaze_plugin.get_gazes_for_scene(scene_idx).point
        if len(scene_gazes) == 0:
            return

        from pupil_labs.camera import perspective_transform

        st_cam = st.camera
        undist_gazes = st_cam.undistort_points(scene_gazes)
        scene_w = float(self.recording.scene.width)
        scene_h = float(self.recording.scene.height)
        offset_gazes = undist_gazes + np.array([
            gaze_plugin.offset_x * scene_w,
            gaze_plugin.offset_y * scene_h,
        ])

        for surface in st.surfaces:
            locs = st.surface_locations.get(surface.uid)
            if not locs or scene_idx >= len(locs) or locs[scene_idx] is None:
                continue
            s2e_res = self._get_surface_to_ext_homography(
                camera, surface, time_in_recording
            )
            if s2e_res is None:
                continue
            h_s2e, ext_w, ext_h = s2e_res
            img_to_surf = locs[scene_idx][0]

            viz_list = getattr(
                getattr(surface, "preview_options", None), "visualizations", None
            ) or getattr(gaze_plugin, "_visualizations", [])

            painter.save()
            try:
                painter.scale(width / ext_w, height / ext_h)
                for viz in viz_list:
                    base_pts = offset_gazes if viz.use_offset else undist_gazes
                    surf_pts = perspective_transform(base_pts, img_to_surf)
                    in_bounds = np.all((surf_pts >= -0.2) & (surf_pts <= 1.2), axis=1)
                    if not np.any(in_bounds):
                        continue
                    ext_pts = perspective_transform(surf_pts[in_bounds], h_s2e)
                    agg_pts = viz._aggregation.apply(ext_pts)
                    if len(agg_pts) > 0:
                        viz.render(painter, agg_pts)
            finally:
                painter.restore()
