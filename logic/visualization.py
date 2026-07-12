"""Отрисовка выбранной линии, числовых значений и BEV"""

from functools import lru_cache

import cv2
import numpy as np

from .config import AlgorithmConfig, CameraConfig
from .geometry import LineFit, ground_to_pixels
from .tracker import TrackedMeasurement


# OpenCV использует порядок каналов BGR.
BLUE = (255, 70, 30)
ORANGE = (0, 165, 255)
WHITE = (240, 240, 240)
BLACK = (0, 0, 0)


def _polyline_int(points: np.ndarray) -> np.ndarray:
    """Приводим массив точек к формату который ожидает cv2.polylines."""
    return np.rint(points).astype(np.int32).reshape((-1, 1, 2))


def draw_selected_line(
    frame: np.ndarray,
    selected: LineFit | None,
    camera: CameraConfig,
) -> None:
    """Рисуем на исходном кадре только выбранные пригодные участки линии"""
    if selected is None or not selected.is_straight:
        return

    # Точки хранятся в метрах поэтому для рисования переводим их обратно
    local_pixels = ground_to_pixels(selected.calculation_points, camera)
    if len(local_pixels) == 0:
        return

    valid = (
        np.isfinite(local_pixels[:, 0])
        & np.isfinite(local_pixels[:, 1])
        & (local_pixels[:, 0] >= 0.0)
        & (local_pixels[:, 0] < frame.shape[1])
        & (local_pixels[:, 1] >= 0.0)
        & (local_pixels[:, 1] < frame.shape[0])
    )
    local_pixels = local_pixels[valid]

    if len(local_pixels) >= 2:
        cv2.polylines(
            frame,
            [_polyline_int(local_pixels)],
            False,
            BLUE,
            5,
            cv2.LINE_AA,
        )


def _bev_bounds(
    panel_x: int,
    panel_y: int,
    panel_w: int,
    panel_h: int,
) -> tuple[int, int, int, int]:
    """Возвращаем границы рабочей области внутри рамки BEV"""
    return (
        panel_x + 24,
        panel_x + panel_w - 24,
        panel_y + 32,
        panel_y + panel_h - 24,
    )


def _metric_to_bev_pixel(
    x_m: float,
    z_m: float,
    panel_x: int,
    panel_y: int,
    panel_w: int,
    panel_h: int,
    algorithm: AlgorithmConfig,
) -> tuple[int, int]:
    """Переводим метрические координаты ``(X, Z)`` в пиксели BEV"""
    usable_left, usable_right, usable_top, usable_bottom = _bev_bounds(
        panel_x,
        panel_y,
        panel_w,
        panel_h,
    )
    center_x = (usable_left + usable_right) / 2.0
    half_width = (usable_right - usable_left) / 2.0

    px = center_x + (x_m / algorithm.bev_lateral_range_m) * half_width
    py = usable_bottom - (z_m / algorithm.bev_forward_range_m) * (
        usable_bottom - usable_top
    )
    return int(round(px)), int(round(py))


@lru_cache(maxsize=8)
def _bev_remap_maps(
    output_width: int,
    output_height: int,
    source_width: int,
    source_height: int,
    cx_px: float,
    cy_px: float,
    fx_px: float,
    fy_px: float,
    camera_height_m: float,
    lateral_range_m: float,
    forward_range_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Строим карты для переноса исходного изображения в вид сверху

    Для каждого пикселя BEV сначала задаются координаты земли ``(X, Z)``
    затем по обратной pinhole проекции находится соответствующий пиксель
    исходного кадра. Карты кэшируются потому что параметры камеры и размер
    панели между кадрами обычно не меняются.
    """
    px = np.arange(output_width, dtype=np.float32)
    py = np.arange(output_height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(px, py)

    center_x = (output_width - 1) / 2.0
    half_width = max(center_x, 1.0)
    x_m = ((grid_x - center_x) / half_width) * lateral_range_m

    denominator = max(output_height - 1, 1)
    z_m = ((output_height - 1 - grid_y) / denominator) * forward_range_m

    valid_z = z_m > 0.05
    safe_z = np.where(valid_z, z_m, 1.0)
    map_x = cx_px + fx_px * x_m / safe_z
    map_y = cy_px + fy_px * camera_height_m / safe_z

    valid = (
        valid_z
        & (map_x >= 0.0)
        & (map_x <= source_width - 1)
        & (map_y >= cy_px)
        & (map_y <= source_height - 1)
    )
    map_x = np.where(valid, map_x, -1.0).astype(np.float32)
    map_y = np.where(valid, map_y, -1.0).astype(np.float32)
    return map_x, map_y


def _make_bev_background(
    source_image: np.ndarray,
    camera: CameraConfig,
    algorithm: AlgorithmConfig,
    output_width: int,
    output_height: int,
) -> np.ndarray:
    """Формируем фоновое изображение BEV с помощью cv2.remap."""
    if output_width <= 0 or output_height <= 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    map_x, map_y = _bev_remap_maps(
        output_width,
        output_height,
        source_image.shape[1],
        source_image.shape[0],
        camera.cx_px,
        camera.cy_px,
        camera.fx_px,
        camera.fy_px,
        camera.camera_height_m,
        algorithm.bev_lateral_range_m,
        algorithm.bev_forward_range_m,
    )

    bev = cv2.remap(
        source_image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=BLACK,
    )
    return cv2.convertScaleAbs(bev, alpha=0.68, beta=0)


def _map_metric_polyline_to_bev(
    points_xz: np.ndarray,
    panel_x: int,
    panel_y: int,
    panel_w: int,
    panel_h: int,
    algorithm: AlgorithmConfig,
) -> np.ndarray:
    """Переводим целую полилинию из метров в координаты BEV"""
    return np.asarray(
        [
            _metric_to_bev_pixel(
                float(x),
                float(z),
                panel_x,
                panel_y,
                panel_w,
                panel_h,
                algorithm,
            )
            for x, z in points_xz
        ],
        dtype=np.int32,
    ).reshape((-1, 1, 2))


def draw_bev_panel(
    frame: np.ndarray,
    source_image: np.ndarray,
    selected: LineFit | None,
    camera: CameraConfig,
    algorithm: AlgorithmConfig,
) -> None:
    """Рисуем в правом нижнем углу вид сверху и выбранную линию"""
    height, width = frame.shape[:2]
    panel_w = min(360, max(260, width // 5))
    panel_h = min(310, max(230, height // 3))
    panel_x = width - panel_w - 24
    panel_y = height - panel_h - 24

    cv2.rectangle(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        BLACK,
        -1,
    )

    usable_left, usable_right, usable_top, usable_bottom = _bev_bounds(
        panel_x,
        panel_y,
        panel_w,
        panel_h,
    )
    inner_w = usable_right - usable_left + 1
    inner_h = usable_bottom - usable_top + 1
    bev_background = _make_bev_background(
        source_image,
        camera,
        algorithm,
        inner_w,
        inner_h,
    )
    frame[
        usable_top : usable_bottom + 1,
        usable_left : usable_right + 1,
    ] = bev_background

    cv2.rectangle(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        WHITE,
        1,
    )
    cv2.putText(
        frame,
        "BEV",
        (panel_x + 12, panel_y + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        WHITE,
        1,
        cv2.LINE_AA,
    )

    origin = _metric_to_bev_pixel(
        0.0,
        0.0,
        panel_x,
        panel_y,
        panel_w,
        panel_h,
        algorithm,
    )
    forward_end = _metric_to_bev_pixel(
        0.0,
        algorithm.bev_forward_range_m,
        panel_x,
        panel_y,
        panel_w,
        panel_h,
        algorithm,
    )

    if selected is not None and selected.is_straight:
        # Сначала рисуем реальные точки оставшиеся после удаления выбросов
        local = selected.calculation_points
        local = local[
            (local[:, 1] >= 0.0)
            & (local[:, 1] <= algorithm.bev_forward_range_m)
            & (np.abs(local[:, 0]) <= algorithm.bev_lateral_range_m)
        ]

        if len(local) >= 2:
            local = local[np.argsort(local[:, 1])]
            cv2.polylines(
                frame,
                [
                    _map_metric_polyline_to_bev(
                        local,
                        panel_x,
                        panel_y,
                        panel_w,
                        panel_h,
                        algorithm,
                    )
                ],
                False,
                BLUE,
                4,
                cv2.LINE_AA,
            )

        # Затем поверх показываем аппроксимирующую прямую X = aZ + b.
        fit_end_z = min(
            selected.local_end_z_m,
            algorithm.bev_forward_range_m,
        )
        z_samples = np.linspace(0.0, fit_end_z, 80)
        x_samples = selected.a * z_samples + selected.b
        inside = np.abs(x_samples) <= algorithm.bev_lateral_range_m

        if int(inside.sum()) >= 2:
            fitted_line = np.column_stack(
                (x_samples[inside], z_samples[inside])
            )
            cv2.polylines(
                frame,
                [
                    _map_metric_polyline_to_bev(
                        fitted_line,
                        panel_x,
                        panel_y,
                        panel_w,
                        panel_h,
                        algorithm,
                    )
                ],
                False,
                BLUE,
                3,
                cv2.LINE_AA,
            )

    # Оранжевая стрелка показывает продольную ось и направление вперёд.
    cv2.arrowedLine(
        frame,
        (origin[0], origin[1] - 3),
        (forward_end[0], forward_end[1] + 7),
        ORANGE,
        3,
        cv2.LINE_AA,
        tipLength=0.07,
    )

    aircraft = np.array(
        [
            [origin[0], origin[1] - 12],
            [origin[0] - 10, origin[1] + 8],
            [origin[0], origin[1] + 4],
            [origin[0] + 10, origin[1] + 8],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [aircraft], WHITE)

    cv2.putText(
        frame,
        "X right",
        (panel_x + 8, panel_y + panel_h - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        WHITE,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Z forward",
        (panel_x + panel_w - 88, panel_y + panel_h - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        WHITE,
        1,
        cv2.LINE_AA,
    )


def draw_info_panel(
    frame: np.ndarray,
    selected: LineFit | None,
    tracked: TrackedMeasurement | None,
) -> None:
    """Показываем сглаженные значения смещения и угла"""
    width = frame.shape[1]
    panel_w = min(330, max(285, width // 5))
    panel_h = 112
    x0 = width - panel_w - 24
    y0 = 24

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x0, y0),
        (x0 + panel_w, y0 + panel_h),
        BLACK,
        -1,
    )
    cv2.addWeighted(overlay, 0.84, frame, 0.16, 0.0, frame)
    cv2.rectangle(
        frame,
        (x0, y0),
        (x0 + panel_w, y0 + panel_h),
        WHITE,
        1,
    )

    if selected is not None and selected.is_straight and tracked is not None:
        dist_text = f"dist: {abs(tracked.offset_m):.2f} m"
        angle_text = f"angle: {tracked.angle_deg:.2f} deg"
        text_color = BLUE
    else:
        dist_text = "dist: --"
        angle_text = "angle: --"
        text_color = WHITE

    cv2.putText(
        frame,
        dist_text,
        (x0 + 16, y0 + 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.76,
        text_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        angle_text,
        (x0 + 16, y0 + 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.76,
        text_color,
        2,
        cv2.LINE_AA,
    )


def render_frame(
    image: np.ndarray,
    selected: LineFit | None,
    tracked: TrackedMeasurement | None,
    camera: CameraConfig,
    algorithm: AlgorithmConfig,
) -> np.ndarray:
    """Собираем готовый кадр фон, выбранная линия, числа и BEV"""
    if algorithm.grayscale_background:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        source_frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        source_frame = image.copy()

    frame = source_frame.copy()
    draw_selected_line(frame, selected, camera)
    draw_info_panel(frame, selected, tracked)
    draw_bev_panel(frame, source_frame, selected, camera, algorithm)
    return frame
