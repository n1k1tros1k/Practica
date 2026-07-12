"""Геометрия BEV и проверка прямолинейности.

Используем координаты земли ``(X, Z)``
``X`` направлена вправо относительно самолёта, ``Z`` вперёд.
Камера горизонтальная, поверхность аэродрома плоская.
"""

from dataclasses import dataclass
import math

import numpy as np

from .config import AlgorithmConfig, CameraConfig


@dataclass(frozen=True, slots=True)
class LineFit:
    """Результат аппроксимации одного локального участка разметки."""

    line_index: int
    a: float  # Коэффициент наклона в уравнении X = a * Z + b.
    b: float
    signed_offset_m: float
    angle_deg: float
    rmse_perp_m: float
    p95_perp_m: float
    inlier_ratio: float
    forward_span_m: float
    point_count: int
    inlier_count: int
    closest_point_m: float
    local_angle_range_deg: float
    local_start_z_m: float
    local_end_z_m: float
    invalid_reason: str
    is_straight: bool
    calculation_points: np.ndarray


def pixels_to_ground(
    image_points: np.ndarray,
    camera: CameraConfig,
    algorithm: AlgorithmConfig,
) -> np.ndarray:
    """Переводим точки изображения ``(u, v)`` в координаты земли ``(X, Z)``

    Формулы это частный случай pinhole модели для горизонтальной
    камеры над плоской поверхностью

    ``Z = h * fy / (v - cy)``
    ``X = h * (u - cx) * fy / (fx * (v - cy))``

    Точки около горизонта и точки вне рабочего диапазона по Z отбрасываем.
    """
    if image_points.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    u = image_points[:, 0].astype(np.float64)
    v = image_points[:, 1].astype(np.float64)

    # Выше горизонта луч не пересекает плоскость земли перед камерой.
    visible_ground = v > max(
        camera.cy_px + 1.0,
        float(algorithm.min_image_y_px),
    )
    u = u[visible_ground]
    v = v[visible_ground]
    if len(u) == 0:
        return np.empty((0, 2), dtype=np.float64)

    denominator = v - camera.cy_px
    z = camera.camera_height_m * camera.fy_px / denominator
    x = (
        camera.camera_height_m
        * (u - camera.cx_px)
        * camera.fy_px
        / (camera.fx_px * denominator)
    )

    valid = (
        np.isfinite(x)
        & np.isfinite(z)
        & (z >= algorithm.min_forward_m)
        & (z <= algorithm.max_forward_m)
    )
    points = np.column_stack((x[valid], z[valid]))
    if len(points) == 0:
        return points

    # Сортировка по Z упрощает работу с линией от ближней точки к дальней.
    return points[np.argsort(points[:, 1])]


def ground_to_pixels(
    points_xz: np.ndarray,
    camera: CameraConfig,
) -> np.ndarray:
    """Выполняем обратное преобразование из ``(X, Z)`` в пиксели ``(u, v)``."""
    if points_xz.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    x = points_xz[:, 0].astype(np.float64)
    z = points_xz[:, 1].astype(np.float64)
    valid = np.isfinite(x) & np.isfinite(z) & (z > 1e-6)
    x = x[valid]
    z = z[valid]
    if len(z) == 0:
        return np.empty((0, 2), dtype=np.float64)

    # Стандартная перспективная проекция pinhole камеры.
    u = camera.cx_px + camera.fx_px * x / z
    v = camera.cy_px + camera.fy_px * camera.camera_height_m / z
    return np.column_stack((u, v))


def _least_squares_x_from_z(
    points_xz: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    """Строим прямую ``X = aZ + b`` МНК."""
    z = points_xz[mask, 1]
    x = points_xz[mask, 0]
    matrix = np.column_stack((z, np.ones_like(z)))
    solution, _, _, _ = np.linalg.lstsq(matrix, x, rcond=None)
    return float(solution[0]), float(solution[1])


def _closest_position_on_polyline(
    points_xz: np.ndarray,
) -> tuple[float, float]:
    """Находим расстояние от самолёта до конечной видимой полилинии.

    Расстояние считается до её реальных отрезков а не до бесконечного
    продолжения аппроксимирующей прямой и возвращаем координату Z
    ближайшей точки, с которой начинается локальный участок.
    """
    if len(points_xz) == 0:
        return math.inf, math.inf
    if len(points_xz) == 1:
        point = points_xz[0]
        return float(np.linalg.norm(point)), float(point[1])

    points = points_xz[np.argsort(points_xz[:, 1])]
    vertex_distances = np.linalg.norm(points, axis=1)
    vertex_index = int(np.argmin(vertex_distances))
    best_distance = float(vertex_distances[vertex_index])
    best_z = float(points[vertex_index, 1])

    # Проверяем не только вершины но и внутренние точки каждого отрезка.
    for start, end in zip(points[:-1], points[1:]):
        direction = end - start
        length_squared = float(np.dot(direction, direction))
        if length_squared <= 1e-12:
            continue

        position = float(-np.dot(start, direction) / length_squared)
        position = min(1.0, max(0.0, position))
        closest = start + position * direction
        distance = float(np.linalg.norm(closest))

        if distance < best_distance:
            best_distance = distance
            best_z = float(closest[1])

    return best_distance, best_z


def _extract_local_forward_segment(
    points_xz: np.ndarray,
    closest_z_m: float,
    window_m: float,
) -> np.ndarray:
    """Выбираем ближайший участок линии длиной до ``window_m`` по оси Z.

    Это не даёт дальнему повороту испортить расчёт по прямому участку,
    который находится перед самолётом.
    """
    if len(points_xz) == 0 or not math.isfinite(closest_z_m):
        return np.empty((0, 2), dtype=np.float64)

    points = points_xz[np.argsort(points_xz[:, 1])]
    start_z = max(float(points[0, 1]), closest_z_m)
    end_z = start_z + max(float(window_m), 0.0)
    tolerance = 1e-9

    local = points[
        (points[:, 1] >= start_z - tolerance)
        & (points[:, 1] <= end_z + tolerance)
    ]

    # Сохраняем одну точку перед границей чтобы участок не обрывался резко.
    below = np.flatnonzero(points[:, 1] < start_z - tolerance)
    if len(below) and len(local):
        local = np.vstack((points[below[-1]][None, :], local))

    # Запасной вариант для очень короткой линии.
    if len(local) < 2 and len(points) >= 2:
        nearest_index = int(np.argmin(np.abs(points[:, 1] - start_z)))
        left = max(0, nearest_index - 1)
        right = min(len(points), left + 2)
        left = max(0, right - 2)
        local = points[left:right]

    return local


def _local_angle_range(
    points_xz: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Проверяем меняется ли направление линии внутри локального участка.

    Одного RMSE недостаточно ведь короткая плавная дуга тоже может неплохо
    приближаться одной прямой. так что точки делим на ближнюю, среднюю
    и дальнюю части. Для каждой строим свою прямую, после чего
    возвращаем разницу между максимальным и минимальным углом.
    """
    points = points_xz[mask]
    if len(points) < 6:
        return 180.0

    points = points[np.argsort(points[:, 1])]
    angles: list[float] = []

    for chunk in np.array_split(points, 3):
        if len(chunk) < 2 or float(np.ptp(chunk[:, 1])) <= 1e-9:
            return 180.0

        chunk_mask = np.ones(len(chunk), dtype=bool)
        a, _ = _least_squares_x_from_z(chunk, chunk_mask)
        angles.append(float(math.degrees(math.atan(a))))

    return float(max(angles) - min(angles))


def _robust_fit_line(
    calculation_points_xz: np.ndarray,
    line_index: int,
    closest_point_m: float,
    algorithm: AlgorithmConfig,
) -> LineFit | None:
    """Строим прямую, удаляем выбросы и оцениваем качество участка."""
    if len(calculation_points_xz) < 2:
        return None

    mask = np.ones(len(calculation_points_xz), dtype=bool)

    # На каждой итерации строим прямую и исключаем точки с большим
    # перпендикулярным отклонением. Останавливаемся когда есть стабильность.
    for _ in range(algorithm.robust_iterations):
        if int(mask.sum()) < 2:
            return None

        a, b = _least_squares_x_from_z(calculation_points_xz, mask)
        residual = (
            calculation_points_xz[:, 0]
            - (a * calculation_points_xz[:, 1] + b)
        ) / math.sqrt(1.0 + a * a)

        # Медиана и MAD устойчивее к единичным сильным выбросам чем среднее.
        center = float(np.median(residual[mask]))
        mad = float(np.median(np.abs(residual[mask] - center)))
        robust_scale = 1.4826 * mad
        gate = max(
            algorithm.robust_min_gate_m,
            algorithm.robust_sigma * robust_scale,
        )
        new_mask = np.abs(residual - center) <= gate

        if np.array_equal(new_mask, mask):
            break
        mask = new_mask

    inlier_count = int(mask.sum())
    if inlier_count < 2:
        return None

    # После удаления выбросов строим итоговую прямую ещё разок.
    a, b = _least_squares_x_from_z(calculation_points_xz, mask)
    residual = (
        calculation_points_xz[:, 0]
        - (a * calculation_points_xz[:, 1] + b)
    ) / math.sqrt(1.0 + a * a)
    residual_inliers = np.abs(residual[mask])

    rmse = float(np.sqrt(np.mean(np.square(residual_inliers))))
    p95 = float(np.percentile(residual_inliers, 95))
    forward_span = float(np.ptp(calculation_points_xz[mask, 1]))
    inlier_ratio = float(mask.mean())

    # Кратчайшее расстояние от (0, 0) до X = aZ + b.
    signed_offset = float(b / math.sqrt(1.0 + a * a))
    # Угол разметки относительно направления самолёта по оси Z.
    angle_deg = float(math.degrees(math.atan(a)))
    local_angle_range = _local_angle_range(calculation_points_xz, mask)

    # Участок считается пригодным только при выполнении всех условий
    failures: list[str] = []
    if inlier_count < algorithm.min_points:
        failures.append("too_few_points")
    if forward_span < algorithm.min_forward_span_m:
        failures.append("too_short")
    if inlier_ratio < algorithm.min_inlier_ratio:
        failures.append("too_few_inliers")
    if rmse > algorithm.max_rmse_perp_m:
        failures.append("rmse")
    if p95 > algorithm.max_p95_perp_m:
        failures.append("p95")
    if local_angle_range > algorithm.max_local_angle_range_deg:
        failures.append("direction_change")

    inlier_points = calculation_points_xz[mask]
    local_z = inlier_points[:, 1]
    is_straight = not failures

    return LineFit(
        line_index=line_index,
        a=a,
        b=b,
        signed_offset_m=signed_offset,
        angle_deg=angle_deg,
        rmse_perp_m=rmse,
        p95_perp_m=p95,
        inlier_ratio=inlier_ratio,
        forward_span_m=forward_span,
        point_count=len(calculation_points_xz),
        inlier_count=inlier_count,
        closest_point_m=closest_point_m,
        local_angle_range_deg=local_angle_range,
        local_start_z_m=float(np.min(local_z)),
        local_end_z_m=float(np.max(local_z)),
        invalid_reason="straight" if is_straight else ",".join(failures),
        is_straight=is_straight,
        calculation_points=inlier_points,
    )


def analyse_polylines(
    polylines: list[np.ndarray],
    camera: CameraConfig,
    algorithm: AlgorithmConfig,
) -> tuple[list[LineFit], LineFit | None]:
    """Анализируем все линии кадра и выбираем ближайшую видимую линию."""
    fits: list[LineFit] = []

    for index, polyline in enumerate(polylines):
        ground_points = pixels_to_ground(polyline, camera, algorithm)
        if len(ground_points) < 2:
            continue

        visible_distance, closest_z = _closest_position_on_polyline(
            ground_points
        )
        local_points = _extract_local_forward_segment(
            ground_points,
            closest_z,
            algorithm.local_fit_forward_window_m,
        )
        fit = _robust_fit_line(
            local_points,
            index,
            visible_distance,
            algorithm,
        )
        if fit is not None:
            fits.append(fit)

    # На этом этапе выбирается геометрически ближайшая линия.
    # Окончательное решение с учётом предыдущих кадров принимает трекер
    selected = min(
        fits,
        key=lambda item: item.closest_point_m,
    ) if fits else None
    return fits, selected
