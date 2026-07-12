"""Параметры камеры, геометрии, проверки прямолинейности и трекера."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Параметры pinhole-камеры которые используются в BEV-расчётах.

    допущения: камера установлена горизонтально на высоте 2 м,
    крен и тангаж равны нулю, поверхность аэродрома плоская,
    главная точка находится в центре кадра.

    Ширина сенсора 36 мм рабочее допущение, реальный размер
    матрицы не задан.
    """

    width_px: int = 1920
    height_px: int = 1080
    cx_px: float = 960.0
    cy_px: float = 540.0
    focal_length_mm: float = 35.86422
    sensor_width_mm: float = 36.0
    camera_height_m: float = 2.0
    focal_px_override: float | None = None

    @property
    def sensor_height_mm(self) -> float:
        """Вычисляем высоту сенсора с тем же соотношением сторон, что у кадра."""
        return self.sensor_width_mm * self.height_px / self.width_px

    @property
    def fx_px(self) -> float:
        """Возвращаем горизонтальное фокусное расстояние в пикселях."""
        if self.focal_px_override is not None:
            return float(self.focal_px_override)
        return self.width_px * self.focal_length_mm / self.sensor_width_mm

    @property
    def fy_px(self) -> float:
        """Возвращаем вертикальное фокусное расстояние в пикселях."""
        if self.focal_px_override is not None:
            return float(self.focal_px_override)
        return self.height_px * self.focal_length_mm / self.sensor_height_mm


@dataclass(frozen=True, slots=True)
class AlgorithmConfig:
    """Пороговые значения и настройки всех этапов алгоритма."""

    # Точки около горизонта не берём
    # приводит к большой ошибке после перевода в метры.
    min_image_y_px: int = 650
    min_forward_m: float = 1.5
    max_forward_m: float = 60.0

    # Для расчёта используем только ближайший участок линии.
    # Дальний поворот не должен влиять на прямой участок перед самолётом.
    local_fit_forward_window_m: float = 10.0

    # Условия что участок прямолинейный.
    min_points: int = 8
    min_forward_span_m: float = 6.0
    min_inlier_ratio: float = 0.80
    max_rmse_perp_m: float = 0.12
    max_p95_perp_m: float = 0.25
    max_local_angle_range_deg: float = 4.0

    # Параметры повторной аппроксимации с удалением выбросов.
    robust_min_gate_m: float = 0.08
    robust_sigma: float = 2.8
    robust_iterations: int = 5

    # Коэффициент экспоненциального сглаживания:
    # filtered = alpha * current + (1 - alpha) * previous.
    tracking_alpha: float = 0.35

    # Более строгие условия для запуска расчёта.
    tracking_enter_rmse_m: float = 0.08
    tracking_enter_p95_m: float = 0.18
    tracking_enter_angle_range_deg: float = 3.0
    tracking_enter_confirm_frames: int = 2

    
    # Один неудачный кадр не должен сразу выключать результат.
    tracking_exit_rmse_m: float = 0.16
    tracking_exit_p95_m: float = 0.32
    tracking_exit_angle_range_deg: float = 6.0
    tracking_exit_confirm_frames: int = 3
    tracking_ambiguous_hold_frames: int = 6

    # Новая линия принимается только после устойчивого подтверждения.
    tracking_switch_closer_margin_m: float = 0.50
    tracking_switch_confirm_frames: int = 5
    tracking_match_reference_z_m: float = 12.0
    tracking_match_max_lateral_m: float = 2.0
    tracking_match_max_angle_deg: float = 20.0
    tracking_match_max_distance_m: float = 4.0

    # Через несколько кадров без корректного измерения старое значение сбрасывается.
    tracking_reset_after_invalid: int = 5

    # Параметры выходного видео и небольшой BEV.
    output_fps: float = 30.0
    grayscale_background: bool = True
    bev_lateral_range_m: float = 12.0
    bev_forward_range_m: float = 45.0
