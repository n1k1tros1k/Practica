"""Трекинг выбранной линии между соседними кадрами"""

from dataclasses import dataclass, replace
from .config import AlgorithmConfig
from .geometry import LineFit


@dataclass(frozen=True, slots=True)
class TrackedMeasurement:
    """Сглаженные значения смещения и угла для текущего кадра."""

    offset_m: float
    angle_deg: float


@dataclass(frozen=True, slots=True)
class TrackingResult:
    """Полный результат работы трекера на одном кадре."""

    selected: LineFit | None
    raw_nearest: LineFit | None
    measurement: TrackedMeasurement | None
    calculation_active: bool
    quality_state: str
    switched: bool


class TemporalLineTracker:
    """Сохраняем выбранную линию и состояние расчёта между кадрами.

    Трекер
        не даёт алгоритму случайно перескакивать между соседними линиями
        не включает и не выключает результат из-за одного плохого кадра
        сглаживает небольшие колебания смещения и угла

    Старую прямую трекер не экстраполирует вперёд как отдельный прогноз.
    Если несколько кадров подтверждают поворот или плохое качество,
    расчет отключается.
    """

    def __init__(self, algorithm: AlgorithmConfig) -> None:
        """Создаём трекер и инициализируем счётчики подтверждений"""
        if not 0.0 < algorithm.tracking_alpha <= 1.0:
            raise ValueError("tracking_alpha must be in (0, 1]")

        self.cfg = algorithm

        # Сигнатура выбранной линии: X на фиксированном Z, угол и расстояние.
        self._signature: tuple[float, float, float] | None = None
        self._pending_switch_signature: tuple[float, float, float] | None = None
        self._pending_switch_count = 0

        self._active = False
        self._enter_count = 0
        self._exit_bad_count = 0
        self._ambiguous_count = 0
        self._inactive_count = 0
        self._value: TrackedMeasurement | None = None

    def _signature_for(self, fit: LineFit) -> tuple[float, float, float]:
        """Строим компактное геометрическое описание линии для сравнения."""
        reference_z = self.cfg.tracking_match_reference_z_m
        reference_x = fit.a * reference_z + fit.b
        return reference_x, fit.angle_deg, fit.closest_point_m

    def _signature_is_close(
        self,
        first: tuple[float, float, float],
        second: tuple[float, float, float],
    ) -> bool:
        """Проверяем, могут ли две сигнатуры относиться к одной линии."""
        return (
            abs(first[0] - second[0])
            <= self.cfg.tracking_match_max_lateral_m
            and abs(first[1] - second[1])
            <= self.cfg.tracking_match_max_angle_deg
            and abs(first[2] - second[2])
            <= self.cfg.tracking_match_max_distance_m
        )

    def _match_previous(self, fits: list[LineFit]) -> LineFit | None:
        """Находим среди линий кадра наиболее похожую на предыдущую."""
        if self._signature is None or not fits:
            return None

        previous_x, previous_angle, previous_distance = self._signature
        candidates: list[tuple[float, LineFit]] = []

        for fit in fits:
            signature = self._signature_for(fit)
            if not self._signature_is_close(signature, self._signature):
                continue

            # Все три разницы нормируются своими допустимыми пределами.
            score = (
                abs(signature[0] - previous_x)
                / max(self.cfg.tracking_match_max_lateral_m, 1e-6)
                + abs(signature[1] - previous_angle)
                / max(self.cfg.tracking_match_max_angle_deg, 1e-6)
                + abs(signature[2] - previous_distance)
                / max(self.cfg.tracking_match_max_distance_m, 1e-6)
            )
            candidates.append((score, fit))

        if not candidates:
            return None

        return min(candidates, key=lambda item: item[0])[1]

    def _same_pending_switch(self, fit: LineFit) -> bool:
        """Проверяем подтверждается ли та же новая линия несколько кадров"""
        if self._pending_switch_signature is None:
            return False
        return self._signature_is_close(
            self._signature_for(fit),
            self._pending_switch_signature,
        )

    def _clear_pending_switch(self) -> None:
        """Сбрасываем незавершённое подтверждение переключения"""
        self._pending_switch_signature = None
        self._pending_switch_count = 0

    def _choose_candidate(
        self,
        fits: list[LineFit],
        raw_nearest: LineFit | None,
    ) -> tuple[LineFit | None, bool]:
        """Выбираем линию с учётом предыдущего кадра и задержки переключения"""
        if raw_nearest is None:
            self._clear_pending_switch()
            return None, False

        matched = self._match_previous(fits)
        if matched is None:
            switched = self._signature is not None
            self._clear_pending_switch()
            return raw_nearest, switched

        if matched is raw_nearest:
            self._clear_pending_switch()
            return matched, False

        # Новая линия должна быть заметно ближе иначе остаёмся на старой
        materially_closer = (
            raw_nearest.closest_point_m
            + self.cfg.tracking_switch_closer_margin_m
            < matched.closest_point_m
        )
        if not materially_closer:
            self._clear_pending_switch()
            return matched, False

        # Одно случайное появление новой линии не вызывает переключение
        if self._same_pending_switch(raw_nearest):
            self._pending_switch_count += 1
        else:
            self._pending_switch_signature = self._signature_for(raw_nearest)
            self._pending_switch_count = 1

        if (
            self._pending_switch_count
            >= self.cfg.tracking_switch_confirm_frames
        ):
            self._clear_pending_switch()
            return raw_nearest, True

        return matched, False

    def _quality_state(self, fit: LineFit) -> str:
        """Делим качество участка на good, ambiguous и bad.

        Промежуточное состояние ambiguous означает что линия уже не
        проходит строгие условия запуска, но ещё не достигла порогов
        однозначного отключения
        """
        structural_ok = (
            fit.inlier_count >= self.cfg.min_points
            and fit.forward_span_m >= self.cfg.min_forward_span_m
            and fit.inlier_ratio >= self.cfg.min_inlier_ratio
        )
        if not structural_ok:
            return "bad"

        enter_good = (
            fit.rmse_perp_m <= self.cfg.tracking_enter_rmse_m
            and fit.p95_perp_m <= self.cfg.tracking_enter_p95_m
            and fit.local_angle_range_deg
            <= self.cfg.tracking_enter_angle_range_deg
        )
        if enter_good:
            return "good"

        exit_bad = (
            fit.rmse_perp_m >= self.cfg.tracking_exit_rmse_m
            or fit.p95_perp_m >= self.cfg.tracking_exit_p95_m
            or fit.local_angle_range_deg
            >= self.cfg.tracking_exit_angle_range_deg
        )
        return "bad" if exit_bad else "ambiguous"

    def _reset_for_switch(self) -> None:
        """Сбрасываем измерение при подтверждённом переходе на другую линию"""
        self._active = False
        self._enter_count = 0
        self._exit_bad_count = 0
        self._ambiguous_count = 0
        self._inactive_count = 0
        self._value = None

    def _update_measurement(self, fit: LineFit, allow_update: bool) -> None:
        """Обновляем смещение и угол экспоненциальным сглаживанием"""
        if not self._active:
            return

        # В промежуточном или плохом состоянии последнее корректное
        # значение удерживается, но не пересчитывается по сомнительному кадру
        if not allow_update and self._value is not None:
            return

        if self._value is None:
            self._value = TrackedMeasurement(
                offset_m=fit.signed_offset_m,
                angle_deg=fit.angle_deg,
            )
            return

        alpha = self.cfg.tracking_alpha
        self._value = TrackedMeasurement(
            offset_m=(
                alpha * fit.signed_offset_m
                + (1.0 - alpha) * self._value.offset_m
            ),
            angle_deg=(
                alpha * fit.angle_deg
                + (1.0 - alpha) * self._value.angle_deg
            ),
        )

    def update(
        self,
        fits: list[LineFit],
        raw_nearest: LineFit | None,
    ) -> TrackingResult:
        """Обрабатываем линии текущего кадра и возвращаем состояние трекера"""
        candidate, switched = self._choose_candidate(fits, raw_nearest)

        if candidate is None:
            self._active = False
            self._enter_count = 0
            self._exit_bad_count = 0
            self._ambiguous_count = 0
            self._signature = None
            self._inactive_count += 1

            if (
                self._inactive_count
                >= self.cfg.tracking_reset_after_invalid
            ):
                self._value = None

            return TrackingResult(
                selected=None,
                raw_nearest=raw_nearest,
                measurement=None,
                calculation_active=False,
                quality_state="no_line",
                switched=switched,
            )

        if switched:
            self._reset_for_switch()

        quality = self._quality_state(candidate)

        # для запуска нужны подряд хорошие кадры для остановки —
        # несколько плохих. Это убирает мигание около порогов качества
        if self._active:
            if quality == "good":
                self._exit_bad_count = 0
                self._ambiguous_count = 0
            elif quality == "ambiguous":
                self._exit_bad_count = 0
                self._ambiguous_count += 1
                if (
                    self._ambiguous_count
                    >= self.cfg.tracking_ambiguous_hold_frames
                ):
                    self._active = False
            else:
                self._ambiguous_count = 0
                self._exit_bad_count += 1
                if (
                    self._exit_bad_count
                    >= self.cfg.tracking_exit_confirm_frames
                ):
                    self._active = False
        else:
            self._exit_bad_count = 0
            self._ambiguous_count = 0
            if quality == "good":
                self._enter_count += 1
                if (
                    self._enter_count
                    >= self.cfg.tracking_enter_confirm_frames
                ):
                    self._active = True
                    self._enter_count = 0
            else:
                self._enter_count = 0

        if self._active:
            self._inactive_count = 0
        else:
            self._inactive_count += 1
            if (
                self._inactive_count
                >= self.cfg.tracking_reset_after_invalid
            ):
                self._value = None

        self._update_measurement(
            candidate,
            allow_update=quality == "good",
        )

        self._signature = self._signature_for(candidate)
        selected_for_video = replace(
            candidate,
            is_straight=self._active,
        )

        return TrackingResult(
            selected=selected_for_video,
            raw_nearest=raw_nearest,
            measurement=self._value if self._active else None,
            calculation_active=self._active,
            quality_state=quality,
            switched=switched,
        )
