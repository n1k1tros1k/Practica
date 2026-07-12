
import argparse
import csv
from pathlib import Path
import sys

import cv2

from logic.config import AlgorithmConfig, CameraConfig
from logic.culane import (
    annotation_files,
    image_number,
    index_images,
    parse_culane_file,
)
from logic.geometry import LineFit, analyse_polylines
from logic.tracker import TemporalLineTracker, TrackingResult
from logic.visualization import render_frame


def parse_args() -> argparse.Namespace:
    """Читаем аргументы командной строки и проверяем их значения."""
    parser = argparse.ArgumentParser(
        description=(
            "Create two BEV videos: one from manual annotations and one "
            "from ONNX neural-network annotations."
        )
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=Path("EVS"),
        help="Folder with source Image_N files",
    )
    parser.add_argument(
        "--manual-annotations",
        type=Path,
        default=Path("annotations_2"),
        help="Folder with manual Image_N.lines.txt annotations",
    )
    parser.add_argument(
        "--onnx-annotations",
        type=Path,
        default=Path("onnx_result"),
        help="Folder with neural-network Image_N.onnxres.txt annotations",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Folder for both videos and CSV files",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--focal-px",
        type=float,
        default=None,
        help="Override focal length in pixels",
    )
    parser.add_argument(
        "--color",
        action="store_true",
        help="Keep source images in colour",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional debug frame limit for each dataset",
    )
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be greater than zero")
    if args.focal_px is not None and args.focal_px <= 0:
        parser.error("--focal-px must be greater than zero")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be greater than zero")

    return args


def make_configs(
    args: argparse.Namespace,
) -> tuple[CameraConfig, AlgorithmConfig]:
    """Создаём настройки камеры и алгоритма из аргументов запуска."""
    camera = CameraConfig(focal_px_override=args.focal_px)
    algorithm = AlgorithmConfig(
        output_fps=args.fps,
        grayscale_background=not args.color,
    )
    return camera, algorithm


def csv_row(
    number: int,
    annotation_name: str,
    line_count: int,
    fits: list[LineFit],
    tracking: TrackingResult,
    algorithm: AlgorithmConfig,
) -> dict[str, object]:
    """Формируем одну строку CSV."""
    selected = tracking.selected
    raw_nearest = tracking.raw_nearest
    tracked = tracking.measurement

    # Сначала создаётся строка без измерения. Если линия найдена,
    # соответствующие поля ниже заменяются реальными значениями.
    row: dict[str, object] = {
        "frame": number,
        "annotation": annotation_name,
        "line_count": line_count,
        "raw_nearest_line": "",
        "tracked_line": "",
        "raw_straight": 0,
        "calculation_active": int(tracking.calculation_active),
        "quality_state": tracking.quality_state,
        "line_switched": int(tracking.switched),
        "dist_raw_m": "",
        "dist_filtered_m": "",
        "offset_signed_raw_m": "",
        "offset_signed_filtered_m": "",
        "angle_raw_deg": "",
        "angle_filtered_deg": "",
        "rmse_perp_m": "",
        "p95_perp_m": "",
        "inlier_ratio": "",
        "forward_span_m": "",
        "point_count": 0,
        "inlier_count": 0,
        "selection_distance_m": "",
        "local_angle_range_deg": "",
        "local_start_z_m": "",
        "local_end_z_m": "",
        "local_window_m": f"{algorithm.local_fit_forward_window_m:.6f}",
        "raw_invalid_reason": "no_line",
    }

    if selected is None:
        return row

    
    raw_fit = next(
        (fit for fit in fits if fit.line_index == selected.line_index),
        selected,
    )

    row.update(
        {
            "raw_nearest_line": (
                raw_nearest.line_index if raw_nearest is not None else ""
            ),
            "tracked_line": selected.line_index,
            "raw_straight": int(raw_fit.is_straight),
            "dist_raw_m": (
                f"{abs(selected.signed_offset_m):.6f}"
                if tracking.calculation_active
                else ""
            ),
            "dist_filtered_m": (
                f"{abs(tracked.offset_m):.6f}" if tracked is not None else ""
            ),
            "offset_signed_raw_m": (
                f"{selected.signed_offset_m:.6f}"
                if tracking.calculation_active
                else ""
            ),
            "offset_signed_filtered_m": (
                f"{tracked.offset_m:.6f}" if tracked is not None else ""
            ),
            "angle_raw_deg": (
                f"{selected.angle_deg:.6f}"
                if tracking.calculation_active
                else ""
            ),
            "angle_filtered_deg": (
                f"{tracked.angle_deg:.6f}" if tracked is not None else ""
            ),
            "rmse_perp_m": f"{selected.rmse_perp_m:.6f}",
            "p95_perp_m": f"{selected.p95_perp_m:.6f}",
            "inlier_ratio": f"{selected.inlier_ratio:.6f}",
            "forward_span_m": f"{selected.forward_span_m:.6f}",
            "point_count": selected.point_count,
            "inlier_count": selected.inlier_count,
            "selection_distance_m": f"{selected.closest_point_m:.6f}",
            "local_angle_range_deg": f"{selected.local_angle_range_deg:.6f}",
            "local_start_z_m": f"{selected.local_start_z_m:.6f}",
            "local_end_z_m": f"{selected.local_end_z_m:.6f}",
            "raw_invalid_reason": raw_fit.invalid_reason,
        }
    )
    return row


def choose_image_offset(
    files: list[Path],
    image_numbers: set[int],
) -> tuple[int, int]:
    """Подбираем сдвиг нумерации, дающий максимум совпадений файлов.

    учитываем случай, когда ручная разметка начинается, например,
    с Image_2, а исходные изображения и ONNX-разметка с Image_1.
    """
    if not files or not image_numbers:
        return 0, 0

    annotation_numbers = [image_number(path) for path in files]
    scored = [
        (
            sum(
                (number + offset) in image_numbers
                for number in annotation_numbers
            ),
            -abs(offset),
            offset,
        )
        for offset in range(-5, 6)
    ]
    matched, _, best_offset = max(scored)
    return best_offset, matched


def write_csv(rows: list[dict[str, object]], csv_path: Path) -> None:
    """Записываем накопленные результаты в CSV с разделителем ``;``."""
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
            delimiter=";",
        )
        writer.writeheader()
        writer.writerows(rows)


def process_dataset(
    *,
    label: str,
    annotation_dir: Path,
    video_name: str,
    csv_name: str,
    args: argparse.Namespace,
    camera: CameraConfig,
    algorithm: AlgorithmConfig,
    image_index: dict[int, Path],
) -> bool:
    """Полностью обрабатываем один набор разметки и создаёт видео с CSV."""
    if not annotation_dir.is_dir():
        print(
            f"ERROR [{label}]: annotation folder not found: {annotation_dir}",
            file=sys.stderr,
        )
        return False

    files = annotation_files(annotation_dir)
    if args.max_frames is not None:
        files = files[: args.max_frames]

    if not files:
        print(
            f"ERROR [{label}]: no supported annotation files found in "
            f"{annotation_dir}",
            file=sys.stderr,
        )
        return False

    image_offset, expected_matches = choose_image_offset(
        files,
        set(image_index),
    )

    print()
    print("=" * 66)
    print(label)
    print(f"Annotations: {annotation_dir}")
    print(f"Files: {len(files)}")
    print(f"Automatically selected image-number offset: {image_offset:+d}")
    print(f"Expected image matches: {expected_matches}/{len(files)}")
    print("=" * 66)

    # Для ручной и ONNX разметки создаём отдельный трекер, поэтому
    # состояние одного набора не влияет на второй.
    tracker = TemporalLineTracker(algorithm)
    rows: list[dict[str, object]] = []
    writer: cv2.VideoWriter | None = None

    video_path = args.output_dir / video_name
    csv_path = args.output_dir / csv_name

    # Старое видео удаляем заранее, чтобы после ошибки не принять его
    # за результат нового запуска.
    if video_path.exists():
        video_path.unlink()

    processed_images = 0
    missing_images = 0

    try:
        for order, annotation_path in enumerate(files, start=1):
            number = image_number(annotation_path)
            polylines = parse_culane_file(annotation_path)

            # Геометрия переводит линии в метры выбирает ближайший участок
            # удаляет выбросы и проверяет условия прямолинейности.
            fits, raw_selected = analyse_polylines(
                polylines,
                camera,
                algorithm,
            )

            # Трекер учитывает предыдущие кадры подтверждает переключения
            # и возвращает сглаженные значения смещения и угла.
            tracking = tracker.update(fits, raw_selected)

            rows.append(
                csv_row(
                    number,
                    annotation_path.name,
                    len(polylines),
                    fits,
                    tracking,
                    algorithm,
                )
            )

            source_image_number = number + image_offset
            image_path = image_index.get(source_image_number)

            if image_path is None:
                missing_images += 1
            else:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    print(
                        f"WARNING [{label}]: cannot read {image_path}",
                        file=sys.stderr,
                    )
                    missing_images += 1
                else:
                    expected_size = (camera.height_px, camera.width_px)
                    actual_size = image.shape[:2]
                    if actual_size != expected_size:
                        raise ValueError(
                            f"{image_path.name}: expected "
                            f"{camera.width_px}x{camera.height_px}, got "
                            f"{image.shape[1]}x{image.shape[0]}"
                        )

                    rendered = render_frame(
                        image,
                        tracking.selected,
                        tracking.measurement,
                        camera,
                        algorithm,
                    )

                    # VideoWriter создаётся только после первого успешно
                    # прочитанного кадра, когда уже известен размер результата.
                    if writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(
                            str(video_path),
                            fourcc,
                            algorithm.output_fps,
                            (rendered.shape[1], rendered.shape[0]),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(
                                f"Cannot open video writer: {video_path}"
                            )

                    writer.write(rendered)
                    processed_images += 1

            if order % 200 == 0 or order == len(files):
                print(
                    f"[{label}] Processed {order}/{len(files)} annotations"
                )
    finally:
        # Файл видео должен быть закрыт даже при ошибке в середине обработки.
        if writer is not None:
            writer.release()

    write_csv(rows, csv_path)

    valid_count = sum(
        int(row["calculation_active"])
        for row in rows
    )
    nonempty_count = sum(
        int(row["line_count"]) > 0
        for row in rows
    )

    print(f"\nDONE [{label}]")
    print(f"Non-empty annotations: {nonempty_count}")
    print(f"Valid straight measurements: {valid_count}")
    print(f"Video frames written: {processed_images}")
    print(f"Missing images: {missing_images}")
    print(f"CSV: {csv_path}")
    if processed_images > 0:
        print(f"Video: {video_path}")

    return processed_images > 0


def main() -> int:
    """Проверяем входные папки и последовательно запускаем два набора."""
    args = parse_args()
    camera, algorithm = make_configs(args)

    if not args.images.is_dir():
        print(
            f"ERROR: image folder not found: {args.images}",
            file=sys.stderr,
        )
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_index = index_images(args.images)

    if not image_index:
        print(
            f"ERROR: no Image_N source images found in {args.images}",
            file=sys.stderr,
        )
        return 2

    manual_ok = process_dataset(
        label="MANUAL ANNOTATIONS",
        annotation_dir=args.manual_annotations,
        video_name="manual_result.mp4",
        csv_name="metrics_manual.csv",
        args=args,
        camera=camera,
        algorithm=algorithm,
        image_index=image_index,
    )

    onnx_ok = process_dataset(
        label="ONNX NEURAL-NETWORK ANNOTATIONS",
        annotation_dir=args.onnx_annotations,
        video_name="onnx_result.mp4",
        csv_name="metrics_onnx.csv",
        args=args,
        camera=camera,
        algorithm=algorithm,
        image_index=image_index,
    )

    print()
    print("=" * 66)
    if manual_ok and onnx_ok:
        print("SUCCESS: both videos were created.")
        print(f"Manual video: {args.output_dir / 'manual_result.mp4'}")
        print(f"ONNX video:   {args.output_dir / 'onnx_result.mp4'}")
        return 0

    print("ERROR: one or both videos could not be created.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
