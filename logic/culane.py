"""Чтение файлов разметки и сопоставление их с исходными изображениями."""

from pathlib import Path
import re

import numpy as np


_IMAGE_NUMBER_RE = re.compile(r"Image_(\d+)", re.IGNORECASE)
_ANNOTATION_SUFFIXES = (".lines.txt", ".onnxres.txt")
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_number(path_or_name: str | Path) -> int:
    """Извлекаем номер N из имени вида Image_N.*."""
    match = _IMAGE_NUMBER_RE.search(Path(path_or_name).name)
    if not match:
        raise ValueError(f"Cannot extract image number from: {path_or_name}")
    return int(match.group(1))


def annotation_files(annotation_dir: Path) -> list[Path]:
    """Возвращаем поддерживаемые файлы разметки, отсортированные по номеру."""
    files = [
        path
        for path in annotation_dir.iterdir()
        if path.is_file()
        and path.name.lower().endswith(_ANNOTATION_SUFFIXES)
        and _IMAGE_NUMBER_RE.search(path.name)
    ]
    return sorted(files, key=image_number)


def parse_culane_file(path: Path) -> list[np.ndarray]:
    """Читаем CULane

    Каждая строка файла это последовательность координат
    ``u1 v1 u2 v2 ...`` и соответствует одной линии разметки.
    """
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []

    polylines: list[np.ndarray] = []
    for row_index, row in enumerate(text.splitlines(), start=1):
        try:
            values = np.asarray(row.split(), dtype=np.float64)
        except ValueError as exc:
            raise ValueError(
                f"Bad number in {path}, row {row_index}"
            ) from exc

        # Для каждой точки ровно два значения u и v.
        if values.size % 2 != 0:
            raise ValueError(
                f"Odd coordinate count in {path}, row {row_index}"
            )

        points = values.reshape((-1, 2))
        if len(points) >= 2:
            polylines.append(points)

    return polylines


def index_images(image_dir: Path) -> dict[int, Path]:
    """Один раз строим индекс ``номер кадра - путь к изображению``.

    Благодаря индексу программа не просматривает всю папку EVS заново
    при обработке каждого следующего кадра.
    """
    image_index: dict[int, Path] = {}

    for path in sorted(image_dir.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_file() or path.suffix.lower() not in _IMAGE_EXTENSIONS:
            continue

        match = _IMAGE_NUMBER_RE.search(path.name)
        if match:
            image_index.setdefault(int(match.group(1)), path)

    return image_index
