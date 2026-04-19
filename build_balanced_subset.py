from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import shutil

import yaml


ROOT = Path(__file__).resolve().parent
TRAIN_IMAGES = ROOT / "dataset" / "train" / "images"
TRAIN_LABELS = ROOT / "dataset" / "train" / "labels"
VAL_IMAGES = ROOT / "dataset" / "val" / "images"
VAL_LABELS = ROOT / "dataset" / "val" / "labels"

OUT_ROOT = ROOT / "dataset_small"
OUT_TRAIN_IMAGES = OUT_ROOT / "train" / "images"
OUT_TRAIN_LABELS = OUT_ROOT / "train" / "labels"
OUT_VAL_IMAGES = OUT_ROOT / "val" / "images"
OUT_VAL_LABELS = OUT_ROOT / "val" / "labels"

MAX_IMAGES_PER_CLASS = 150
SEED = 42

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def read_image_classes(label_path: Path) -> set[int]:
    classes: set[int] = set()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        classes.add(int(float(line.split()[0])))
    return classes


def find_image_for_label(stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        image_path = TRAIN_IMAGES / f"{stem}{ext}"
        if image_path.exists():
            return image_path
    return None


def copy_pair(image_path: Path, label_path: Path, out_images: Path, out_labels: Path) -> None:
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, out_images / image_path.name)
    shutil.copy2(label_path, out_labels / label_path.name)


def main() -> None:
    rng = random.Random(SEED)

    label_files = sorted(TRAIN_LABELS.glob("*.txt"))
    image_items: list[dict] = []
    class_counts = Counter()

    for label_path in label_files:
        image_path = find_image_for_label(label_path.stem)
        if image_path is None:
            continue

        classes = read_image_classes(label_path)
        if not classes:
            continue

        image_items.append({"image": image_path, "label": label_path, "classes": classes})
        for cls_id in classes:
            class_counts[cls_id] += 1

    if not image_items:
        raise RuntimeError("Не найдено ни одного размеченного изображения в dataset/train.")

    class_ids = sorted(class_counts)
    target_per_class = {cls_id: min(class_counts[cls_id], MAX_IMAGES_PER_CLASS) for cls_id in class_ids}
    target_total_images = sum(target_per_class.values())

    selected: list[dict] = []
    selected_names: set[str] = set()
    selected_counts = Counter()

    # Сначала обязательно сохраняем все изображения редких классов, которые и так ниже лимита.
    for item in image_items:
        if any(class_counts[cls_id] <= MAX_IMAGES_PER_CLASS for cls_id in item["classes"]):
            selected.append(item)
            selected_names.add(item["image"].name)
            for cls_id in item["classes"]:
                selected_counts[cls_id] += 1

    remaining = [item for item in image_items if item["image"].name not in selected_names]
    rng.shuffle(remaining)

    # Затем добираем изображения, которые лучше всего закрывают нехватку по классам.
    while len(selected) < target_total_images and remaining:
        best_index = None
        best_score = None

        for index, item in enumerate(remaining):
            deficits = [max(0, target_per_class[cls_id] - selected_counts[cls_id]) for cls_id in item["classes"]]
            coverage_score = sum(deficits)
            diversity_bonus = len(item["classes"])
            overflow_penalty = sum(max(0, selected_counts[cls_id] - target_per_class[cls_id]) for cls_id in item["classes"])
            score = (coverage_score, diversity_bonus, -overflow_penalty)

            if best_score is None or score > best_score:
                best_score = score
                best_index = index

        if best_index is None:
            break

        item = remaining.pop(best_index)
        selected.append(item)
        for cls_id in item["classes"]:
            selected_counts[cls_id] += 1

        all_targets_met = all(selected_counts[cls_id] >= target_per_class[cls_id] for cls_id in class_ids)
        if all_targets_met and len(selected) >= min(target_total_images, len(image_items)):
            break

    if len(selected) < min(target_total_images, len(image_items)):
        leftovers = [item for item in remaining if item["image"].name not in selected_names]
        rng.shuffle(leftovers)
        for item in leftovers:
            if len(selected) >= target_total_images:
                break
            selected.append(item)
            for cls_id in item["classes"]:
                selected_counts[cls_id] += 1

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    for item in selected:
        copy_pair(item["image"], item["label"], OUT_TRAIN_IMAGES, OUT_TRAIN_LABELS)

    for label_path in sorted(VAL_LABELS.glob("*.txt")):
        image_path = None
        for ext in IMAGE_EXTS:
            candidate = VAL_IMAGES / f"{label_path.stem}{ext}"
            if candidate.exists():
                image_path = candidate
                break
        if image_path is None:
            continue
        copy_pair(image_path, label_path, OUT_VAL_IMAGES, OUT_VAL_LABELS)

    yaml_data = {
        "path": ROOT.as_posix(),
        "train": "dataset_small/train/images",
        "val": "dataset_small/val/images",
        "nc": 6,
        "names": [
            "deformed_bottl",
            "misaligned_label",
            "missing_cap",
            "missing_label",
            "neck_deformed",
            "normal",
        ],
    }
    (ROOT / "data_small.yaml").write_text(
        yaml.safe_dump(yaml_data, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )

    print(f"Создан уменьшенный train: {len(selected)} изображений")
    print(f"Целевой верхний предел на класс: {MAX_IMAGES_PER_CLASS}")
    print("Распределение по классам (кол-во изображений, где класс присутствует):")
    for cls_id in class_ids:
        print(
            f"  class {cls_id}: {selected_counts[cls_id]} "
            f"(в полном train было {class_counts[cls_id]}, целевой максимум {target_per_class[cls_id]})"
        )
    print(f"YAML для обучения: {ROOT / 'data_small.yaml'}")


if __name__ == "__main__":
    main()
