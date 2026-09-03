# -*- coding: utf-8 -*-

import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd


# -----------------------------
# CONFIG
# -----------------------------
DATA_ROOT = Path(r"sweep_00000")

METADATA_IN = DATA_ROOT / "metadata_all.csv"
METADATA_OUT = DATA_ROOT / "metadata.csv"

N_EXPECTED_FRAMES = 126

REQUIRED_ROI_DIRS = [
    Path("RGB") / "crops",
    Path("RGB") / "fov_black",
    Path("RGB") / "fov_blur",

    Path("LUM") / "crops",
    Path("LUM") / "fov_black",
    Path("LUM") / "fov_blur",

    Path("EVENTS") / "crops",
    Path("EVENTS") / "fov_events",
]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Filesystem checks are I/O bound; threads overlap the per-directory latency.
MAX_WORKERS = min(32, (os.cpu_count() or 4) * 4)


def has_subfolders(folder: Path) -> bool:
    try:
        with os.scandir(folder) as it:
            return any(entry.is_dir() for entry in it)
    except (FileNotFoundError, NotADirectoryError):
        return False


def count_images(folder: Path) -> int:
    try:
        with os.scandir(folder) as it:
            return sum(
                1 for entry in it
                if os.path.splitext(entry.name)[1].lower() in IMAGE_EXTS
                and entry.is_file()
            )
    except (FileNotFoundError, NotADirectoryError):
        return 0


def count_valid_saccades(path: Path) -> int:
    """
    Mirrors the filtering used in FOVEvent._load_fixations() for .dat files:
    keep finite dx_px/dy_px rows and remove zero-displacement rows.
    """
    try:
        f = open(path, "r")
    except (FileNotFoundError, NotADirectoryError):
        return 0

    with f:
        header = [str(c).strip().lower() for c in f.readline().split()]
        if "dx_px" not in header or "dy_px" not in header:
            return 0

        ix = header.index("dx_px")
        iy = header.index("dy_px")
        min_len = max(ix, iy) + 1

        n = 0
        for line in f:
            parts = line.split()
            if len(parts) < min_len:
                continue
            try:
                dx = float(parts[ix])
                dy = float(parts[iy])
            except ValueError:
                continue
            if not (math.isfinite(dx) and math.isfinite(dy)):
                continue
            if abs(dx) > 1e-8 or abs(dy) > 1e-8:
                n += 1

    return n


def is_complete_view(view_dir: Path):
    if not view_dir.is_dir():
        return False, "missing_view_dir"

    saccades_path = view_dir / "saccades.dat"

    n_saccades = count_valid_saccades(saccades_path)
    if n_saccades < N_EXPECTED_FRAMES:
        return False, f"saccades has {n_saccades}/{N_EXPECTED_FRAMES}"

    for rel_dir in REQUIRED_ROI_DIRS:
        roi_dir = view_dir / rel_dir
        n_imgs = count_images(roi_dir)

        if n_imgs < N_EXPECTED_FRAMES:
            return False, f"{rel_dir.as_posix()} has {n_imgs}/{N_EXPECTED_FRAMES}"

    return True, "ok"


def check_row(obj_id: str, view_id: str, obj_ok: bool):
    if not obj_ok:
        return "failed_empty", None

    complete, reason = is_complete_view(DATA_ROOT / obj_id / view_id)
    if not complete:
        return "failed_mid", reason

    return "ok", None


def main():
    df = pd.read_csv(METADATA_IN, encoding="utf-8-sig", quoting=csv.QUOTE_NONE)

    if "object_id" not in df.columns:
        raise ValueError("metadata_all.csv must contain column: object_id")

    if "view_id" not in df.columns:
        raise ValueError("metadata_all.csv must contain column: view_id")

    obj_ids = df["object_id"].astype(str).tolist()
    view_ids = df["view_id"].astype(str).tolist()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        # One existence check per object, not per row.
        unique_objs = list(dict.fromkeys(obj_ids))
        obj_ok = dict(zip(
            unique_objs,
            pool.map(lambda o: has_subfolders(DATA_ROOT / o), unique_objs),
        ))

        results = list(pool.map(
            lambda args: check_row(args[0], args[1], obj_ok[args[0]]),
            zip(obj_ids, view_ids),
        ))

    statuses = [status for status, _ in results]
    df["status"] = statuses

    ok_count = statuses.count("ok")
    failed_empty_count = statuses.count("failed_empty")
    failed_mid_count = statuses.count("failed_mid")

    failed_mid_objects = [
        (idx, obj_ids[idx], view_ids[idx], reason)
        for idx, (status, reason) in enumerate(results)
        if status == "failed_mid"
    ]

    # failed_empty is a per-object condition; group affected views by object.
    failed_empty_views = {}
    for idx, (status, _) in enumerate(results):
        if status == "failed_empty":
            failed_empty_views.setdefault(obj_ids[idx], []).append(view_ids[idx])

    df.to_csv(METADATA_OUT, index=False)

    print("Input metadata: ", METADATA_IN)
    print("Output metadata:", METADATA_OUT)
    print(f"Expected frames per sequence: {N_EXPECTED_FRAMES}")

    print(f"\nOriginal rows:       {len(df)}")
    print(f"OK rows:             {ok_count}")
    print(f"Failed empty rows:   {failed_empty_count}")
    print(f"Failed mid rows:     {failed_mid_count}")

    print("\nStatus counts:")
    print(df["status"].value_counts(dropna=False))

    if failed_empty_views:
        print("\nFailed_empty objects:")
        for obj_id, views in failed_empty_views.items():
            print(f"{obj_id} | {len(views)} view(s): {', '.join(views)}")

    if failed_mid_objects:
        print("\nFailed_mid objects:")
        for idx, obj_id, view_id, reason in failed_mid_objects:
            print(f"{idx}: {obj_id} / {view_id} | {reason}")


if __name__ == "__main__":
    main()
