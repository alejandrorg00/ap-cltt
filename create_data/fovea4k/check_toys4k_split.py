# -*- coding: utf-8 -*-

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parent

TOYS_JSON = ROOT / "toys_dict.json"
METADATA_CSV = ROOT / "metadata.csv"
OBJECT_SPLIT_CSV = ROOT / "object_split.csv"

RETAINED_STATUS = "ok"
N_OUTLIERS = 10


# ============================================================
# Helpers
# ============================================================

def load_toys4k_objects(path):
    """
    Return the complete Toys4K object set as:
        (object_category, object_sample)
    """
    with path.open("r", encoding="utf-8") as f:
        toys = json.load(f)

    objects = set()

    for category, blend_paths in toys.items():
        for blend_path in blend_paths:
            object_sample = Path(blend_path).stem
            objects.add((str(category), str(object_sample)))

    return objects


def build_metadata_object_table(metadata):
    """
    Collapse metadata to one row per object.

    An object is considered retained after trimming only if all of its
    metadata rows have status == RETAINED_STATUS.
    """
    required = {
        "object_id",
        "object_category",
        "object_sample",
        "status",
    }

    missing = required.difference(metadata.columns)

    if missing:
        raise ValueError(
            f"metadata.csv is missing required columns: {sorted(missing)}"
        )

    metadata = metadata.copy()

    for column in [
        "object_id",
        "object_category",
        "object_sample",
        "status",
    ]:
        metadata[column] = metadata[column].astype(str).str.strip()

    objects = (
        metadata
        .groupby(
            ["object_id", "object_category", "object_sample"],
            as_index=False,
            sort=False,
        )
        .agg(
            retained=(
                "status",
                lambda values: bool(
                    (values == RETAINED_STATUS).all()
                ),
            )
        )
    )

    return objects


def split_counts(df):
    n_total = len(df)
    n_train = int((df["split"] == "train").sum())
    n_test = int((df["split"] == "test").sum())

    train_pct = 100.0 * n_train / n_total if n_total else np.nan
    test_pct = 100.0 * n_test / n_total if n_total else np.nan

    return n_total, n_train, n_test, train_pct, test_pct


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    toys_objects = load_toys4k_objects(TOYS_JSON)

    metadata = pd.read_csv(METADATA_CSV)
    object_split = pd.read_csv(OBJECT_SPLIT_CSV)

    metadata_objects = build_metadata_object_table(metadata)

    # --------------------------------------------------------
    # 1. Verify metadata contains exactly all Toys4K objects
    # --------------------------------------------------------

    metadata_object_keys = set(
        zip(
            metadata_objects["object_category"],
            metadata_objects["object_sample"],
        )
    )

    metadata_matches_toys4k = (
        metadata_object_keys == toys_objects
    )

    print(
        f"Metadata contains exactly all Toys4K objects: "
        f"{metadata_matches_toys4k}"
    )

    # Stop here if the object sets do not match. The split analysis
    # would otherwise not describe the same dataset.
    if not metadata_matches_toys4k:
        return

    # --------------------------------------------------------
    # Validate canonical split
    # --------------------------------------------------------

    required_split_columns = {
        "object_id",
        "object_category",
        "object_no",
        "split",
    }

    missing = required_split_columns.difference(
        object_split.columns
    )

    if missing:
        raise ValueError(
            f"object_split.csv is missing required columns: "
            f"{sorted(missing)}"
        )

    object_split = object_split.copy()

    for column in [
        "object_id",
        "object_category",
        "object_no",
        "split",
    ]:
        object_split[column] = (
            object_split[column]
            .astype(str)
            .str.strip()
        )

    valid_splits = {"train", "test"}

    unexpected_splits = (
        set(object_split["split"].unique())
        - valid_splits
    )

    if unexpected_splits:
        raise ValueError(
            f"Unexpected split values: "
            f"{sorted(unexpected_splits)}"
        )

    if object_split["object_id"].duplicated().any():
        raise ValueError(
            "object_split.csv contains duplicated object_id values."
        )

    # --------------------------------------------------------
    # Merge metadata with canonical split
    # --------------------------------------------------------

    merged = metadata_objects.merge(
        object_split,
        left_on=[
            "object_id",
            "object_category",
            "object_sample",
        ],
        right_on=[
            "object_id",
            "object_category",
            "object_no",
        ],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    if not (merged["_merge"] == "both").all():
        raise ValueError(
            "metadata.csv and object_split.csv do not contain "
            "exactly the same objects."
        )

    merged = merged.drop(
        columns=["object_no", "_merge"]
    )

    # --------------------------------------------------------
    # 2. Overall train/test proportions
    # --------------------------------------------------------

    before = merged
    after = merged[merged["retained"]].copy()

    (
        before_total,
        before_train,
        before_test,
        before_train_pct,
        before_test_pct,
    ) = split_counts(before)

    (
        after_total,
        after_train,
        after_test,
        after_train_pct,
        after_test_pct,
    ) = split_counts(after)

    print()
    print("=" * 78)
    print("TRAIN / TEST SPLIT")
    print("=" * 78)

    print(
        f"Before trimming : "
        f"{before_total:4d} objects | "
        f"train {before_train:4d} "
        f"({before_train_pct:6.3f}%) | "
        f"test {before_test:4d} "
        f"({before_test_pct:6.3f}%)"
    )

    print(
        f"After trimming  : "
        f"{after_total:4d} objects | "
        f"train {after_train:4d} "
        f"({after_train_pct:6.3f}%) | "
        f"test {after_test:4d} "
        f"({after_test_pct:6.3f}%)"
    )

    print(
        f"Removed         : "
        f"{before_total - after_total:4d} objects"
    )

    print(
        f"Train change    : "
        f"{after_train_pct - before_train_pct:+.3f} pp"
    )

    print(
        f"Test change     : "
        f"{after_test_pct - before_test_pct:+.3f} pp"
    )

    # --------------------------------------------------------
    # Per-category proportions before / after trimming
    # --------------------------------------------------------

    categories = sorted(
        merged["object_category"].unique()
    )

    rows = []

    for category in categories:

        before_category = before[
            before["object_category"] == category
        ]

        after_category = after[
            after["object_category"] == category
        ]

        (
            b_total,
            b_train,
            b_test,
            b_train_pct,
            b_test_pct,
        ) = split_counts(before_category)

        (
            a_total,
            a_train,
            a_test,
            a_train_pct,
            a_test_pct,
        ) = split_counts(after_category)

        # If all objects of a category were removed, no after
        # percentage can be defined.
        if a_total == 0:
            change_pp = np.nan
            abs_change_pp = np.nan
        else:
            change_pp = a_train_pct - b_train_pct
            abs_change_pp = abs(change_pp)

        rows.append(
            {
                "class": category,

                "before_total": b_total,
                "before_train": b_train,
                "before_test": b_test,
                "before_train_pct": b_train_pct,
                "before_test_pct": b_test_pct,

                "after_total": a_total,
                "after_train": a_train,
                "after_test": a_test,
                "after_train_pct": a_train_pct,
                "after_test_pct": a_test_pct,

                "removed": b_total - a_total,
                "change_pp": change_pp,
                "abs_change_pp": abs_change_pp,
            }
        )

    class_stats = pd.DataFrame(rows)

    outliers = (
        class_stats
        .dropna(subset=["abs_change_pp"])
        .sort_values(
            ["abs_change_pp", "class"],
            ascending=[False, True],
        )
        .head(N_OUTLIERS)
    )

    # --------------------------------------------------------
    # Print largest class-level changes
    # --------------------------------------------------------

    print()
    print("=" * 110)
    print(
        f"CLASSES WITH LARGEST TRAIN/TEST PROPORTION CHANGE "
        f"(TOP {len(outliers)})"
    )
    print("=" * 110)

    print(
        f"{'class':<20}"
        f"{'before train/test':>22}"
        f"{'after train/test':>22}"
        f"{'removed':>10}"
        f"{'Δ train':>14}"
    )

    print("-" * 110)

    for _, row in outliers.iterrows():

        before_text = (
            f"{row['before_train_pct']:.2f}/"
            f"{row['before_test_pct']:.2f}%"
        )

        after_text = (
            f"{row['after_train_pct']:.2f}/"
            f"{row['after_test_pct']:.2f}%"
        )

        print(
            f"{row['class']:<20}"
            f"{before_text:>22}"
            f"{after_text:>22}"
            f"{int(row['removed']):>10d}"
            f"{row['change_pp']:>+13.2f} pp"
        )


if __name__ == "__main__":
    main()
