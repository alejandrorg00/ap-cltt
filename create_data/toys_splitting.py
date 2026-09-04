from pathlib import Path
import json
import math
import random

import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

# Read inputs and save outputs next to this script so the canonical split
# is portable with the repository.
OUTPUT_DIR = Path(__file__).resolve().parent
PATH_JSON = OUTPUT_DIR / "toys_dict.json"
PATH_METADATA = OUTPUT_DIR / "metadata.csv"

TRAIN_FRACTION = 0.70
SEED = 42

SPLIT_CSV = OUTPUT_DIR / "object_split.csv"
METADATA_SPLIT_CSV = OUTPUT_DIR / "metadata_split.csv"
SUMMARY_CSV = OUTPUT_DIR / "toys4k_split_summary.csv"


# =============================================================================
# HELPERS
# =============================================================================

def extract_object_name(blend_path: str) -> str:
    """
    Convert:
        airplane_000/airplane_000.blend

    into:
        airplane_000
    """
    return Path(blend_path).stem


def optimal_train_counts(
    n_retained: int,
    n_rejected: int,
    train_fraction: float,
):
    """
    Choose integer numbers of retained/rejected objects assigned to train.

    The objective is to keep BOTH:
        1. the full category close to train_fraction
        2. the retained subset close to train_fraction

    This means the canonical split is defined over the complete dataset,
    while remaining stable after event-density trimming.
    """

    n_total = n_retained + n_rejected

    if n_total == 0:
        return 0, 0

    # Desired numbers.
    target_total_train = train_fraction * n_total
    target_retained_train = train_fraction * n_retained
    target_rejected_train = train_fraction * n_rejected

    best = None

    for n_train_retained in range(n_retained + 1):
        for n_train_rejected in range(n_rejected + 1):

            n_train_total = n_train_retained + n_train_rejected

            # -------------------------------------------------------------
            # Errors
            # -------------------------------------------------------------

            # Full-category train proportion.
            total_error = abs(
                n_train_total - target_total_train
            )

            # Retained-subset train proportion.
            retained_error = abs(
                n_train_retained - target_retained_train
            )

            # Rejected-subset train proportion.
            rejected_error = abs(
                n_train_rejected - target_rejected_train
            )

            # Strongly prioritise:
            #   1) full-category 70/30
            #   2) retained 70/30
            #   3) rejected 70/30
            score = (
                2.0 * total_error
                + 1.0 * retained_error
                + 0.25 * rejected_error
            )

            # -------------------------------------------------------------
            # Avoid empty train/test partitions when possible
            # -------------------------------------------------------------

            penalty = 0.0

            if n_total >= 2:
                if n_train_total == 0 or n_train_total == n_total:
                    penalty += 1000.0

            if n_retained >= 2:
                if (
                    n_train_retained == 0
                    or n_train_retained == n_retained
                ):
                    penalty += 100.0

            score += penalty

            candidate = (
                score,
                n_train_retained,
                n_train_rejected,
            )

            if best is None or candidate < best:
                best = candidate

    _, n_train_retained, n_train_rejected = best

    return n_train_retained, n_train_rejected


def split_objects(
    objects,
    n_train,
    rng,
):
    """
    Deterministically shuffle a sorted list and assign n_train objects
    to train.
    """

    objects = sorted(objects)
    rng.shuffle(objects)

    train = objects[:n_train]
    test = objects[n_train:]

    return train, test


# =============================================================================
# LOAD DATA
# =============================================================================

with PATH_JSON.open("r", encoding="utf-8") as f:
    toys = json.load(f)

metadata = pd.read_csv(PATH_METADATA)


# =============================================================================
# CHECK METADATA COLUMNS
# =============================================================================

required_columns = {
    "object_category",
    "object_sample",
    "status",
}

missing = required_columns - set(metadata.columns)

if missing:
    raise ValueError(
        f"metadata.csv is missing required columns: {sorted(missing)}"
    )


# =============================================================================
# PREPARE TOYS4K OBJECT TABLE
# =============================================================================

toy_rows = []

for category, paths in toys.items():
    for blend_path in paths:
        toy_rows.append(
            {
                "object_category": category,
                "object_no": extract_object_name(blend_path),
            }
        )

toys_df = pd.DataFrame(toy_rows)

toys_df = (
    toys_df
    .sort_values(["object_category", "object_no"])
    .reset_index(drop=True)
)


# =============================================================================
# BASIC CHECKS
# =============================================================================

print("=" * 80)
print("INPUT DATA")
print("=" * 80)

print(f"Toys4K JSON:")
print(f"  Objects    : {len(toys_df)}")
print(f"  Categories : {toys_df['object_category'].nunique()}")

print()

print(f"Metadata:")
print(f"  Objects    : {len(metadata)}")
print(f"  Categories : {metadata['object_category'].nunique()}")

print()


# =============================================================================
# MAP METADATA OBJECT NAMES
# =============================================================================

metadata = metadata.copy()

metadata["object_no"] = metadata["object_sample"].astype(str)

metadata["retained"] = metadata["status"].eq("ok")


# =============================================================================
# VERIFY TOYS JSON AND METADATA REFER TO THE SAME OBJECTS
# =============================================================================

toys_keys = set(
    zip(
        toys_df["object_category"],
        toys_df["object_no"],
    )
)

metadata_keys = set(
    zip(
        metadata["object_category"],
        metadata["object_no"],
    )
)

only_json = toys_keys - metadata_keys
only_metadata = metadata_keys - toys_keys

if only_json:
    print(
        f"WARNING: {len(only_json)} objects are in JSON but not metadata."
    )
    print(sorted(only_json)[:20])

if only_metadata:
    print(
        f"WARNING: {len(only_metadata)} objects are in metadata but not JSON."
    )
    print(sorted(only_metadata)[:20])

if not only_json and not only_metadata:
    print("JSON and metadata contain exactly the same objects.")

print()


# =============================================================================
# ATTACH RETENTION STATUS TO COMPLETE TOYS4K TABLE
# =============================================================================

split_source = toys_df.merge(
    metadata[
        [
            "object_category",
            "object_no",
            "retained",
        ]
    ],
    on=[
        "object_category",
        "object_no",
    ],
    how="left",
    validate="one_to_one",
)

if split_source["retained"].isna().any():
    bad = split_source[
        split_source["retained"].isna()
    ]

    raise ValueError(
        "Some Toys4K objects have no retention status in metadata:\n"
        + bad.to_string(index=False)
    )


# =============================================================================
# CREATE CANONICAL SPLIT
# =============================================================================

rng = random.Random(SEED)

split_rows = []

for category in sorted(
    split_source["object_category"].unique()
):

    category_df = split_source[
        split_source["object_category"] == category
    ]

    retained_objects = (
        category_df.loc[
            category_df["retained"],
            "object_no",
        ]
        .tolist()
    )

    rejected_objects = (
        category_df.loc[
            ~category_df["retained"],
            "object_no",
        ]
        .tolist()
    )

    n_retained = len(retained_objects)
    n_rejected = len(rejected_objects)

    (
        n_train_retained,
        n_train_rejected,
    ) = optimal_train_counts(
        n_retained=n_retained,
        n_rejected=n_rejected,
        train_fraction=TRAIN_FRACTION,
    )

    train_retained, test_retained = split_objects(
        retained_objects,
        n_train_retained,
        rng,
    )

    train_rejected, test_rejected = split_objects(
        rejected_objects,
        n_train_rejected,
        rng,
    )

    for object_no in train_retained:
        split_rows.append(
            {
                "object_category": category,
                "object_no": object_no,
                "split": "train",
            }
        )

    for object_no in test_retained:
        split_rows.append(
            {
                "object_category": category,
                "object_no": object_no,
                "split": "test",
            }
        )

    for object_no in train_rejected:
        split_rows.append(
            {
                "object_category": category,
                "object_no": object_no,
                "split": "train",
            }
        )

    for object_no in test_rejected:
        split_rows.append(
            {
                "object_category": category,
                "object_no": object_no,
                "split": "test",
            }
        )


split_df = pd.DataFrame(split_rows)

split_df = (
    split_df
    .sort_values(["object_category", "object_no"])
    .reset_index(drop=True)
)


# =============================================================================
# GLOBAL CANONICAL SPLIT CHECK
# =============================================================================

n_total = len(split_df)

n_train = (split_df["split"] == "train").sum()
n_test = (split_df["split"] == "test").sum()

print("=" * 80)
print("CANONICAL SPLIT — FULL DATASET")
print("=" * 80)

print(f"Total objects : {n_total}")
print(
    f"Train         : {n_train} "
    f"({n_train / n_total:.2%})"
)
print(
    f"Test          : {n_test} "
    f"({n_test / n_total:.2%})"
)

print()


# =============================================================================
# MERGE SPLIT INTO METADATA
# =============================================================================

metadata_split = metadata.merge(
    split_df,
    on=[
        "object_category",
        "object_no",
    ],
    how="left",
    validate="one_to_one",
)

if metadata_split["split"].isna().any():
    raise ValueError(
        "Some metadata objects could not be mapped to the canonical split."
    )


# Canonical portable split consumed by datasets/fov_saccade.py.
object_split = metadata_split[
    [
        "object_id",
        "object_category",
        "object_no",
        "split",
    ]
].copy()

object_split = (
    object_split
    .sort_values("object_id")
    .reset_index(drop=True)
)

if object_split["object_id"].duplicated().any():
    raise ValueError("object_split contains duplicated object_id values.")


# =============================================================================
# TRIMMED DATASET CHECK
# =============================================================================

trimmed = metadata_split[
    metadata_split["retained"]
].copy()

trim_total = len(trimmed)

trim_train = (
    trimmed["split"] == "train"
).sum()

trim_test = (
    trimmed["split"] == "test"
).sum()


print("=" * 80)
print("AFTER EVENT-DENSITY TRIMMING")
print("=" * 80)

print(f"Retained objects: {trim_total}")

print(
    f"Train: {trim_train} "
    f"({trim_train / trim_total:.2%})"
)

print(
    f"Test : {trim_test} "
    f"({trim_test / trim_total:.2%})"
)

print()

print(
    "Deviation from requested train ratio: "
    f"{(trim_train / trim_total - TRAIN_FRACTION) * 100:+.2f} percentage points"
)

print()


# =============================================================================
# CATEGORY-LEVEL SUMMARY
# =============================================================================

full_counts = (
    metadata_split
    .groupby(
        [
            "object_category",
            "split",
        ]
    )
    .size()
    .unstack(fill_value=0)
)

trimmed_counts = (
    trimmed
    .groupby(
        [
            "object_category",
            "split",
        ]
    )
    .size()
    .unstack(fill_value=0)
)


for df in [full_counts, trimmed_counts]:
    for col in ["train", "test"]:
        if col not in df.columns:
            df[col] = 0


all_categories = sorted(
    metadata_split["object_category"].unique()
)

summary = pd.DataFrame(
    index=all_categories
)

summary["before_train"] = full_counts["train"]
summary["before_test"] = full_counts["test"]

summary["after_train"] = trimmed_counts["train"]
summary["after_test"] = trimmed_counts["test"]

summary = summary.fillna(0)

integer_columns = [
    "before_train",
    "before_test",
    "after_train",
    "after_test",
]

summary[integer_columns] = (
    summary[integer_columns]
    .astype(int)
)


summary["before_total"] = (
    summary["before_train"]
    + summary["before_test"]
)

summary["after_total"] = (
    summary["after_train"]
    + summary["after_test"]
)


summary["before_train_fraction"] = (
    summary["before_train"]
    / summary["before_total"]
)

summary["after_train_fraction"] = (
    summary["after_train"]
    / summary["after_total"]
)


summary["train_fraction_change_pp"] = (
    summary["after_train_fraction"]
    - summary["before_train_fraction"]
) * 100


summary["distance_from_70_before_pp"] = (
    summary["before_train_fraction"]
    - TRAIN_FRACTION
).abs() * 100


summary["distance_from_70_after_pp"] = (
    summary["after_train_fraction"]
    - TRAIN_FRACTION
).abs() * 100


summary["objects_removed"] = (
    summary["before_total"]
    - summary["after_total"]
)


summary["retained_fraction"] = (
    summary["after_total"]
    / summary["before_total"]
)


summary = (
    summary
    .reset_index()
    .rename(
        columns={
            "index": "object_category"
        }
    )
)


# =============================================================================
# PRINT CATEGORY SUMMARY
# =============================================================================

print("=" * 80)
print("CATEGORY-LEVEL SPLIT STABILITY")
print("=" * 80)

display_columns = [
    "object_category",
    "before_train",
    "before_test",
    "after_train",
    "after_test",
    "before_train_fraction",
    "after_train_fraction",
    "distance_from_70_before_pp",
    "distance_from_70_after_pp",
    "train_fraction_change_pp",
    "objects_removed",
]

print(
    summary[
        display_columns
    ]
    .sort_values(
        "distance_from_70_after_pp",
        ascending=False,
    )
    .to_string(
        index=False,
        formatters={
            "before_train_fraction": "{:.3f}".format,
            "after_train_fraction": "{:.3f}".format,
            "distance_from_70_before_pp": "{:.2f}".format,
            "distance_from_70_after_pp": "{:.2f}".format,
            "train_fraction_change_pp": "{:+.2f}".format,
        },
    )
)

print()


# =============================================================================
# ADD USEFUL FLAGS
# =============================================================================

summary["low_test_support_after"] = (
    summary["after_test"] < 3
)

summary["large_ratio_deviation_after"] = (
    summary["distance_from_70_after_pp"] > 10
)


print("=" * 80)
print("POTENTIAL ISSUES AFTER TRIMMING")
print("=" * 80)

problematic = summary[
    summary["low_test_support_after"]
    | summary["large_ratio_deviation_after"]
]

if problematic.empty:
    print("No major category-level split issues detected.")
else:
    print(
        problematic[
            [
                "object_category",
                "after_train",
                "after_test",
                "after_train_fraction",
                "distance_from_70_after_pp",
                "objects_removed",
            ]
        ].to_string(
            index=False,
            formatters={
                "after_train_fraction": "{:.3f}".format,
                "distance_from_70_after_pp": "{:.2f}".format,
            },
        )
    )

print()


# =============================================================================
# FINAL SANITY CHECKS
# =============================================================================

print("=" * 80)
print("SANITY CHECKS")
print("=" * 80)

print(
    f"Full categories    : "
    f"{metadata_split['object_category'].nunique()}"
)

print(
    f"Trimmed categories : "
    f"{trimmed['object_category'].nunique()}"
)

lost_categories = (
    set(metadata_split["object_category"])
    - set(trimmed["object_category"])
)

if lost_categories:
    print(
        "Categories lost after trimming:",
        sorted(lost_categories),
    )
else:
    print("No category is completely lost after trimming.")

print()


# =============================================================================
# SAVE OUTPUTS
# =============================================================================

object_split.to_csv(
    SPLIT_CSV,
    index=False,
)

metadata_split.to_csv(
    METADATA_SPLIT_CSV,
    index=False,
)

summary.to_csv(
    SUMMARY_CSV,
    index=False,
)


print("=" * 80)
print("OUTPUT FILES")
print("=" * 80)

print(f"Canonical split:")
print(f"  {SPLIT_CSV}")

print()

print(f"Metadata with split:")
print(f"  {METADATA_SPLIT_CSV}")

print()

print(f"Split analysis:")
print(f"  {SUMMARY_CSV}")