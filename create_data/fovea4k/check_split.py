# -*- coding: utf-8 -*-
"""
FOVEA-4K test-set inspection report.

Creates a multi-page PDF containing one row per retained TEST object:

    object class | object ID | initial mask | RGB foveation | event foveation

Run from:
    ap-cltt/create_data/fovea4k/

Alejandro Rodriguez-Garcia
"""

from pathlib import Path
import math
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SPLIT_CSV = BASE_DIR / "object_split.csv"
METADATA_CSV = BASE_DIR / "metadata.csv"

DATASET_ROOT = Path(
    r"C:\Users\c3055922\Documents\DATASETS\FOVEA-4K\sweep_00000"
)

ROTATION_FOLDER = "rot_el+30.0_az+315.0"

MASK_REL_PATH = (
    Path("tmp")
    / "mask_00100_mask.png"
)

RGB_REL_PATH = (
    Path("RGB")
    / "fov_blur"
    / "colorfovblur_00100.png"
)

EVENT_REL_PATH = (
    Path("EVENTS")
    / "fov_events"
    / "ev_fov_00100.png"
)

OUTPUT_PDF = (
    BASE_DIR
    / "fovea4k_test_objects.pdf"
)

FILTER_RETAINED_ONLY = True

ROWS_PER_PAGE = 6
FIGSIZE = (18.0, 11.7)
DPI = 200

# None -> all retained TEST objects
# 20   -> first 20 only
MAX_OBJECTS = None


# ============================================================
# Helpers
# ============================================================

def normalize_object_id(value):
    """
    Normalize object IDs to obj_XXXXX.
    """

    if pd.isna(value):
        return None

    value = str(value).strip()

    match = re.search(r"(\d+)", value)

    if match is None:
        raise ValueError(
            f"Could not extract object index from: {value}"
        )

    return f"obj_{int(match.group(1)):05d}"


def find_column(df, candidates):
    """
    Find a dataframe column from several possible names.
    """

    lookup = {
        col.lower().strip(): col
        for col in df.columns
    }

    for candidate in candidates:
        key = candidate.lower().strip()

        if key in lookup:
            return lookup[key]

    raise ValueError(
        "Could not find any of the expected columns:\n"
        f"{candidates}\n\n"
        f"Available columns:\n"
        f"{list(df.columns)}"
    )


def read_image(path):
    """
    Load ordinary RGB/event images.
    """

    if path is None:
        return None

    path = Path(path)

    if not path.exists():
        return None

    try:
        with Image.open(path) as img:

            if img.mode in {
                "1",
                "L",
                "I",
                "I;16",
                "F",
            }:
                return np.asarray(
                    img.convert("L")
                )

            return np.asarray(
                img.convert("RGB")
            )

    except Exception as exc:

        print(
            f"[WARNING] Could not read:\n"
            f"    {path}\n"
            f"    {exc}"
        )

        return None


def read_mask_on_gray(path):
    """
    Display the original mask PNG on a gray background.

    Background:
        RGB = (0.5, 0.5, 0.5)

    Important:
        The object pixel values are NOT used as alpha.

        - If the PNG contains a real alpha channel, that alpha
          channel is used normally.
        - Otherwise, black pixels are treated as background and
          replaced by gray.
        - All foreground pixels preserve their original appearance.
    """

    if path is None:
        return None

    path = Path(path)

    if not path.exists():
        return None

    try:
        with Image.open(path) as img:

            # ------------------------------------------------
            # Case 1: PNG already contains transparency
            # ------------------------------------------------

            has_alpha = (
                "A" in img.getbands()
                or "transparency" in img.info
            )

            if has_alpha:

                rgba = img.convert("RGBA")

                background = Image.new(
                    "RGBA",
                    rgba.size,
                    (128, 128, 128, 255),
                )

                composite = Image.alpha_composite(
                    background,
                    rgba,
                )

                return np.asarray(
                    composite.convert("RGB")
                )

            # ------------------------------------------------
            # Case 2: ordinary PNG with black background
            # ------------------------------------------------

            rgb = np.asarray(
                img.convert("RGB")
            )

            # Start with uniform gray background
            out = np.full(
                rgb.shape,
                128,
                dtype=np.uint8,
            )

            # Anything non-black belongs to the original mask/object
            foreground = np.any(
                rgb > 0,
                axis=2,
            )

            # Copy original pixels exactly
            out[foreground] = rgb[foreground]

            return out

    except Exception as exc:

        print(
            f"[WARNING] Could not read mask:\n"
            f"    {path}\n"
            f"    {exc}"
        )

        return None


def find_first_image(directory):
    """
    Return the first image found in a directory.
    """

    directory = Path(directory)

    if not directory.exists():
        return None

    files = []

    for pattern in [
        "*.png",
        "*.jpg",
        "*.jpeg",
    ]:
        files.extend(
            directory.glob(pattern)
        )

    files = sorted(files)

    if not files:
        return None

    return files[0]


def find_rgb_image(view_dir):
    """
    Representative RGB foveation.

    Priority:
        1. colorfovblur_00100.png
        2. first RGB/fov_blur image
        3. first RGB/crops image
        4. first RGB/fov_black image
    """

    view_dir = Path(view_dir)

    preferred = (
        view_dir
        / RGB_REL_PATH
    )

    if preferred.exists():
        return preferred

    fallback_dirs = [
        view_dir / "RGB" / "fov_blur",
        view_dir / "RGB" / "crops",
        view_dir / "RGB" / "fov_black",
    ]

    for directory in fallback_dirs:

        image = find_first_image(
            directory
        )

        if image is not None:
            return image

    return None


def find_event_image(view_dir):
    """
    Representative event foveation.

    Priority:
        1. ev_fov_00100.png
        2. first EVENTS/fov_events image
    """

    view_dir = Path(view_dir)

    preferred = (
        view_dir
        / EVENT_REL_PATH
    )

    if preferred.exists():
        return preferred

    return find_first_image(
        view_dir
        / "EVENTS"
        / "fov_events"
    )


# ============================================================
# Load TEST objects
# ============================================================

def load_test_objects():
    """
    object_split.csv:
        canonical train/test assignment

    metadata.csv:
        object ID
        object category
        trimming status
    """

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------

    split_df = pd.read_csv(
        SPLIT_CSV
    )

    split_object_col = find_column(
        split_df,
        [
            "object_id",
            "obj_id",
            "object",
        ],
    )

    split_col = find_column(
        split_df,
        [
            "split",
            "partition",
            "set",
        ],
    )

    split_df = split_df.copy()

    split_df["object_id"] = (
        split_df[split_object_col]
        .apply(normalize_object_id)
    )

    split_df["split"] = (
        split_df[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # --------------------------------------------------------
    # TEST only
    # --------------------------------------------------------

    test_split = (
        split_df[
            split_df["split"] == "test"
        ][
            [
                "object_id",
                "split",
            ]
        ]
        .copy()
    )

    print(
        f"Canonical TEST objects : "
        f"{len(test_split)}"
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = pd.read_csv(
        METADATA_CSV
    )

    object_col = find_column(
        metadata,
        [
            "object_id",
            "obj_id",
        ],
    )

    category_col = find_column(
        metadata,
        [
            "object_category",
            "objrct_category",
            "object_class",
            "category",
            "class",
        ],
    )

    status_col = find_column(
        metadata,
        [
            "status",
        ],
    )

    metadata = metadata.copy()

    metadata["object_id"] = (
        metadata[object_col]
        .apply(normalize_object_id)
    )

    keep_columns = [
        "object_id",
        category_col,
        status_col,
    ]

    metadata = (
        metadata[
            keep_columns
        ]
        .drop_duplicates(
            subset="object_id"
        )
        .reset_index(drop=True)
    )

    metadata = metadata.rename(
        columns={
            category_col: "object_category",
            status_col: "status",
        }
    )

    # --------------------------------------------------------
    # Merge
    # --------------------------------------------------------

    test_df = test_split.merge(
        metadata,
        on="object_id",
        how="left",
        validate="one_to_one",
    )

    missing_metadata = (
        test_df["object_category"]
        .isna()
        .sum()
    )

    if missing_metadata:
        raise RuntimeError(
            f"{missing_metadata} TEST objects could not "
            f"be matched to metadata.csv."
        )

    # --------------------------------------------------------
    # Retained objects only
    # --------------------------------------------------------

    if FILTER_RETAINED_ONLY:

        test_df = (
            test_df[
                test_df["status"] == "ok"
            ]
            .copy()
        )

    # --------------------------------------------------------
    # Numerical sorting
    # --------------------------------------------------------

    test_df["object_number"] = (
        test_df["object_id"]
        .str.extract(
            r"(\d+)",
            expand=False,
        )
        .astype(int)
    )

    test_df = (
        test_df
        .sort_values("object_number")
        .reset_index(drop=True)
    )

    if MAX_OBJECTS is not None:

        test_df = (
            test_df
            .iloc[:MAX_OBJECTS]
            .copy()
        )

    print(
        f"Retained TEST objects  : "
        f"{len(test_df)}"
    )

    return test_df


# ============================================================
# Build report records
# ============================================================

def build_records(test_df):

    records = []

    missing_masks = []
    missing_rgb = []
    missing_events = []

    for _, row in test_df.iterrows():

        object_id = row["object_id"]

        object_class = str(
            row["object_category"]
        )

        view_dir = (
            DATASET_ROOT
            / object_id
            / ROTATION_FOLDER
        )

        # ----------------------------------------------------
        # Files
        # ----------------------------------------------------

        mask_path = (
            view_dir
            / MASK_REL_PATH
        )

        rgb_path = find_rgb_image(
            view_dir
        )

        event_path = find_event_image(
            view_dir
        )

        # ----------------------------------------------------
        # Missing
        # ----------------------------------------------------

        if not mask_path.exists():
            missing_masks.append(
                object_id
            )

        if rgb_path is None:
            missing_rgb.append(
                object_id
            )

        if event_path is None:
            missing_events.append(
                object_id
            )

        # ----------------------------------------------------
        # Record
        # ----------------------------------------------------

        records.append(
            {
                "object_class": object_class,
                "object_id": object_id,
                "mask_path": mask_path,
                "rgb_path": rgb_path,
                "event_path": event_path,
            }
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print(
        f"Missing masks      : "
        f"{len(missing_masks)}"
    )

    print(
        f"Missing RGB images : "
        f"{len(missing_rgb)}"
    )

    print(
        f"Missing event imgs : "
        f"{len(missing_events)}"
    )

    if missing_masks:
        print(
            "\nFirst objects with missing masks:"
        )
        print(
            missing_masks[:20]
        )

    if missing_rgb:
        print(
            "\nFirst objects with missing RGB images:"
        )
        print(
            missing_rgb[:20]
        )

    if missing_events:
        print(
            "\nFirst objects with missing event images:"
        )
        print(
            missing_events[:20]
        )

    return records


# ============================================================
# Plot helpers
# ============================================================

def format_cell(ax):

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():

        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_edgecolor("0.7")


def draw_header(ax, label):

    format_cell(ax)

    ax.set_facecolor(
        "0.92"
    )

    ax.text(
        0.5,
        0.5,
        label,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        transform=ax.transAxes,
    )


def draw_text(ax, text):

    format_cell(ax)

    ax.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        fontsize=10,
        transform=ax.transAxes,
    )


def draw_image(
    ax,
    image,
    missing_text="Missing",
):

    format_cell(ax)

    if image is None:

        ax.text(
            0.5,
            0.5,
            missing_text,
            ha="center",
            va="center",
            fontsize=10,
            transform=ax.transAxes,
        )

        return

    if image.ndim == 2:

        ax.imshow(
            image,
            cmap="gray",
            interpolation="nearest",
        )

    else:

        ax.imshow(
            image,
            interpolation="nearest",
        )

    ax.set_aspect(
        "equal"
    )


def draw_mask(
    ax,
    mask,
):
    """
    Draw already-composited mask.

    The object is preserved exactly from the PNG.
    The background is RGB (0.5, 0.5, 0.5).
    """

    format_cell(ax)

    if mask is None:

        ax.set_facecolor(
            (
                0.5,
                0.5,
                0.5,
            )
        )

        ax.text(
            0.5,
            0.5,
            "Mask missing",
            ha="center",
            va="center",
            fontsize=10,
            transform=ax.transAxes,
        )

        return

    ax.imshow(
        mask,
        interpolation="nearest",
    )

    ax.set_aspect(
        "equal"
    )


# ============================================================
# PDF
# ============================================================

def export_pdf(records):

    OUTPUT_PDF.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    n_objects = len(
        records
    )

    n_pages = math.ceil(
        n_objects
        / ROWS_PER_PAGE
    )

    print()
    print("=" * 70)
    print("EXPORTING PDF")
    print("=" * 70)
    print(f"Objects : {n_objects}")
    print(f"Pages   : {n_pages}")
    print(f"Output  : {OUTPUT_PDF}")
    print("=" * 70)
    print()

    with PdfPages(
        OUTPUT_PDF
    ) as pdf:

        for page_idx in range(
            n_pages
        ):

            page_start = (
                page_idx
                * ROWS_PER_PAGE
            )

            page_end = min(
                page_start
                + ROWS_PER_PAGE,
                n_objects,
            )

            page_records = records[
                page_start:
                page_end
            ]

            # =================================================
            # Figure
            # =================================================

            fig = plt.figure(
                figsize=FIGSIZE
            )

            grid = fig.add_gridspec(
                ROWS_PER_PAGE + 1,
                5,

                height_ratios=[
                    0.38
                ] + [
                    1.6
                ] * ROWS_PER_PAGE,

                width_ratios=[
                    1.25,  # class
                    1.05,  # ID
                    2.0,   # mask
                    2.0,   # RGB
                    2.0,   # EVENTS
                ],

                left=0.025,
                right=0.985,
                top=0.92,
                bottom=0.04,

                hspace=0.04,
                wspace=0.04,
            )

            # =================================================
            # Title
            # =================================================

            fig.suptitle(
                (
                    "FOVEA-4K — Test objects"
                    f"    |    "
                    f"{page_start + 1}–{page_end} "
                    f"of {n_objects}"
                    f"    |    "
                    f"Page {page_idx + 1}/{n_pages}"
                ),
                fontsize=14,
                y=0.965,
            )

            # =================================================
            # Headers
            # =================================================

            headers = [
                "Object class",
                "Object ID",
                "Initial mask",
                "RGB foveation",
                "Event foveation",
            ]

            for col_idx, label in enumerate(
                headers
            ):

                ax = fig.add_subplot(
                    grid[
                        0,
                        col_idx,
                    ]
                )

                draw_header(
                    ax,
                    label,
                )

            # =================================================
            # Rows
            # =================================================

            for row_idx in range(
                ROWS_PER_PAGE
            ):

                grid_row = (
                    row_idx + 1
                )

                # ---------------------------------------------
                # Empty final rows
                # ---------------------------------------------

                if row_idx >= len(
                    page_records
                ):

                    for col_idx in range(
                        5
                    ):

                        ax = fig.add_subplot(
                            grid[
                                grid_row,
                                col_idx,
                            ]
                        )

                        format_cell(
                            ax
                        )

                    continue

                rec = page_records[
                    row_idx
                ]

                # ---------------------------------------------
                # Object class
                # ---------------------------------------------

                ax = fig.add_subplot(
                    grid[
                        grid_row,
                        0,
                    ]
                )

                draw_text(
                    ax,
                    rec["object_class"],
                )

                # ---------------------------------------------
                # Object ID
                # ---------------------------------------------

                ax = fig.add_subplot(
                    grid[
                        grid_row,
                        1,
                    ]
                )

                draw_text(
                    ax,
                    rec["object_id"],
                )

                # ---------------------------------------------
                # Initial mask
                # ---------------------------------------------

                mask = read_mask_on_gray(
                    rec["mask_path"]
                )

                ax = fig.add_subplot(
                    grid[
                        grid_row,
                        2,
                    ]
                )

                draw_mask(
                    ax,
                    mask,
                )

                # ---------------------------------------------
                # RGB
                # ---------------------------------------------

                rgb = read_image(
                    rec["rgb_path"]
                )

                ax = fig.add_subplot(
                    grid[
                        grid_row,
                        3,
                    ]
                )

                draw_image(
                    ax,
                    rgb,
                    missing_text="RGB missing",
                )

                # ---------------------------------------------
                # EVENTS
                # ---------------------------------------------

                events = read_image(
                    rec["event_path"]
                )

                ax = fig.add_subplot(
                    grid[
                        grid_row,
                        4,
                    ]
                )

                draw_image(
                    ax,
                    events,
                    missing_text="Events missing",
                )

            # =================================================
            # Save page
            # =================================================

            pdf.savefig(
                fig,
                dpi=DPI,
                bbox_inches="tight",
            )

            plt.close(
                fig
            )

            print(
                f"Page "
                f"{page_idx + 1:03d}"
                f"/"
                f"{n_pages:03d}"
                f" | objects "
                f"{page_start + 1}"
                f"–"
                f"{page_end}"
            )

    print()
    print(
        f"Saved:\n"
        f"{OUTPUT_PDF}"
    )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print("FOVEA-4K TEST DATASET REPORT")
    print("=" * 70)

    print(
        f"Split    : {SPLIT_CSV}"
    )

    print(
        f"Metadata : {METADATA_CSV}"
    )

    print(
        f"Dataset  : {DATASET_ROOT}"
    )

    print(
        f"Output   : {OUTPUT_PDF}"
    )

    print("=" * 70)
    print()

    # --------------------------------------------------------
    # TEST split + metadata
    # --------------------------------------------------------

    test_df = load_test_objects()

    # --------------------------------------------------------
    # Build records
    # --------------------------------------------------------

    records = build_records(
        test_df
    )

    # --------------------------------------------------------
    # Export PDF
    # --------------------------------------------------------

    export_pdf(
        records
    )