# -*- coding: utf-8 -*-
"""
Inspect the FIRST TEST foveation (foveation #102, zero-based frame 101)
for the canonical object split.

For each retained TEST object the PDF shows:

    object class | object ID | initial mask + reconstructed test point
    | RGB foveation 102 | event foveation 102

The important point is that the position of foveation 102 is NOT obtained by
simply summing dx_px/dy_px in pixel space.

Instead, we reproduce the same geometry used by the foveation simulator / FOVPos:

    local fixation pixel
        -> local pan/tilt rotation
        -> accumulate pan/tilt rotations
        -> project accumulated rotation back to the initial image plane

This follows the geometry in precompute_saccades_pos.py.

Known limitation:
    saccades_dxdy.dat contains the inter-foveation saccades, but not the full
    microsaccade/drift trajectory inside each fixation. Therefore the final '+'
    is still an approximation to the true registration on the initial mask.

Run from repository root:

    python create_data/fovea4k/test_fov_check.py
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

OUTPUT_PDF = BASE_DIR / "fovea4k_test_foveation102_rotation_mapped.pdf"
OUTPUT_CSV = BASE_DIR / "fovea4k_test_foveation102_direct_actions.csv"

FILTER_RETAINED_ONLY = True
MAX_OBJECTS = None

ROWS_PER_PAGE = 6
FIGSIZE = (18.0, 11.7)
DPI = 200

# 126 total foveations.
# Intra-object split uses 101 train + 25 test.
N_TOTAL_FOVEATIONS = 126
N_TRAIN_FOVEATIONS = 101
N_TEST_FOVEATIONS = 25

FIRST_TEST_FRAME = 101          # zero-based
FIRST_TEST_FOVEATION = 102      # one-based human label

# To go from state/frame 0 to state/frame 101:
# apply saccades 0..100 inclusive.
N_SACCADES_TO_TEST = 101

assert N_TOTAL_FOVEATIONS == 126
assert N_TRAIN_FOVEATIONS == 101
assert N_TEST_FOVEATIONS == 25
assert FIRST_TEST_FRAME == N_TRAIN_FOVEATIONS
assert FIRST_TEST_FOVEATION == FIRST_TEST_FRAME + 1
assert N_SACCADES_TO_TEST == FIRST_TEST_FRAME


# ============================================================
# Geometry: copied from precompute_saccades_pos.py / FOVPos
# ============================================================

W_SENSOR = 128
H_SENSOR = 128

# Pixel center used by the angular projection.
CX_ANGLE = 0.5 * (W_SENSOR - 1)   # 63.5
CY_ANGLE = 0.5 * (H_SENSOR - 1)   # 63.5

# Local action convention used by the dataloader.
CENTER_ACTION = (64.0, 64.0)

FOCAL_MM = 50.0
SENSOR_WIDTH_MM = 32.0
SENSOR_HEIGHT_MM = 32.0

ANGLE_X = 2.0 * math.atan(
    SENSOR_WIDTH_MM / (2.0 * FOCAL_MM)
)

ANGLE_Y = 2.0 * math.atan(
    SENSOR_HEIGHT_MM / (2.0 * FOCAL_MM)
)

DELTA_PAN_SIGN = -1.0
DELTA_TILT_SIGN = 1.0

PROJECT_PAN_SIGN = -1.0
PROJECT_TILT_SIGN = -1.0


def pixel_to_angle_exact(
    x_px,
    y_px,
    W=W_SENSOR,
    H=H_SENSOR,
):
    """
    Replica Blender_DvsSensor.pixel_to_angle.
    """

    cx = 0.5 * (W - 1)
    cy = 0.5 * (H - 1)

    dx = (float(x_px) - cx) / cx
    dy = (float(y_px) - cy) / cy

    pan_off = math.atan(
        dx * math.tan(ANGLE_X / 2.0)
    )

    tilt_off = -math.atan(
        dy * math.tan(ANGLE_Y / 2.0)
    )

    return float(pan_off), float(tilt_off)


def fixation_pixel_to_saccade_delta_pan_tilt(
    fixation_xy,
):
    """
    Replica queue_attention_saccade_to_pixel:

        pan  = -pan_off
        tilt =  tilt_off
    """

    fx = float(fixation_xy[0])
    fy = float(fixation_xy[1])

    pan_off, tilt_off = pixel_to_angle_exact(
        fx,
        fy,
    )

    dpan = DELTA_PAN_SIGN * pan_off
    dtilt = DELTA_TILT_SIGN * tilt_off

    return float(dpan), float(dtilt)


def accumulated_pan_tilt_from_fixations(
    fixation_xy,
):
    """
    angles[0]     = initial camera state.
    angles[t]     = state before saccade t.
    angles[t + 1] = state after saccade t.
    """

    fixation_xy = np.asarray(
        fixation_xy,
        dtype=np.float64,
    )

    pan = 0.0
    tilt = 0.0

    angles = [
        [pan, tilt]
    ]

    for fixation in fixation_xy:

        dpan, dtilt = (
            fixation_pixel_to_saccade_delta_pan_tilt(
                fixation
            )
        )

        pan += dpan
        tilt += dtilt

        angles.append(
            [pan, tilt]
        )

    return np.asarray(
        angles,
        dtype=np.float64,
    )


def project_accumulated_pan_tilt_to_reference_pixel(
    pan,
    tilt,
):
    """
    Project accumulated pan/tilt onto the INITIAL image plane.

    This is the critical step missing from a naive cumulative dx/dy sum.
    """

    x = (
        CX_ANGLE
        + PROJECT_PAN_SIGN
        * CX_ANGLE
        * math.tan(float(pan))
        / (
            math.tan(ANGLE_X / 2.0)
            + 1e-12
        )
    )

    y = (
        CY_ANGLE
        + PROJECT_TILT_SIGN
        * CY_ANGLE
        * math.tan(float(tilt))
        / (
            math.tan(ANGLE_Y / 2.0)
            + 1e-12
        )
    )

    return float(x), float(y)



def direct_action_from_reference_pixel(
    x_ref_px,
    y_ref_px,
):
    """
    Convert the reconstructed foveation position in the INITIAL image plane
    into ONE direct local action from the initial camera centre.

    Dataloader/action convention:
        dx = fx - 64
        dy = -(fy - 64)

    Therefore:
        fx_direct = x_ref_px
        fy_direct = y_ref_px

        dx_direct = x_ref_px - 64
        dy_direct = -(y_ref_px - 64)

    The corresponding one-shot camera angular command is computed with the
    same pixel -> pan/tilt mapping used by the simulator.

    This is NOT sum(dx_px), sum(dy_px).
    """

    fx_direct = float(
        x_ref_px
    )

    fy_direct = float(
        y_ref_px
    )

    dx_direct = float(
        fx_direct
        - CENTER_ACTION[0]
    )

    dy_direct = float(
        -(
            fy_direct
            - CENTER_ACTION[1]
        )
    )

    dpan_direct, dtilt_direct = (
        fixation_pixel_to_saccade_delta_pan_tilt(
            (
                fx_direct,
                fy_direct,
            )
        )
    )

    return {
        "fx_direct_px":
            fx_direct,

        "fy_direct_px":
            fy_direct,

        "dx_direct_px":
            dx_direct,

        "dy_direct_px":
            dy_direct,

        "dpan_direct_rad":
            float(
                dpan_direct
            ),

        "dtilt_direct_rad":
            float(
                dtilt_direct
            ),

        "dpan_direct_deg":
            float(
                math.degrees(
                    dpan_direct
                )
            ),

        "dtilt_direct_deg":
            float(
                math.degrees(
                    dtilt_direct
                )
            ),
    }


def reconstruct_positions_from_fixations(
    fixation_xy,
):
    """
    Return every reconstructed gaze position in initial-frame coordinates.

    positions[0]   : initial gaze
    positions[101] : gaze after saccades 0..100 = first TEST foveation
    """

    angles = accumulated_pan_tilt_from_fixations(
        fixation_xy
    )

    positions = np.asarray(
        [
            project_accumulated_pan_tilt_to_reference_pixel(
                pan,
                tilt,
            )
            for pan, tilt in angles
        ],
        dtype=np.float64,
    )

    return positions, angles


# ============================================================
# Saccade loading
# ============================================================

def load_saccade_targets(path):
    """
    Read the local fixation target used for each inter-foveation saccade.

    Preferred/current FOVEA-4K format:
        t_us fx_px fy_px dx_px dy_px

    If fx_px/fy_px are present, those are the values required by the
    pixel -> pan/tilt mapping.

    Fallback:
        if only local dx_px/dy_px exist, reconstruct the local target as

            fx = 64 + dx
            fy = 64 - dy

        because the dataloader convention is:
            dx = fx - 64
            dy = -(fy - 64)
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing saccade file: {path}"
        )

    df = pd.read_csv(
        path,
        sep=r"\s+",
        engine="python",
    )

    df.columns = [
        str(c).strip().lower()
        for c in df.columns
    ]

    # tolerate old typo / naming variants
    fx_candidates = [
        "fx_px",
        "fx",
        "x_px",
    ]

    fy_candidates = [
        "fy_px",
        "fy_py",
        "fy",
        "y_px",
    ]

    fx_col = next(
        (
            c
            for c in fx_candidates
            if c in df.columns
        ),
        None,
    )

    fy_col = next(
        (
            c
            for c in fy_candidates
            if c in df.columns
        ),
        None,
    )

    if (
        fx_col is not None
        and fy_col is not None
    ):

        fixation_xy = (
            df[
                [fx_col, fy_col]
            ]
            .apply(
                pd.to_numeric,
                errors="coerce",
            )
            .to_numpy(
                dtype=np.float64
            )
        )

        source = (
            f"{fx_col},{fy_col}"
        )

    elif (
        "dx_px" in df.columns
        and "dy_px" in df.columns
    ):

        local = (
            df[
                ["dx_px", "dy_px"]
            ]
            .apply(
                pd.to_numeric,
                errors="coerce",
            )
            .to_numpy(
                dtype=np.float64
            )
        )

        fixation_xy = np.column_stack(
            [
                CENTER_ACTION[0]
                + local[:, 0],

                CENTER_ACTION[1]
                - local[:, 1],
            ]
        )

        source = (
            "reconstructed from dx_px,dy_px"
        )

    else:

        raise ValueError(
            "Could not obtain local fixation targets from "
            f"{path}. Columns: {list(df.columns)}"
        )

    valid = np.isfinite(
        fixation_xy
    ).all(
        axis=1
    )

    fixation_xy = (
        fixation_xy[
            valid
        ]
    )

    if len(fixation_xy) < N_SACCADES_TO_TEST:

        raise RuntimeError(
            f"{path} contains only {len(fixation_xy)} valid "
            f"saccades; need at least {N_SACCADES_TO_TEST}."
        )

    return (
        fixation_xy,
        source,
        df,
    )


# ============================================================
# File helpers
# ============================================================

def normalize_object_id(value):

    if pd.isna(value):
        return None

    match = re.search(
        r"(\d+)",
        str(value),
    )

    if match is None:
        raise ValueError(
            f"Invalid object ID: {value}"
        )

    return (
        f"obj_{int(match.group(1)):05d}"
    )


def find_column(
    df,
    candidates,
):

    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:

        key = candidate.lower()

        if key in lookup:
            return lookup[key]

    raise ValueError(
        f"None of {candidates} found in "
        f"{list(df.columns)}"
    )


def sorted_pngs(
    directory,
    pattern="*.png",
):

    directory = Path(
        directory
    )

    if not directory.is_dir():
        return []

    return sorted(
        p
        for p in directory.glob(
            pattern
        )
        if p.is_file()
    )


def get_initial_mask_path(
    view_dir,
):
    """
    Original inspection code uses tmp/mask_00100_mask.png.
    Keep that exact initial mask when it exists.
    """

    preferred = (
        view_dir
        / "tmp"
        / "mask_00100_mask.png"
    )

    if preferred.is_file():
        return preferred

    masks = sorted_pngs(
        view_dir / "tmp",
        "mask_*_mask.png",
    )

    if masks:
        return masks[0]

    return None


def get_test_rgb_path(
    view_dir,
):
    """
    The AP-CLTT dataset loader indexes the SORTED foveation list.
    Therefore the first TEST observation is item 101.
    """

    frames = sorted_pngs(
        view_dir
        / "RGB"
        / "fov_blur",
        "colorfovblur_*.png",
    )

    if len(frames) > FIRST_TEST_FRAME:
        return frames[
            FIRST_TEST_FRAME
        ]

    return None


def get_test_event_path(
    view_dir,
):
    """
    Same indexing rule for event foveations.
    """

    frames = sorted_pngs(
        view_dir
        / "EVENTS"
        / "fov_events",
        "ev_fov_*.png",
    )

    if len(frames) > FIRST_TEST_FRAME:
        return frames[
            FIRST_TEST_FRAME
        ]

    return None


def read_image(path):

    if path is None:
        return None

    path = Path(path)

    if not path.is_file():
        return None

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


def read_mask_on_gray(path):

    if path is None:
        return None, None

    path = Path(path)

    if not path.is_file():
        return None, None

    with Image.open(path) as img:

        has_alpha = (
            "A" in img.getbands()
            or "transparency" in img.info
        )

        if has_alpha:

            rgba = img.convert(
                "RGBA"
            )

            arr = np.asarray(
                rgba
            )

            foreground = (
                arr[..., 3] > 0
            )

            background = Image.new(
                "RGBA",
                rgba.size,
                (128, 128, 128, 255),
            )

            composite = Image.alpha_composite(
                background,
                rgba,
            )

            display = np.asarray(
                composite.convert("RGB")
            )

            return (
                display,
                foreground,
            )

        rgb = np.asarray(
            img.convert("RGB")
        )

        foreground = np.any(
            rgb > 0,
            axis=2,
        )

        display = np.full(
            rgb.shape,
            128,
            dtype=np.uint8,
        )

        display[
            foreground
        ] = rgb[
            foreground
        ]

        return (
            display,
            foreground,
        )


# ============================================================
# TEST objects + metadata
# ============================================================

def load_test_objects():
    """
    Important:
        keep metadata.view_id and use it to resolve the actual rotation folder.

    This avoids hard-coding the rotation directory spelling.
    """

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

    split_df[
        "object_id"
    ] = (
        split_df[
            split_object_col
        ]
        .apply(
            normalize_object_id
        )
    )

    split_df[
        "split"
    ] = (
        split_df[
            split_col
        ]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    test_split = (
        split_df[
            split_df["split"]
            == "test"
        ][
            [
                "object_id",
                "split",
            ]
        ]
        .copy()
    )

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

    view_col = find_column(
        metadata,
        [
            "view_id",
            "view",
            "vision",
            "object_view",
        ],
    )

    metadata = (
        metadata
        .copy()
    )

    metadata[
        "object_id"
    ] = (
        metadata[
            object_col
        ]
        .apply(
            normalize_object_id
        )
    )

    metadata = (
        metadata[
            [
                "object_id",
                category_col,
                status_col,
                view_col,
            ]
        ]
        .drop_duplicates(
            subset="object_id"
        )
        .rename(
            columns={
                category_col:
                    "object_category",

                status_col:
                    "status",

                view_col:
                    "view_id",
            }
        )
        .reset_index(
            drop=True
        )
    )

    test_df = test_split.merge(
        metadata,
        on="object_id",
        how="left",
        validate="one_to_one",
    )

    if FILTER_RETAINED_ONLY:

        test_df = (
            test_df[
                test_df[
                    "status"
                ]
                .astype(str)
                .str.strip()
                .str.lower()
                == "ok"
            ]
            .copy()
        )

    test_df[
        "object_number"
    ] = (
        test_df[
            "object_id"
        ]
        .str.extract(
            r"(\d+)",
            expand=False,
        )
        .astype(int)
    )

    test_df = (
        test_df
        .sort_values(
            "object_number"
        )
        .reset_index(
            drop=True
        )
    )

    if MAX_OBJECTS is not None:

        test_df = (
            test_df
            .iloc[
                :MAX_OBJECTS
            ]
            .copy()
        )

    print(
        f"Canonical TEST objects : "
        f"{len(test_split)}"
    )

    print(
        f"Retained TEST objects  : "
        f"{len(test_df)}"
    )

    return test_df


# ============================================================
# Build report
# ============================================================

def build_records(
    test_df,
):

    records = []

    missing_mask = 0
    missing_rgb = 0
    missing_event = 0
    missing_saccades = 0

    n_outside = 0

    for row_idx, row in test_df.iterrows():

        object_id = row[
            "object_id"
        ]

        object_class = str(
            row[
                "object_category"
            ]
        )

        view_id = str(
            row[
                "view_id"
            ]
        )

        view_dir = (
            DATASET_ROOT
            / object_id
            / view_id
        )

        mask_path = (
            get_initial_mask_path(
                view_dir
            )
        )

        rgb_path = (
            get_test_rgb_path(
                view_dir
            )
        )

        event_path = (
            get_test_event_path(
                view_dir
            )
        )

        if mask_path is None:
            missing_mask += 1

        if rgb_path is None:
            missing_rgb += 1

        if event_path is None:
            missing_event += 1

        # Current FOVEA-4K action file.
        saccade_path = (
            view_dir
            / "saccades_dxdy.dat"
        )

        if not saccade_path.is_file():

            missing_saccades += 1

            endpoint = None
            positions = None
            angles = None
            source = None

        else:

            fixation_xy, source, _ = (
                load_saccade_targets(
                    saccade_path
                )
            )

            # EXACTLY actions 0..100.
            fixation_to_test = (
                fixation_xy[
                    :N_SACCADES_TO_TEST
                ]
            )

            (
                positions,
                angles,
            ) = (
                reconstruct_positions_from_fixations(
                    fixation_to_test
                )
            )

            # positions[0]   = initial state
            # positions[101] = first TEST state
            endpoint = tuple(
                positions[
                    N_SACCADES_TO_TEST
                ]
            )

        # ----------------------------------------------------
        # One-shot equivalent action from INITIAL camera
        # ----------------------------------------------------
        if endpoint is not None:

            direct_action = (
                direct_action_from_reference_pixel(
                    endpoint[0],
                    endpoint[1],
                )
            )

        else:

            direct_action = {
                "fx_direct_px":
                    np.nan,

                "fy_direct_px":
                    np.nan,

                "dx_direct_px":
                    np.nan,

                "dy_direct_px":
                    np.nan,

                "dpan_direct_rad":
                    np.nan,

                "dtilt_direct_rad":
                    np.nan,

                "dpan_direct_deg":
                    np.nan,

                "dtilt_direct_deg":
                    np.nan,
            }

        mask_display, foreground = (
            read_mask_on_gray(
                mask_path
            )
        )

        inside = None

        if (
            endpoint is not None
            and foreground is not None
        ):

            x, y = endpoint

            xi = int(
                round(x)
            )

            yi = int(
                round(y)
            )

            h, w = foreground.shape

            if (
                0 <= xi < w
                and
                0 <= yi < h
            ):

                inside = bool(
                    foreground[
                        yi,
                        xi,
                    ]
                )

            else:

                inside = False

                n_outside += 1

        records.append(
            {
                "object_class":
                    object_class,

                "object_id":
                    object_id,

                "view_id":
                    view_id,

                "mask_path":
                    mask_path,

                "rgb_path":
                    rgb_path,

                "event_path":
                    event_path,

                "mask_display":
                    mask_display,

                "endpoint":
                    endpoint,

                "positions":
                    positions,

                "angles":
                    angles,

                "inside_mask":
                    inside,

                "fixation_source":
                    source,

                # One-shot direct action from the initial camera.
                **direct_action,
            }
        )

        # Strong sanity print for first retained object.
        if row_idx == 0:

            print()
            print(
                "=" * 90
            )
            print(
                "FIRST OBJECT GEOMETRY CHECK"
            )
            print(
                "=" * 90
            )
            print(
                "object_id       :",
                object_id,
            )
            print(
                "view_id         :",
                view_id,
            )
            print(
                "view_dir        :",
                view_dir,
            )
            print(
                "mask            :",
                mask_path,
            )
            print(
                "RGB fov 102     :",
                rgb_path,
            )
            print(
                "event fov 102   :",
                event_path,
            )
            print(
                "saccades        :",
                saccade_path,
            )
            print(
                "fixation source :",
                source,
            )
            print(
                "endpoint fov102 :",
                endpoint,
            )

            if endpoint is not None:

                print(
                    "direct dx/dy   :",
                    (
                        direct_action[
                            "dx_direct_px"
                        ],
                        direct_action[
                            "dy_direct_px"
                        ],
                    ),
                )

                print(
                    "direct fx/fy   :",
                    (
                        direct_action[
                            "fx_direct_px"
                        ],
                        direct_action[
                            "fy_direct_px"
                        ],
                    ),
                )

                print(
                    "direct pan/tilt:",
                    (
                        direct_action[
                            "dpan_direct_rad"
                        ],
                        direct_action[
                            "dtilt_direct_rad"
                        ],
                    ),
                )

            if angles is not None:

                print(
                    "pan/tilt fov102:",
                    tuple(
                        angles[
                            N_SACCADES_TO_TEST
                        ]
                    ),
                )

            # Optional consistency check against precomputed table.
            precomputed = (
                view_dir
                / "saccades_pos.dat"
            )

            if (
                precomputed.is_file()
                and endpoint is not None
            ):

                pos_df = pd.read_csv(
                    precomputed,
                    sep=r"\s+",
                    engine="python",
                )

                if (
                    len(pos_df)
                    > N_SACCADES_TO_TEST - 1
                    and "xt1" in pos_df.columns
                    and "yt1" in pos_df.columns
                ):

                    expected = (
                        float(
                            pos_df.iloc[
                                N_SACCADES_TO_TEST - 1
                            ]["xt1"]
                        ),
                        float(
                            pos_df.iloc[
                                N_SACCADES_TO_TEST - 1
                            ]["yt1"]
                        ),
                    )

                    error = float(
                        np.linalg.norm(
                            np.asarray(endpoint)
                            - np.asarray(expected)
                        )
                    )

                    print(
                        "saccades_pos ref:",
                        expected,
                    )

                    print(
                        "mapping error px :",
                        error,
                    )

            print(
                "=" * 90
            )

    print()
    print(
        f"Missing masks      : "
        f"{missing_mask}"
    )
    print(
        f"Missing RGB        : "
        f"{missing_rgb}"
    )
    print(
        f"Missing events     : "
        f"{missing_event}"
    )
    print(
        f"Missing saccades   : "
        f"{missing_saccades}"
    )
    print(
        f"Endpoint outside initial image : "
        f"{n_outside}"
    )

    return records


# ============================================================
# Plotting
# ============================================================

def format_cell(ax):

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():

        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_edgecolor("0.7")


def draw_header(
    ax,
    label,
):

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
        fontsize=10.5,
        fontweight="bold",
        transform=ax.transAxes,
    )


def draw_text(
    ax,
    text,
):

    format_cell(ax)

    ax.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        fontsize=9.5,
        transform=ax.transAxes,
    )


def draw_image(
    ax,
    image,
    missing_text,
):

    format_cell(ax)

    if image is None:

        ax.text(
            0.5,
            0.5,
            missing_text,
            ha="center",
            va="center",
            fontsize=9,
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


def draw_mask_with_endpoint(
    ax,
    mask,
    endpoint,
    inside_mask,
):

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
            fontsize=9,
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

    if endpoint is None:
        return

    x, y = endpoint

    # Keep the real projected point.
    # If it lies outside the initial 128x128 field, do NOT clip it.
    if (
        0 <= x < W_SENSOR
        and
        0 <= y < H_SENSOR
    ):

        ax.plot(
            x,
            y,
            marker="+",
            markersize=18,
            markeredgewidth=2.8,
            color="red",
            linestyle="None",
        )

    else:

        ax.text(
            0.5,
            0.08,
            (
                "projected point outside initial FOV\n"
                f"({x:.1f}, {y:.1f})"
            ),
            ha="center",
            va="center",
            fontsize=7,
            color="white",
            bbox={
                "facecolor":
                    "black",
                "alpha":
                    0.6,
                "edgecolor":
                    "none",
                "pad":
                    2,
            },
            transform=ax.transAxes,
        )

    if inside_mask is not None:

        status = (
            "on mask"
            if inside_mask
            else "off mask"
        )

        ax.text(
            0.02,
            0.02,
            (
                f"rot-map: ({x:.1f}, {y:.1f})\n"
                f"{status}"
            ),
            ha="left",
            va="bottom",
            fontsize=6.7,
            color="white",
            bbox={
                "facecolor":
                    "black",
                "alpha":
                    0.55,
                "edgecolor":
                    "none",
                "pad":
                    2,
            },
            transform=ax.transAxes,
        )



# ============================================================
# CSV: direct one-shot camera actions
# ============================================================

def export_direct_actions_csv(
    records,
):
    """
    Save one row per retained TEST object.

    The key columns are:

        dx_direct_px
        dy_direct_px

    These are the ONE-SHOT local action that points the INITIAL camera toward
    the reconstructed location of foveation 102.

    They are explicitly NOT:
        sum(dx_px), sum(dy_px)

    To recover the equivalent local target pixel:

        fx = 64 + dx_direct_px
        fy = 64 - dy_direct_px

    If the camera code accepts angular rotations directly, use:

        dpan_direct_rad
        dtilt_direct_rad
    """

    rows = []

    for rec in records:

        x_ref = (
            float(
                rec["endpoint"][0]
            )
            if rec[
                "endpoint"
            ] is not None
            else np.nan
        )

        y_ref = (
            float(
                rec["endpoint"][1]
            )
            if rec[
                "endpoint"
            ] is not None
            else np.nan
        )

        inside_sensor = bool(
            np.isfinite(
                x_ref
            )
            and np.isfinite(
                y_ref
            )
            and 0.0 <= x_ref < W_SENSOR
            and 0.0 <= y_ref < H_SENSOR
        )

        rows.append(
            {
                "object_class":
                    rec[
                        "object_class"
                    ],

                "object_id":
                    rec[
                        "object_id"
                    ],

                "view_id":
                    rec[
                        "view_id"
                    ],

                "foveation":
                    FIRST_TEST_FOVEATION,

                "frame_index":
                    FIRST_TEST_FRAME,

                # Position of the desired TEST foveation
                # expressed in the INITIAL image plane.
                "x_ref_px":
                    x_ref,

                "y_ref_px":
                    y_ref,

                # Equivalent direct local target.
                "fx_direct_px":
                    rec[
                        "fx_direct_px"
                    ],

                "fy_direct_px":
                    rec[
                        "fy_direct_px"
                    ],

                # Main requested one-shot action.
                "dx_direct_px":
                    rec[
                        "dx_direct_px"
                    ],

                "dy_direct_px":
                    rec[
                        "dy_direct_px"
                    ],

                # Same direct command in camera angular units.
                "dpan_direct_rad":
                    rec[
                        "dpan_direct_rad"
                    ],

                "dtilt_direct_rad":
                    rec[
                        "dtilt_direct_rad"
                    ],

                "dpan_direct_deg":
                    rec[
                        "dpan_direct_deg"
                    ],

                "dtilt_direct_deg":
                    rec[
                        "dtilt_direct_deg"
                    ],

                "inside_initial_sensor":
                    inside_sensor,

                "inside_initial_mask":
                    rec[
                        "inside_mask"
                    ],
            }
        )

    out_df = pd.DataFrame(
        rows
    )

    out_df.to_csv(
        OUTPUT_CSV,
        index=False,
        float_format="%.8f",
    )

    print()
    print(
        "=" * 80
    )
    print(
        "DIRECT-ACTION CSV"
    )
    print(
        "=" * 80
    )
    print(
        "Rows             :",
        len(
            out_df
        ),
    )
    print(
        "Main columns     : "
        "dx_direct_px, dy_direct_px"
    )
    print(
        "Camera angles    : "
        "dpan_direct_rad, dtilt_direct_rad"
    )
    print(
        "Output           :",
        OUTPUT_CSV,
    )

    if len(
        out_df
    ):

        print()
        print(
            "First row:"
        )

        print(
            out_df[
                [
                    "object_id",
                    "view_id",
                    "dx_direct_px",
                    "dy_direct_px",
                    "dpan_direct_rad",
                    "dtilt_direct_rad",
                ]
            ]
            .head(
                1
            )
            .to_string(
                index=False
            )
        )

    print(
        "=" * 80
    )

    return out_df


# ============================================================
# PDF
# ============================================================

def export_pdf(
    records,
):

    n_objects = len(
        records
    )

    n_pages = math.ceil(
        n_objects
        / ROWS_PER_PAGE
    )

    print()
    print(
        "=" * 80
    )
    print(
        "EXPORTING PDF"
    )
    print(
        "=" * 80
    )
    print(
        "Mapping : local fixation pixels -> pan/tilt -> "
        "accumulated rotation -> initial image plane"
    )
    print(
        f"First TEST foveation : "
        f"{FIRST_TEST_FOVEATION}"
    )
    print(
        f"Actions used         : "
        f"0..{N_SACCADES_TO_TEST - 1}"
    )
    print(
        f"Objects              : "
        f"{n_objects}"
    )
    print(
        f"Pages                : "
        f"{n_pages}"
    )
    print(
        f"Output               : "
        f"{OUTPUT_PDF}"
    )
    print(
        "=" * 80
    )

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

            page_records = (
                records[
                    page_start:
                    page_end
                ]
            )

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
                    1.25,
                    1.05,
                    2.15,
                    2.0,
                    2.0,
                ],

                left=0.025,
                right=0.985,
                top=0.91,
                bottom=0.04,

                hspace=0.04,
                wspace=0.04,
            )

            fig.suptitle(
                (
                    "FOVEA-4K - first TEST foveation mapped by camera rotation"
                    f"    |    "
                    f"foveation {FIRST_TEST_FOVEATION}"
                    f"    |    "
                    f"{page_start + 1}-{page_end} of {n_objects}"
                    f"    |    "
                    f"page {page_idx + 1}/{n_pages}"
                ),
                fontsize=13.5,
                y=0.968,
            )

            fig.text(
                0.5,
                0.938,
                (
                    "Red + = pan/tilt rotation mapping onto initial image; "
                    "microsaccades/drift inside fixations are not available"
                ),
                ha="center",
                va="center",
                fontsize=8.8,
            )

            headers = [
                "Object class",
                "Object ID",
                "Initial mask\n+ rot-mapped foveation 102",
                "RGB foveation 102",
                "Event foveation 102",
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

            for row_i in range(
                ROWS_PER_PAGE
            ):

                grid_row = row_i + 1

                if row_i >= len(
                    page_records
                ):

                    for col_idx in range(5):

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
                    row_i
                ]

                ax = fig.add_subplot(
                    grid[
                        grid_row,
                        0,
                    ]
                )

                draw_text(
                    ax,
                    rec[
                        "object_class"
                    ],
                )

                ax = fig.add_subplot(
                    grid[
                        grid_row,
                        1,
                    ]
                )

                draw_text(
                    ax,
                    rec[
                        "object_id"
                    ],
                )

                ax = fig.add_subplot(
                    grid[
                        grid_row,
                        2,
                    ]
                )

                draw_mask_with_endpoint(
                    ax,
                    rec[
                        "mask_display"
                    ],
                    rec[
                        "endpoint"
                    ],
                    rec[
                        "inside_mask"
                    ],
                )

                ax = fig.add_subplot(
                    grid[
                        grid_row,
                        3,
                    ]
                )

                draw_image(
                    ax,
                    read_image(
                        rec[
                            "rgb_path"
                        ]
                    ),
                    "RGB foveation 102 missing",
                )

                ax = fig.add_subplot(
                    grid[
                        grid_row,
                        4,
                    ]
                )

                draw_image(
                    ax,
                    read_image(
                        rec[
                            "event_path"
                        ]
                    ),
                    "Event foveation 102 missing",
                )

            pdf.savefig(
                fig,
                dpi=DPI,
                bbox_inches="tight",
            )

            plt.close(
                fig
            )

            print(
                f"Page {page_idx + 1:03d}/{n_pages:03d} "
                f"| objects {page_start + 1}-{page_end}"
            )

    print()
    print(
        f"Saved:\n{OUTPUT_PDF}"
    )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    print()
    print(
        "=" * 80
    )
    print(
        "FOVEA-4K TEST FOVEATION ROTATION-MAPPING CHECK"
    )
    print(
        "=" * 80
    )
    print(
        f"Split       : {SPLIT_CSV}"
    )
    print(
        f"Metadata    : {METADATA_CSV}"
    )
    print(
        f"Dataset     : {DATASET_ROOT}"
    )
    print(
        f"Test frame  : {FIRST_TEST_FRAME}"
    )
    print(
        f"Test fov #  : {FIRST_TEST_FOVEATION}"
    )
    print(
        "Geometry    : pixel -> pan/tilt -> cumulative rotation -> initial plane"
    )
    print(
        f"PDF output  : {OUTPUT_PDF}"
    )
    print(
        f"CSV output  : {OUTPUT_CSV}"
    )
    print(
        "=" * 80
    )

    test_df = (
        load_test_objects()
    )

    records = (
        build_records(
            test_df
        )
    )

    export_direct_actions_csv(
        records
    )

    export_pdf(
        records
    )
