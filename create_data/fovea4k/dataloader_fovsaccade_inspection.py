# -*- coding: utf-8 -*-

from pathlib import Path
import sys

# create_data/fovea4k/<script>.py -> repository root
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor

from datasets.fov_saccade import FOVEvent


# ============================================================
# Helpers
# ============================================================

def collate_keep(batch):
    return batch


def to_numpy_img(img):

    if torch.is_tensor(img):

        img = img.detach().cpu().numpy()

        if img.ndim == 3:
            img = np.transpose(
                img,
                (1, 2, 0)
            )

        if img.shape[-1] == 1:
            img = img[..., 0]

    else:
        img = np.asarray(img)

    return img


def draw_action_on_image(
    ax,
    img,
    action,
):

    """
    Action convention:

        +dx = right
        -dx = left
        +dy = up
        -dy = down

    imshow convention:

        +x = right
        +y = down

    Therefore:

        image_dx = dx
        image_dy = -dy
    """

    H, W = img.shape[:2]

    cx = W // 2
    cy = H // 2

    dx = float(action[0])
    dy = float(action[1])

    target_x = cx + dx
    target_y = cy - dy

    # --------------------------------------------------------
    # Image
    # --------------------------------------------------------

    ax.imshow(
        img,
        cmap="gray"
        if img.ndim == 2
        else None,
    )

    # --------------------------------------------------------
    # Saccade vector
    # --------------------------------------------------------

    ax.annotate(
        "",
        xy=(
            target_x,
            target_y,
        ),
        xytext=(
            cx,
            cy,
        ),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#18A999",
            linewidth=2.4,
            mutation_scale=16,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=4,
    )

    # Retinal centre
    ax.scatter(
        cx,
        cy,
        s=34,
        facecolor="white",
        edgecolor="black",
        linewidth=0.8,
        zorder=5,
    )

    # Saccade target
    ax.scatter(
        target_x,
        target_y,
        s=40,
        facecolor="#F2C14E",
        edgecolor="black",
        linewidth=0.6,
        zorder=5,
    )

    ax.set_xlim(
        0,
        W,
    )

    ax.set_ylim(
        H,
        0,
    )

    ax.axis("off")

    return (
        cx,
        cy,
        target_x,
        target_y,
    )


def draw_cartesian_action(
    ax,
    action,
    limit=70,
):

    """
    Pure Cartesian representation:

        +dx = right
        +dy = up

    No sign inversion is applied here.
    """

    dx = float(action[0])
    dy = float(action[1])

    # --------------------------------------------------------
    # Cartesian axes
    # --------------------------------------------------------

    ax.axhline(
        0,
        color="0.78",
        linewidth=0.8,
        zorder=0,
    )

    ax.axvline(
        0,
        color="0.78",
        linewidth=0.8,
        zorder=0,
    )

    # --------------------------------------------------------
    # Action vector
    # --------------------------------------------------------

    ax.annotate(
        "",
        xy=(
            dx,
            dy,
        ),
        xytext=(
            0,
            0,
        ),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#18A999",
            linewidth=2.4,
            mutation_scale=16,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=3,
    )

    # Origin
    ax.scatter(
        0,
        0,
        s=32,
        facecolor="white",
        edgecolor="black",
        linewidth=0.8,
        zorder=4,
    )

    # Endpoint
    ax.scatter(
        dx,
        dy,
        s=40,
        facecolor="#F2C14E",
        edgecolor="black",
        linewidth=0.6,
        zorder=4,
    )

    # --------------------------------------------------------
    # Axes
    # --------------------------------------------------------

    ax.set_xlim(
        -limit,
        limit,
    )

    ax.set_ylim(
        -limit,
        limit,
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.set_xlabel(
        "dx",
        fontsize=9,
    )

    ax.set_ylabel(
        "dy",
        fontsize=9,
    )

    ax.tick_params(
        labelsize=8,
        length=2,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================
# FOVEvent inspection
# ============================================================

def inspect_fov_event(
    dataset,
    n_show=4,
):

    loader = DataLoader(
        dataset,
        batch_size=n_show,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_keep,
    )

    batch = next(
        iter(loader)
    )

    # --------------------------------------------------------
    # Common Cartesian scale
    # --------------------------------------------------------

    max_action = max(
        64.0,
        max(
            max(
                abs(float(sample[0][2][0])),
                abs(float(sample[0][2][1])),
            )
            for sample in batch
        ),
    )

    limit = max_action * 1.15

    # --------------------------------------------------------
    # Figure
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        n_show,
        3,
        figsize=(
            10,
            3.1 * n_show,
        ),
        squeeze=False,
    )

    for i, sample in enumerate(batch):

        (
            roi1,
            roi2,
            action,
        ), y, id_obj = sample

        img1 = to_numpy_img(
            roi1
        )

        img2 = to_numpy_img(
            roi2
        )

        dx = float(
            action[0]
        )

        dy = float(
            action[1]
        )

        object_name = (
            dataset.objects[
                int(id_obj)
            ]
        )

        label_name = (
            dataset.inv_cat_map[
                int(y)
            ]
        )

        # ====================================================
        # Console info
        # ====================================================

        print(
            f"[FOVEvent] "
            f"object={object_name} | "
            f"class={label_name} | "
            f"dx={dx:+.1f}, "
            f"dy={dy:+.1f}"
        )

        # ====================================================
        # 1. ROI1 + action
        # ====================================================

        ax = axes[i, 0]

        (
            cx,
            cy,
            target_x,
            target_y,
        ) = draw_action_on_image(
            ax,
            img1,
            action,
        )

        ax.set_title(
            f"{object_name} — {label_name}\n"
            f"$\\Delta x$={dx:+.1f}, "
            f"$\\Delta y$={dy:+.1f}",
            fontsize=10,
            pad=6,
        )

        # ====================================================
        # 2. ROI2
        # ====================================================

        ax = axes[i, 1]

        ax.imshow(
            img2,
            cmap="gray"
            if img2.ndim == 2
            else None,
        )

        ax.set_title(
            "Next foveation",
            fontsize=10,
            pad=6,
        )

        ax.axis("off")

        # ====================================================
        # 3. Cartesian action
        # ====================================================

        ax = axes[i, 2]

        draw_cartesian_action(
            ax,
            action,
            limit=limit,
        )

        ax.set_title(
            "Cartesian action\n"
            f"({dx:+.1f}, {dy:+.1f})",
            fontsize=10,
            pad=6,
        )

    # ========================================================
    # Figure title
    # ========================================================

    fig.suptitle(
        "FOVEvent action inspection",
        fontsize=12,
        y=0.995,
    )

    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # User configuration
    # ========================================================

    # Change ONLY this:
    #
    #   "objects" -> inter-object matched protocol
    #                train: 126 foveations from TRAIN objects
    #                test:  last 25 foveations from TEST objects
    #
    #   "fov"     -> intra-object protocol
    #                train: first 101 foveations
    #                test:  last 25 foveations
    #                same retained objects in both splits
    #
    SPLIT = "fov"

    DATA_ROOT = Path(
        r"C:\Users\c3055922\Documents\DATASETS\FOVEA-4K\sweep_00000"
    )

    MODE = "ROI_event_foveation"

    # FOVEvent pair inspection must use the training side because
    # __getitem__ returns (roi_t, roi_t+1, action_t) for train.
    FOV_SPLIT = "train"

    # ========================================================
    # Protocol configuration
    # ========================================================

    split_key = str(SPLIT).lower().strip()

    if split_key == "objects":

        SPLIT_MODE = "objects"

        OBJECT_SPLIT_FILE = (
            SCRIPT_DIR
            / "object_split.csv"
        )

        N_TOTAL_FRAMES = 126
        N_TRAIN_FRAMES = 126
        N_TEST_FRAMES = 25

        PROTOCOL_NAME = "inter-object matched"

    elif split_key == "fov":

        SPLIT_MODE = "foveations"

        # Not used for the intra-object protocol.
        OBJECT_SPLIT_FILE = None

        N_TOTAL_FRAMES = 126
        N_TRAIN_FRAMES = 101
        N_TEST_FRAMES = 25

        PROTOCOL_NAME = "intra-object"

    else:
        raise ValueError(
            "SPLIT must be either 'objects' or 'fov'. "
            f"Got: {SPLIT!r}"
        )

    transform = ToTensor()

    # ========================================================
    # FOVEvent
    # ========================================================

    dataset_event = FOVEvent(
        data_root=DATA_ROOT,
        fov_split=FOV_SPLIT,
        transform=transform,

        split_mode=SPLIT_MODE,
        object_split_file=OBJECT_SPLIT_FILE,

        time_range=1,
        mode=MODE,

        n_total_frames=N_TOTAL_FRAMES,
        n_train_frames=N_TRAIN_FRAMES,
        n_test_frames=N_TEST_FRAMES,

        cache_per_object=True,
        max_train_pairs_per_object=None,
    )

    print()
    print("=" * 80)
    print("INSPECTION CONFIGURATION")
    print("=" * 80)
    print(f"protocol          = {PROTOCOL_NAME}")
    print(f"SPLIT             = {SPLIT}")
    print(f"split_mode        = {SPLIT_MODE}")
    print(f"fov_split         = {FOV_SPLIT}")
    print(f"data_root         = {DATA_ROOT}")
    print(f"object_split_file = {OBJECT_SPLIT_FILE}")
    print(f"mode              = {MODE}")
    print(f"n_total_frames    = {N_TOTAL_FRAMES}")
    print(f"n_train_frames    = {N_TRAIN_FRAMES}")
    print(f"n_test_frames     = {N_TEST_FRAMES}")
    print(f"objects           = {len(dataset_event.objects)}")
    print(f"samples           = {len(dataset_event)}")
    print("=" * 80)
    print()

    inspect_fov_event(
        dataset=dataset_event,
        n_show=3,
    )
