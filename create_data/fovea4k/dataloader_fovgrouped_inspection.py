# -*- coding: utf-8 -*-

import os
import sys

# Add repository root to Python path
REPO_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
    )
)

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import matplotlib.pyplot as plt

import torch
from torchvision.transforms import ToTensor

from datasets.fov_saccade import FOVEvent
from datasets.fov_grouped import FOVGrouped


# ============================================================
# Helpers
# ============================================================

def to_numpy_img(img):

    if torch.is_tensor(img):

        img = img.detach().cpu().numpy()

        if img.ndim == 3:
            img = np.transpose(
                img,
                (1, 2, 0),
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

    H, W = img.shape[:2]

    cx = W // 2
    cy = H // 2

    dx = float(action[0])
    dy = float(action[1])

    # Cartesian -> image coordinates
    target_x = cx + dx
    target_y = cy - dy

    ax.imshow(
        img,
        cmap="gray"
        if img.ndim == 2
        else None,
    )

    # Saccade vector
    ax.annotate(
        "",
        xy=(target_x, target_y),
        xytext=(cx, cy),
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
        s=30,
        facecolor="white",
        edgecolor="black",
        linewidth=0.8,
        zorder=5,
    )

    # Target
    ax.scatter(
        target_x,
        target_y,
        s=38,
        facecolor="#F2C14E",
        edgecolor="black",
        linewidth=0.6,
        zorder=5,
    )

    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)

    ax.axis("off")


def draw_cartesian_action(
    ax,
    action,
    limit=70,
):

    dx = float(action[0])
    dy = float(action[1])

    ax.annotate(
        "",
        xy=(dx, dy),
        xytext=(0, 0),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#18A999",
            linewidth=2.2,
            mutation_scale=15,
        ),
    )

    ax.scatter(
        0,
        0,
        s=25,
        facecolor="white",
        edgecolor="black",
        zorder=3,
    )

    ax.scatter(
        dx,
        dy,
        s=32,
        facecolor="#F2C14E",
        edgecolor="black",
        linewidth=0.6,
        zorder=3,
    )

    ax.axhline(
        0,
        color="0.8",
        linewidth=0.8,
    )

    ax.axvline(
        0,
        color="0.8",
        linewidth=0.8,
    )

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
        fontsize=8,
    )

    ax.set_ylabel(
        "dy",
        fontsize=8,
    )

    ax.tick_params(
        labelsize=7,
        length=2,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================
# Inspection
# ============================================================

def inspect_grouped_test(
    grouped,
    event,
    group_idx=0,
):

    # ========================================================
    # FOVGrouped sample
    # ========================================================

    (
        imgs,
        actions,
    ), label, id_obj = grouped[
        group_idx
    ]

    id_obj = int(id_obj)
    label = int(label)

    obj_idx, start_t = grouped.group_index[
        group_idx
    ]

    obj_idx = int(obj_idx)
    start_t = int(start_t)

    assert obj_idx == id_obj

    N = int(imgs.shape[0])

    object_name = grouped.objects[
        id_obj
    ]

    label_name = grouped.inv_cat_map[
        label
    ]

    # ========================================================
    # Structure
    # ========================================================

    print()
    print("=" * 80)
    print("FOVGrouped TEST")
    print("=" * 80)

    print(
        f"group_idx     = {group_idx}"
    )

    print(
        f"id_obj        = {id_obj}"
    )

    print(
        f"object        = {object_name}"
    )

    print(
        f"class         = {label_name}"
    )

    print(
        f"start_t       = {start_t}"
    )

    print(
        f"imgs shape    = {tuple(imgs.shape)}"
    )

    print(
        f"actions shape = {tuple(actions.shape)}"
    )

    print("=" * 80)
    print()

    # ========================================================
    # Basic checks
    # ========================================================

    assert N == grouped.group_n

    assert actions.shape == (
        N - 1,
        2,
    )

    if grouped.group_mode == "first":

        assert (
            start_t
            == grouped.n_train_frames
        )

    # ========================================================
    # Compare actions against FOVEvent
    # ========================================================

    print("ACTION CHECK")
    print("-" * 80)

    for i in range(N - 1):

        t = start_t + i

        action_grouped = (
            actions[i]
            .detach()
            .cpu()
        )

        action_event = (
            event.get_action(
                id_obj,
                t,
            )
            .detach()
            .cpu()
        )

        same = torch.allclose(
            action_grouped,
            action_event,
            atol=1e-6,
            rtol=0.0,
        )

        print(
            f"ROI[{t}] -> ROI[{t + 1}] | "
            f"grouped=("
            f"{float(action_grouped[0]):+6.1f}, "
            f"{float(action_grouped[1]):+6.1f}) | "
            f"FOVEvent=("
            f"{float(action_event[0]):+6.1f}, "
            f"{float(action_event[1]):+6.1f}) | "
            f"{'OK' if same else 'MISMATCH'}"
        )

        assert same

    print("-" * 80)
    print("ALL ACTIONS MATCH FOVEvent")
    print()

    # ========================================================
    # Plot
    # ========================================================

    max_action = max(
        64.0,
        float(
            torch.abs(actions)
            .max()
            .item()
        ),
    )

    limit = max_action * 1.15

    fig, axes = plt.subplots(
        2,
        N,
        figsize=(
            2.8 * N,
            5.4,
        ),
        squeeze=False,
        gridspec_kw={
            "height_ratios": [
                1.1,
                1.0,
            ],
        },
    )

    # ========================================================
    # Top row: ROI sequence
    # ========================================================

    for i in range(N):

        t = start_t + i

        img = to_numpy_img(
            imgs[i]
        )

        ax = axes[0, i]

        if i < N - 1:

            action = actions[i]

            dx = float(
                action[0]
            )

            dy = float(
                action[1]
            )

            draw_action_on_image(
                ax,
                img,
                action,
            )

            ax.set_title(
                f"ROI[{t}]\n"
                f"$\\Delta x$={dx:+.0f}, "
                f"$\\Delta y$={dy:+.0f}",
                fontsize=9,
                pad=5,
            )

        else:

            ax.imshow(
                img,
                cmap="gray"
                if img.ndim == 2
                else None,
            )

            ax.axis("off")

            ax.set_title(
                f"ROI[{t}]\nfinal",
                fontsize=9,
                pad=5,
            )

    # ========================================================
    # Bottom row: Cartesian actions
    # ========================================================

    for i in range(N):

        ax = axes[1, i]

        if i < N - 1:

            t = start_t + i

            draw_cartesian_action(
                ax,
                actions[i],
                limit=limit,
            )

            ax.set_title(
                f"action[{i}]\n"
                f"{t} → {t + 1}",
                fontsize=9,
                pad=5,
            )

        else:

            ax.axis("off")

            ax.text(
                0.5,
                0.5,
                f"{N} ROIs\n"
                f"{N - 1} actions",
                ha="center",
                va="center",
                fontsize=10,
                transform=ax.transAxes,
            )

    fig.suptitle(
        f"FOVGrouped test — "
        f"{object_name} | {label_name}",
        fontsize=12,
        y=0.995,
    )

    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    DATA_ROOT = (
        r"E:\datasets\fovDataset"
        r"\FOVEA-4K"
        r"\sweep_00000"
    )

    transform = ToTensor()

    # ========================================================
    # FOVEvent reference
    # ========================================================

    dataset_event = FOVEvent(
        data_root=DATA_ROOT,
        split="test",
        transform=transform,
        time_range=1,
        mode="ROI_rgb_fovblur",
    )

    # ========================================================
    # FOVGrouped
    # ========================================================

    dataset_grouped = FOVGrouped(
        data_root=DATA_ROOT,
        split="test",
        transform=transform,

        group_n=5,
        group_mode="first",
        group_stride=1,

        # IMPORTANT
        include_actions=True,

        time_range=1,
        mode="ROI_rgb_fovblur",
    )

    # ========================================================
    # Inspect
    # ========================================================

    GROUP_IDX = 0

    inspect_grouped_test(
        grouped=dataset_grouped,
        event=dataset_event,
        group_idx=GROUP_IDX,
    )