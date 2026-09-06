# -*- coding: utf-8 -*-
"""Controlled supervised baseline for FOVEA-4K inter-object recognition.

Key correction versus the previous version
------------------------------------------
Training uses truly independent foveations:

    batch_size = 256 individual images

NOT:
    2 objects x 126 foveations = 252 highly correlated images

The dataset is built with FOVGrouped(group_n=1, group_mode="sliding"),
which exposes every foveation as its own sample while preserving the current
repository split logic.

Protocol
--------
- seed = 0
- split_mode = "objects" (inter-object)
- canonical object split from create_data/object_split.csv
- all 126 foveations available for both train and test objects
- one foveation = one supervised training sample
- no temporal pairs, no actions, no SSL heads
- ResNet18 + linear classifier trained end-to-end with cross-entropy
- AdamW, lr=5e-4, weight_decay=1e-6, constant LR
- no artificial augmentations
- final multi-foveation evaluation averages backbone features over
  sliding windows N={1,2,5,10,16,25}

Expected counts
---------------
Train images: 2391 * 126 = 301266
Test images : 1025 * 126 = 129150
Train batches at batch_size=256: 1177
Test batches  at batch_size=256: 505

Outputs
-------
results/inter_object/experiment_1/supervised_baseline/
    config.yaml
    metrics.csv
    multi_foveation_accuracy.csv
    summary.json
    models/
        epoch_50.pt
        epoch_100.pt

Run from repository root:
    python train_supervised_baseline.py

Optional:
    python train_supervised_baseline.py --data-root "C:/.../FOVEA-4K/sweep_00000"
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm


# -----------------------------------------------------------------------------
# Repository imports
# -----------------------------------------------------------------------------
REPO_ROOT = Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.fov_grouped import FOVGrouped  # noqa: E402
from misc import MODELS, get_dataset_kwargs, get_transform  # noqa: E402


# -----------------------------------------------------------------------------
# Fixed experimental protocol
# -----------------------------------------------------------------------------
SEED = 0
IMAGE_BATCH_SIZE = 256
N_LIST = (1, 2, 5, 10, 16, 25)

CONFIG_PATH = (
    REPO_ROOT
    / "config"
    / "fov"
    / "events_foveation_action_predictive.yaml"
)
OBJECT_SPLIT_FILE = REPO_ROOT / "create_data" / "object_split.csv"

OUTPUT_DIR = (
    REPO_ROOT
    / "results"
    / "inter_object"
    / "experiment_1"
    / "supervised_baseline"
)
MODEL_DIR = OUTPUT_DIR / "models"

NUM_WORKERS = 4
PIN_MEMORY = False

EPOCHS = 100
LR = 5e-4
WEIGHT_DECAY = 1e-6
SAVE_EPOCHS = {50, 100}


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override dataset.data_root from the YAML.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=WEIGHT_DECAY,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=IMAGE_BATCH_SIZE,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=NUM_WORKERS,
    )

    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def accuracy_from_counts(correct: int, total: int) -> float:
    if total == 0:
        return float("nan")

    return float(correct) / float(total)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class SupervisedClassifier(nn.Module):
    """ResNet backbone + linear category classifier."""

    def __init__(
        self,
        model_name: str,
        n_classes: int,
    ):
        super().__init__()

        backbone = MODELS[model_name]()

        if not hasattr(backbone, "fc"):
            raise RuntimeError(
                f"Expected ResNet-like backbone with .fc, got {type(backbone)}"
            )

        if not hasattr(backbone.fc, "in_features"):
            raise RuntimeError(
                "Backbone .fc does not expose in_features."
            )

        feature_dim = int(backbone.fc.in_features)
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.classifier = nn.Linear(
            feature_dim,
            n_classes,
        )
        self.feature_dim = feature_dim

    def encode(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.backbone(x)

    def classify_features(
        self,
        h: torch.Tensor,
    ) -> torch.Tensor:
        return self.classifier(h)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.classify_features(
            self.encode(x)
        )


# -----------------------------------------------------------------------------
# Configuration / datasets
# -----------------------------------------------------------------------------
def build_config(
    data_root_override: str | None,
):
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Config not found: {CONFIG_PATH}"
        )

    if not OBJECT_SPLIT_FILE.is_file():
        raise FileNotFoundError(
            f"Object split not found: {OBJECT_SPLIT_FILE}"
        )

    cfg = OmegaConf.load(CONFIG_PATH)
    OmegaConf.set_struct(cfg, False)

    if data_root_override is not None:
        cfg.dataset.data_root = str(
            Path(data_root_override)
        )

    # Hard-lock to the main inter-object protocol.
    cfg.dataset.split_mode = "objects"
    cfg.dataset.object_split_file = str(
        OBJECT_SPLIT_FILE
    )

    n_total = int(
        cfg.dataset.kwargs.n_total_frames
    )

    # Object identities are disjoint, so both train and test
    # can use their complete trajectories.
    cfg.dataset.kwargs.n_train_frames = n_total
    cfg.dataset.kwargs.n_test_frames = n_total
    cfg.dataset.kwargs.max_train_pairs_per_object = None

    return cfg


def build_datasets(cfg):
    # Use the evaluation transform for BOTH sides:
    # no artificial image augmentations.
    _, transform_eval = get_transform(
        cfg.transforms
    )

    dataset_kwargs = get_dataset_kwargs(
        cfg.dataset
    )

    n_total = int(
        cfg.dataset.kwargs.n_total_frames
    )

    # ------------------------------------------------------------------
    # Frame-level datasets:
    # group_n=1 + sliding exposes every foveation independently.
    # ------------------------------------------------------------------
    train_frames = FOVGrouped(
        data_root=cfg.dataset.data_root,
        fov_split="train",
        transform=transform_eval,
        group_n=1,
        group_mode="sliding",
        group_stride=1,
        include_actions=False,
        **dataset_kwargs,
    )

    test_frames = FOVGrouped(
        data_root=cfg.dataset.data_root,
        fov_split="test",
        transform=transform_eval,
        group_n=1,
        group_mode="sliding",
        group_stride=1,
        include_actions=False,
        **dataset_kwargs,
    )

    # ------------------------------------------------------------------
    # Full trajectories, used only for final N-foveation evaluation.
    # ------------------------------------------------------------------
    test_sequences = FOVGrouped(
        data_root=cfg.dataset.data_root,
        fov_split="test",
        transform=transform_eval,
        group_n=n_total,
        group_mode="first",
        group_stride=1,
        include_actions=False,
        **dataset_kwargs,
    )

    for ds_name, ds in (
        ("train_frames", train_frames),
        ("test_frames", test_frames),
        ("test_sequences", test_sequences),
    ):
        if ds.split_mode != "objects":
            raise RuntimeError(
                f"{ds_name} must use split_mode='objects', "
                f"got {ds.split_mode!r}"
            )

    if train_frames.available_frames != n_total:
        raise RuntimeError(
            "Expected all train foveations in object split: "
            f"{train_frames.available_frames} != {n_total}"
        )

    if test_frames.available_frames != n_total:
        raise RuntimeError(
            "Expected all test foveations in object split: "
            f"{test_frames.available_frames} != {n_total}"
        )

    # Critical sanity check: category integer IDs must be identical.
    if train_frames.cat_map != test_frames.cat_map:
        raise RuntimeError(
            "Train/test category mappings differ. "
            "Do not train until this is fixed."
        )

    if test_frames.cat_map != test_sequences.cat_map:
        raise RuntimeError(
            "Frame-level and grouped test category mappings differ."
        )

    expected_train = (
        len(train_frames.objects) * n_total
    )
    expected_test = (
        len(test_frames.objects) * n_total
    )

    if len(train_frames) != expected_train:
        raise RuntimeError(
            "Frame-level train dataset does not expose exactly "
            "one sample per foveation.\n"
            f"len(train_frames)={len(train_frames)} "
            f"but expected {expected_train}."
        )

    if len(test_frames) != expected_test:
        raise RuntimeError(
            "Frame-level test dataset does not expose exactly "
            "one sample per foveation.\n"
            f"len(test_frames)={len(test_frames)} "
            f"but expected {expected_test}."
        )

    return (
        train_frames,
        test_frames,
        test_sequences,
    )


# -----------------------------------------------------------------------------
# Batch helpers
# -----------------------------------------------------------------------------
def unpack_single_foveation_batch(
    imgs: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert [B,1,C,H,W] -> [B,C,H,W].

    Each item from FOVGrouped(group_n=1) is exactly one foveation.
    No object trajectory is flattened inside the optimizer step.
    """

    if imgs.ndim != 5:
        raise RuntimeError(
            "Expected imgs with shape [B,1,C,H,W], "
            f"got {tuple(imgs.shape)}"
        )

    if imgs.shape[1] != 1:
        raise RuntimeError(
            "Expected group_n=1, "
            f"got group dimension {imgs.shape[1]}"
        )

    imgs = imgs[:, 0]
    labels = torch.as_tensor(
        labels
    ).long().reshape(-1)

    if imgs.shape[0] != labels.shape[0]:
        raise RuntimeError(
            "Image/label batch mismatch: "
            f"{imgs.shape[0]} vs {labels.shape[0]}"
        )

    return imgs, labels


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
def train_one_epoch(
    model: SupervisedClassifier,
    loader: DataLoader,
    optimizer: AdamW,
    criterion: nn.Module,
    device: str,
    epoch: int,
) -> tuple[float, float]:

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(
        loader,
        desc=f"Train epoch {epoch}",
    )

    for imgs, labels, _obj_ids in pbar:
        imgs, labels = (
            unpack_single_foveation_batch(
                imgs,
                labels,
            )
        )

        imgs = imgs.to(
            device,
            non_blocking=True,
        )
        labels = labels.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(imgs)

        loss = criterion(
            logits,
            labels,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss at epoch {epoch}: "
                f"{loss.item()}"
            )

        loss.backward()
        optimizer.step()

        batch_n = labels.numel()

        running_loss += (
            float(loss.item()) * batch_n
        )

        correct += int(
            (
                logits.argmax(dim=1)
                == labels
            )
            .sum()
            .item()
        )

        total += batch_n

        pbar.set_postfix(
            loss=(
                f"{running_loss / max(total, 1):.4f}"
            ),
            acc=(
                f"{accuracy_from_counts(correct, total) * 100:.2f}%"
            ),
        )

    return (
        running_loss / total,
        accuracy_from_counts(
            correct,
            total,
        ),
    )


# -----------------------------------------------------------------------------
# Single-foveation evaluation
# -----------------------------------------------------------------------------
@torch.no_grad()
def evaluate_single_foveation(
    model: SupervisedClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    desc: str,
) -> tuple[float, float]:

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels, _obj_ids in tqdm(
        loader,
        desc=desc,
    ):
        imgs, labels = (
            unpack_single_foveation_batch(
                imgs,
                labels,
            )
        )

        imgs = imgs.to(
            device,
            non_blocking=True,
        )
        labels = labels.to(
            device,
            non_blocking=True,
        )

        logits = model(imgs)

        loss = criterion(
            logits,
            labels,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite test loss during {desc}: "
                f"{loss.item()}"
            )

        batch_n = labels.numel()

        running_loss += (
            float(loss.item()) * batch_n
        )

        correct += int(
            (
                logits.argmax(dim=1)
                == labels
            )
            .sum()
            .item()
        )

        total += batch_n

    return (
        running_loss / total,
        accuracy_from_counts(
            correct,
            total,
        ),
    )


# -----------------------------------------------------------------------------
# Multi-foveation evaluation
# -----------------------------------------------------------------------------
@torch.no_grad()
def evaluate_multifoveation(
    model: SupervisedClassifier,
    dataset: FOVGrouped,
    n_list: tuple[int, ...],
    device: str,
    num_workers: int,
) -> dict[int, float]:

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
    )

    correct = {
        n: 0
        for n in n_list
    }
    total = {
        n: 0
        for n in n_list
    }

    model.eval()

    for imgs, labels, _obj_ids in tqdm(
        loader,
        desc="Multi-foveation test",
    ):
        # [1,F,C,H,W]
        if imgs.ndim != 5:
            raise RuntimeError(
                f"Expected [1,F,C,H,W], got {tuple(imgs.shape)}"
            )

        imgs = imgs.to(
            device,
            non_blocking=True,
        )

        label = int(
            torch.as_tensor(labels)
            .reshape(-1)[0]
            .item()
        )

        _, f, c, h, w = imgs.shape

        features = model.encode(
            imgs.reshape(
                f,
                c,
                h,
                w,
            )
        )

        prefix = torch.cat(
            [
                torch.zeros(
                    1,
                    features.shape[1],
                    device=features.device,
                    dtype=features.dtype,
                ),
                features.cumsum(dim=0),
            ],
            dim=0,
        )

        for n in n_list:
            if n > f:
                raise ValueError(
                    f"N={n} > available foveations={f}"
                )

            sums = (
                prefix[n:]
                - prefix[:-n]
            )

            mean_features = (
                sums / float(n)
            )

            logits = (
                model.classify_features(
                    mean_features
                )
            )

            preds = logits.argmax(
                dim=1
            )

            correct[n] += int(
                (preds == label)
                .sum()
                .item()
            )

            total[n] += int(
                preds.numel()
            )

    return {
        n: accuracy_from_counts(
            correct[n],
            total[n],
        )
        for n in n_list
    }


# -----------------------------------------------------------------------------
# Checkpoints
# -----------------------------------------------------------------------------
def save_checkpoint(
    model: SupervisedClassifier,
    optimizer: AdamW,
    epoch: int,
    cfg,
) -> Path:

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        MODEL_DIR
        / f"epoch_{epoch}.pt"
    )

    torch.save(
        {
            "epoch": epoch,
            "seed": SEED,
            "protocol": "inter_object",
            "split_mode": "objects",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "feature_dim": model.feature_dim,
            "n_classes": (
                model.classifier.out_features
            ),
            "config": OmegaConf.to_container(
                cfg,
                resolve=True,
            ),
        },
        path,
    )

    return path


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    seed_everything(SEED)

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision(
            "high"
        )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    cfg = build_config(
        args.data_root
    )

    data_root = Path(
        str(cfg.dataset.data_root)
    )

    if not data_root.is_dir():
        raise FileNotFoundError(
            "Dataset root does not exist. "
            "Use --data-root to override it.\n"
            f"Resolved path: {data_root}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OmegaConf.save(
        cfg,
        OUTPUT_DIR / "config.yaml",
    )

    (
        train_dataset,
        test_dataset,
        test_sequences,
    ) = build_datasets(cfg)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=PIN_MEMORY,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=PIN_MEMORY,
    )

    n_classes = int(
        train_dataset.n_classes
    )

    n_total = int(
        cfg.dataset.kwargs.n_total_frames
    )

    print("=" * 88)
    print("CONTROLLED SUPERVISED BASELINE")
    print("=" * 88)
    print(
        "Protocol                 : "
        "inter_object / split_mode=objects"
    )
    print("Seed                     :", SEED)
    print("Device                   :", device)
    print(
        "Train objects            :",
        len(train_dataset.objects),
    )
    print(
        "Test objects             :",
        len(test_dataset.objects),
    )
    print(
        "Train foveations/object  :",
        train_dataset.available_frames,
    )
    print(
        "Test foveations/object   :",
        test_dataset.available_frames,
    )
    print(
        "Independent train images :",
        len(train_dataset),
    )
    print(
        "Independent test images  :",
        len(test_dataset),
    )
    print("Classes                  :", n_classes)
    print("Backbone                 :", cfg.model.name)
    print(
        "Objective                : "
        "supervised cross-entropy"
    )
    print(
        "Pairs/actions/SSL heads  : none"
    )
    print("LR                       :", args.lr)
    print(
        "Weight decay             :",
        args.weight_decay,
    )
    print(
        "Image batch size         :",
        args.batch_size,
    )
    print(
        "Train batches/epoch      :",
        len(train_loader),
    )
    print(
        "Test batches             :",
        len(test_loader),
    )
    print("Epochs                   :", args.epochs)
    print(
        "LR schedule              : constant"
    )
    print("Output                   :", OUTPUT_DIR)
    print("=" * 88)

    # Additional one-batch sanity check.
    sanity_imgs, sanity_labels, sanity_obj_ids = next(
        iter(train_loader)
    )
    sanity_imgs, sanity_labels = (
        unpack_single_foveation_batch(
            sanity_imgs,
            sanity_labels,
        )
    )

    print(
        "[sanity] image batch shape :",
        tuple(sanity_imgs.shape),
    )
    print(
        "[sanity] label batch shape :",
        tuple(sanity_labels.shape),
    )

    try:
        if torch.is_tensor(sanity_obj_ids):
            object_values = sanity_obj_ids.detach().cpu().reshape(-1).tolist()
        elif isinstance(sanity_obj_ids, (list, tuple)):
            object_values = list(sanity_obj_ids)
        else:
            object_values = [sanity_obj_ids]

        unique_objects = len({str(x) for x in object_values})

        print(
            "[sanity] unique objects in first batch :",
            unique_objects,
        )
    except Exception:
        print(
            "[sanity] unique objects in first batch : "
            "not available from obj_ids"
        )

    print(
        "[sanity] unique labels in first batch  :",
        int(
            torch.unique(
                sanity_labels
            ).numel()
        ),
    )

    model = SupervisedClassifier(
        model_name=str(
            cfg.model.name
        ),
        n_classes=n_classes,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    metrics_path = (
        OUTPUT_DIR
        / "metrics.csv"
    )

    fieldnames = [
        "epoch",
        "lr",
        "train_loss",
        "train_acc",
        "test_loss",
        "test_acc",
    ]

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for epoch in range(
            1,
            args.epochs + 1,
        ):
            train_loss, train_acc = (
                train_one_epoch(
                    model=model,
                    loader=train_loader,
                    optimizer=optimizer,
                    criterion=criterion,
                    device=device,
                    epoch=epoch,
                )
            )

            test_every = int(
                cfg.get(
                    "test_every",
                    10,
                )
            )

            do_test = (
                epoch == 1
                or epoch % test_every == 0
                or epoch == args.epochs
            )

            if do_test:
                test_loss, test_acc = (
                    evaluate_single_foveation(
                        model=model,
                        loader=test_loader,
                        criterion=criterion,
                        device=device,
                        desc=f"Test epoch {epoch}",
                    )
                )
            else:
                test_loss = float("nan")
                test_acc = float("nan")

            lr_now = float(
                optimizer.param_groups[0]["lr"]
            )

            writer.writerow(
                {
                    "epoch": epoch,
                    "lr": lr_now,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "test_loss": test_loss,
                    "test_acc": test_acc,
                }
            )
            handle.flush()

            print(
                f"[epoch {epoch:03d}] "
                f"train_loss={train_loss:.4f} | "
                f"train_acc={train_acc * 100:.2f}% | "
                f"test_loss={test_loss:.4f} | "
                f"test_acc={test_acc * 100:.2f}% | "
                f"lr={lr_now:.3e}"
            )

            if (
                epoch in SAVE_EPOCHS
                or epoch == args.epochs
            ):
                path = save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    cfg=cfg,
                )

                print(
                    "[checkpoint]",
                    path,
                )

    multi_acc = evaluate_multifoveation(
        model=model,
        dataset=test_sequences,
        n_list=N_LIST,
        device=device,
        num_workers=args.num_workers,
    )

    multi_path = (
        OUTPUT_DIR
        / "multi_foveation_accuracy.csv"
    )

    with multi_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "N",
                "test_acc",
            ],
        )

        writer.writeheader()

        for n in N_LIST:
            writer.writerow(
                {
                    "N": n,
                    "test_acc": multi_acc[n],
                }
            )

    summary = {
        "protocol": "inter_object",
        "split_mode": "objects",
        "seed": SEED,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lr_schedule": "constant",
        "image_batch_size": args.batch_size,
        "train_objects": len(
            train_dataset.objects
        ),
        "test_objects": len(
            test_dataset.objects
        ),
        "train_images": len(
            train_dataset
        ),
        "test_images": len(
            test_dataset
        ),
        "foveations_per_object": n_total,
        "n_classes": n_classes,
        "multi_foveation_accuracy": {
            str(n): multi_acc[n]
            for n in N_LIST
        },
    }

    with (
        OUTPUT_DIR
        / "summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            summary,
            handle,
            indent=2,
        )

    print(
        "\nFinal multi-foveation "
        "supervised accuracy:"
    )

    for n in N_LIST:
        print(
            f"  N={n:2d}: "
            f"{multi_acc[n] * 100:.2f}%"
        )

    print(
        "\nSaved to:",
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()
