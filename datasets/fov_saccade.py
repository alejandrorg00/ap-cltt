# -*- coding: utf-8 -*-

import os

import numpy as np
import pandas as pd
from PIL import Image
import torch

from torch.utils.data import Dataset


class FOVEvent(Dataset):

    def __init__(
        self,
        data_root,
        split,
        transform,
        time_range=1,
        mode="ROI_event_foveation",
        n_total_frames=126,
        n_train_frames=101,
        n_test_frames=25,
        cache_per_object=True,
        max_train_pairs_per_object=None,
    ):
        self.data_root = data_root
        self.transform = transform
        self.time_range = time_range
        self.split = split
        self.mode = mode

        # -------------------------------------------------------
        # Configurable dataset parameters
        # -------------------------------------------------------

        self.n_total_frames = int(n_total_frames)
        self.n_train_frames = int(n_train_frames)
        self.n_test_frames = int(n_test_frames)

        self.cache_per_object = bool(
            cache_per_object
        )

        if max_train_pairs_per_object is None:
            self.max_train_pairs_per_object = None
        else:
            self.max_train_pairs_per_object = int(
                max_train_pairs_per_object
            )

            if self.max_train_pairs_per_object < 1:
                raise ValueError(
                    "max_train_pairs_per_object must be >= 1 or None"
                )

        if self.split not in {
            "train",
            "test",
        }:
            raise ValueError(
                "split must be 'train' or 'test'"
            )

        if self.n_total_frames < 1:
            raise ValueError(
                "n_total_frames must be >= 1"
            )

        if self.n_train_frames < 1:
            raise ValueError(
                "n_train_frames must be >= 1"
            )

        if self.n_test_frames < 1:
            raise ValueError(
                "n_test_frames must be >= 1"
            )

        if self.n_train_frames > self.n_total_frames:
            raise ValueError(
                "n_train_frames cannot exceed n_total_frames"
            )

        if self.n_test_frames > self.n_total_frames:
            raise ValueError(
                "n_test_frames cannot exceed n_total_frames"
            )

        # Test always corresponds to the LAST n_test_frames
        # of the full sequence.
        #
        # Default:
        # 126 total, 25 test -> test frames 101..125
        self.test_start_frame = (
            self.n_total_frames
            - self.n_test_frames
        )

        # Avoid train/test overlap.
        if (
            self.n_train_frames
            > self.test_start_frame
        ):
            raise ValueError(
                "Train/test overlap: "
                "n_train_frames must be <= "
                "n_total_frames - n_test_frames. "
                f"Got n_train_frames={self.n_train_frames}, "
                f"test_start_frame={self.test_start_frame}."
            )

        # -------------------------------------------------------
        # Metadata
        # -------------------------------------------------------

        dataset = pd.read_csv(
            os.path.join(
                data_root,
                "metadata.csv",
            )
        )

        if "status" in dataset.columns:
            dataset = dataset[
                dataset["status"]
                .astype(str)
                .str.lower()
                == "ok"
            ].reset_index(drop=True)

        required_metadata = {
            "object_category",
            "object_id",
            "view_id",
        }

        missing_metadata = (
            required_metadata
            - set(dataset.columns)
        )

        if missing_metadata:
            raise ValueError(
                "metadata.csv is missing columns: "
                f"{sorted(missing_metadata)}"
            )

        self.categories = list(
            pd.unique(
                dataset["object_category"]
            )
        )

        self.o_categories = list(
            dataset[
                "object_category"
            ].astype(str)
        )

        self.objects = list(
            dataset[
                "object_id"
            ].astype(str)
        )

        self.views = list(
            dataset[
                "view_id"
            ].astype(str)
        )

        self.cat_map = {
            c: k
            for k, c in enumerate(
                sorted(self.categories)
            )
        }

        self.inv_cat_map = {
            k: c
            for c, k
            in self.cat_map.items()
        }

        self.obj_map = {
            o: k
            for k, o
            in enumerate(self.objects)
        }

        self.inv_obj_map = {
            k: o
            for o, k
            in self.obj_map.items()
        }

        self.n_classes = len(
            self.cat_map
        )

        self.classes = [
            self.n_classes
        ]

        # -------------------------------------------------------
        # FOVEA split
        # -------------------------------------------------------

        if self.split == "train":

            if self.time_range == 0:

                # Single-frame / duplicated-view mode.
                self.n_views_per_obj = (
                    self.n_train_frames
                )

            else:

                # Consecutive temporal pairs.
                #
                # Example:
                # 101 train frames produce:
                #
                # 0 -> 1
                # 1 -> 2
                # ...
                # 99 -> 100
                #
                # = 100 pairs
                full_train_pairs = (
                    self.n_train_frames
                    - 1
                )

                if full_train_pairs < 1:
                    raise ValueError(
                        "n_train_frames must be >= 2 "
                        "when time_range != 0"
                    )

                if (
                    self.max_train_pairs_per_object
                    is None
                ):

                    self.n_views_per_obj = (
                        full_train_pairs
                    )

                else:

                    # Training cap.
                    #
                    # Example:
                    # max_train_pairs_per_object=20
                    #
                    # uses:
                    # 0->1 ... 19->20
                    self.n_views_per_obj = min(
                        self.max_train_pairs_per_object,
                        full_train_pairs,
                    )

        else:

            # Training cap NEVER affects test.
            self.n_views_per_obj = (
                self.n_test_frames
            )

        # -------------------------------------------------------
        # ROI directory
        # -------------------------------------------------------

        self.mode_map = {

            "ROI_event_crops":
                os.path.join(
                    "EVENTS",
                    "crops",
                ),

            "ROI_event_foveation":
                os.path.join(
                    "EVENTS",
                    "fov_events",
                ),

            "ROI_lum_crops":
                os.path.join(
                    "LUM",
                    "crops",
                ),

            "ROI_lum_fovblack":
                os.path.join(
                    "LUM",
                    "fov_black",
                ),

            "ROI_lum_fovblur":
                os.path.join(
                    "LUM",
                    "fov_blur",
                ),

            "ROI_rgb_crops":
                os.path.join(
                    "RGB",
                    "crops",
                ),

            "ROI_rgb_fovblack":
                os.path.join(
                    "RGB",
                    "fov_black",
                ),

            "ROI_rgb_fovblur":
                os.path.join(
                    "RGB",
                    "fov_blur",
                ),
        }

        if self.mode not in self.mode_map:
            raise ValueError(
                f"Unknown mode: {self.mode}"
            )

        # -------------------------------------------------------
        # Simple caches
        # -------------------------------------------------------

        # Frame cache stores FILE PATHS, not image pixels.
        self._frames_cache = {}

        # Saccade cache stores the parsed DataFrame.
        self._saccades_cache = {}

        print(
            f"[{self.split}] "
            f"Dataset length {len(self.objects) * self.n_views_per_obj} | "
            f"objects {len(self.objects)} | "
            f"samples/object {self.n_views_per_obj} | "
            f"train frames {self.n_train_frames} | "
            f"test frames {self.n_test_frames} | "
            f"max train pairs "
            f"{self.max_train_pairs_per_object}"
        )

    def __len__(self):

        return (
            len(self.objects)
            * self.n_views_per_obj
        )

    # ==========================================================
    # Loading
    # ==========================================================

    def get_obj_dir(
        self,
        id_obj,
    ):

        return os.path.join(
            self.data_root,
            self.objects[id_obj],
            self.views[id_obj],
        )

    def get_frames(
        self,
        id_obj,
    ):

        key = (
            id_obj,
            self.mode,
        )

        # -------------------------------------------------------
        # Return cached paths
        # -------------------------------------------------------

        if (
            self.cache_per_object
            and key in self._frames_cache
        ):
            return self._frames_cache[key]

        # -------------------------------------------------------
        # Read paths
        # -------------------------------------------------------

        folder = os.path.join(
            self.get_obj_dir(id_obj),
            self.mode_map[self.mode],
        )

        frames = sorted(
            os.path.join(
                folder,
                f,
            )
            for f in os.listdir(folder)
            if f.lower().endswith(
                (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".bmp",
                    ".tif",
                    ".tiff",
                )
            )
        )

        if (
            len(frames)
            != self.n_total_frames
        ):
            raise ValueError(
                f"{self.objects[id_obj]} has "
                f"{len(frames)} frames, expected "
                f"{self.n_total_frames}"
            )

        # -------------------------------------------------------
        # Cache paths if requested
        # -------------------------------------------------------

        if self.cache_per_object:
            self._frames_cache[key] = (
                frames
            )

        return frames

    def get_saccades(
        self,
        id_obj,
    ):

        # -------------------------------------------------------
        # Return cached DataFrame
        # -------------------------------------------------------

        if (
            self.cache_per_object
            and id_obj
            in self._saccades_cache
        ):
            return (
                self._saccades_cache[id_obj]
            )

        # -------------------------------------------------------
        # Read saccades_dxdy.dat
        # -------------------------------------------------------

        path = os.path.join(
            self.get_obj_dir(id_obj),
            "saccades_dxdy.dat",
        )

        df = pd.read_csv(
            path,
            sep=r"\s+",
        )

        required = {
            "t_us",
            "fx_px",
            "fy_px",
            "dx_px",
            "dy_px",
        }

        if not required.issubset(
            df.columns
        ):
            raise ValueError(
                f"{path} must contain "
                f"{sorted(required)}"
            )

        # IMPORTANT:
        # Zero-displacement actions are NOT removed.
        #
        # [0, 0] is still a valid action and must retain
        # its temporal alignment with the images.

        if (
            len(df)
            != self.n_total_frames
        ):
            raise ValueError(
                f"{self.objects[id_obj]} has "
                f"{len(df)} saccades, expected "
                f"{self.n_total_frames}"
            )

        df = df.reset_index(
            drop=True
        )

        # -------------------------------------------------------
        # Cache DataFrame if requested
        # -------------------------------------------------------

        if self.cache_per_object:
            self._saccades_cache[id_obj] = (
                df
            )

        return df

    def get_image(
        self,
        id_obj,
        id_frame,
    ):

        path = self.get_frames(
            id_obj
        )[id_frame]

        with Image.open(path) as img:
            return img.copy()

    def get_action(
        self,
        id_obj,
        id_frame,
    ):

        saccades = self.get_saccades(
            id_obj
        )

        # Keep the current convention of this repository:
        #
        # action = [dx_px, dy_px]
        #
        # saccades_dxdy.dat already stores the displacement.
        return torch.tensor(
            [
                float(
                    saccades.iloc[
                        id_frame
                    ]["dx_px"]
                ),
                float(
                    saccades.iloc[
                        id_frame
                    ]["dy_px"]
                ),
            ],
            dtype=torch.float32,
        )

    # ==========================================================
    # Dataset
    # ==========================================================

    def __getitem__(
        self,
        idx,
    ):

        id_obj = (
            idx
            // self.n_views_per_obj
        )

        id_frame = (
            idx
            % self.n_views_per_obj
        )

        category = (
            self.o_categories[id_obj]
        )

        # ------------------------------------------------------
        # Test
        #
        # Always the LAST n_test_frames of the sequence.
        #
        # Default:
        # total = 126
        # test  = 25
        #
        # frames 101..125
        # ------------------------------------------------------

        if self.split == "test":

            id_frame = (
                self.test_start_frame
                + id_frame
            )

            img = self.get_image(
                id_obj,
                id_frame,
            )

            return (
                self.transform(img),
                self.cat_map[category],
                id_obj,
            )

        # ------------------------------------------------------
        # Train
        # ------------------------------------------------------

        img = self.get_image(
            id_obj,
            id_frame,
        )

        if self.time_range == 0:

            return (
                (
                    self.transform(img),
                    self.transform(
                        img.copy()
                    ),
                    np.zeros((2,)),
                ),
                self.cat_map[category],
                id_obj,
            )

        # ------------------------------------------------------
        # Consecutive temporal pair:
        #
        # t -> t+1
        # ------------------------------------------------------

        new_id_frame = (
            id_frame + 1
        )

        img2 = self.get_image(
            id_obj,
            new_id_frame,
        )

        # Action associated with transition t -> t+1.
        action = self.get_action(
            id_obj,
            id_frame,
        )

        return (
            (
                self.transform(img),
                self.transform(img2),
                action,
            ),
            self.cat_map[category],
            id_obj,
        )