# FOVEA-4K Dataset

<p align="left">
  <img src="fovea4k_dataset.svg" alt="FOVEA-4K dataset" width="900">
</p>

The **FOVEA-4K** dataset is generated using the active vision simulator available in the following repository:

[Git repository](GIT_REPO_URL)

The simulator reproduces the complete data-generation pipeline, including object rendering, event generation, foveation, attention, and active camera movements.

## Downloading the dataset

A pre-generated version of FOVEA-4K is available on Hugging Face:

[FOVEA-4K on Hugging Face](https://huggingface.co/datasets/alejandrorg00/FOVEA-4K)

The dataset can be downloaded separately by **data modality**, allowing users to retrieve only the data required for their experiments, such as RGB, luminance, or event-based foveations.

## Dataset extraction

Image data are distributed as compressed archives to reduce storage and download overhead.

After downloading the required modality, extract the corresponding archives so that the image folders are placed inside each object directory.

The expected structure is:

```text
FOVEA-4K/
└── sweep_00000/
    ├── obj_00001/
    │   └── rot_el+030.0_az+315.0/
    │       ├── RGB/
    │       ├── LUM/
    │       └── EVENTS/
    ├── obj_00002/
    │   └── ...
    └── ...
```

## Train/test split

FOVEA-4K uses a fixed **object-level 70/30 train/test split** in [`object_split.csv`](object_split.csv). The split is defined before dataset trimming and retained after removing objects with insufficient event activity.

| | Objects | Train | Test |
|---|---:|---:|---:|
| **Before trimming** | 4,000 | 2,799 (69.975%) | 1,201 (30.025%) |
| **After trimming** | 3,416 | 2,391 (69.994%) | 1,025 (30.006%) |

A total of **584 objects** are removed during trimming. The global split proportion remains effectively unchanged:

- Train proportion change: **+0.019 percentage points**
- Test proportion change: **−0.019 percentage points**

### Class-level split stability

The table below reports the ten classes with the largest change in train/test proportion after trimming.

| Class | Before train/test | After train/test | Removed | Δ train |
|---|---:|---:|---:|---:|
| orange | 68.18 / 31.82% | 72.22 / 27.78% | 4 | +4.04 pp |
| marker | 72.22 / 27.78% | 68.75 / 31.25% | 2 | −3.47 pp |
| saw | 72.22 / 27.78% | 68.75 / 31.25% | 2 | −3.47 pp |
| pc_mouse | 66.67 / 33.33% | 70.00 / 30.00% | 5 | +3.33 pp |
| tv | 71.43 / 28.57% | 68.42 / 31.58% | 2 | −3.01 pp |
| dolphin | 69.57 / 30.43% | 66.67 / 33.33% | 8 | −2.90 pp |
| closet | 66.67 / 33.33% | 69.23 / 30.77% | 2 | +2.56 pp |
| banana | 68.97 / 31.03% | 71.43 / 28.57% | 8 | +2.46 pp |
| pear | 72.22 / 27.78% | 70.00 / 30.00% | 8 | −2.22 pp |
| bread | 71.05 / 28.95% | 68.97 / 31.03% | 9 | −2.09 pp |

Despite trimming, the train/test proportions remain close to the original object-level split both globally and across individual semantic classes.

## Citation
## Citation

If you use **FOVEA-4K** in published work, please cite:

```bibtex
@misc{rodriguezgarcia_fovea4k_2026,
  title  = {FOVEA-4K: Foveated Object Vision with Event-based Attention},
  author = {Rodriguez-Garcia, Alejandro and Gosh, Anindya and Aubret, Arthur and Ramaswamy, Srikanth and D'Angelo, Giulia},
  year   = {2026},
  doi    = {TBA},
  url    = {https://huggingface.co/datasets/alejandrorg00/FOVEA-4K}
}
```