from pathlib import Path
import pandas as pd

DATA_ROOT = Path(r"E:\datasets\fovDataset\FOVEA-4K\sweep_00000")

CX, CY = 64, 64

metadata = pd.read_csv(DATA_ROOT / "metadata.csv")

n_done = 0
n_missing = 0

for _, row in metadata.iterrows():

    obj_dir = DATA_ROOT / str(row["object_id"]) / str(row["view_id"])
    src = obj_dir / "saccades.dat"
    dst = obj_dir / "saccades_dxdy.dat"

    if not src.exists():
        print(f"Missing: {src}")
        n_missing += 1
        continue

    df = pd.read_csv(src, sep=r"\s+")

    # Remove unused preallocated rows [0, 0, 0].
    df = df[
        ~(
            (df["t_us"] == 0)
            & (df["dx_px"] == 0)
            & (df["dy_px"] == 0)
        )
    ].copy()

    # Raw absolute image coordinates.
    fx = df["dx_px"]
    fy = df["dy_px"]

    # Cartesian displacement from retinal centre.
    dx = fx - CX
    dy = CY - fy

    out = pd.DataFrame({
        "t_us": df["t_us"].astype(int),
        "fx_px": fx,
        "fy_px": fy,
        "dx_px": dx,
        "dy_px": dy,
    })

    out.to_csv(
        dst,
        sep=" ",
        index=False,
    )

    n_done += 1

print(f"Created: {n_done}")
print(f"Missing: {n_missing}")