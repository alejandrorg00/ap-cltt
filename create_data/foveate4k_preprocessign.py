# -*- coding: utf-8 -*-

from pathlib import Path
import os
import shutil
import stat
import time
import zipfile


# ============================================================
# Configuration
# ============================================================

DATA_ROOT = Path(r"E:\FOVEA-4K\sweep_00000")

DELETE_RETRIES = 10
DELETE_WAIT_SECONDS = 1.0


# ============================================================
# Folder deletion
# ============================================================

def remove_folder(folder):
    """
    Robustly remove a folder on Windows.

    Retries temporary PermissionError / WinError 5 and removes
    read-only attributes if necessary.
    """

    folder = Path(folder)

    if not folder.exists():
        return

    def handle_remove_error(func, path, exc_info):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except Exception:
            raise

    for attempt in range(1, DELETE_RETRIES + 1):

        try:
            shutil.rmtree(
                folder,
                onerror=handle_remove_error,
            )
            return

        except PermissionError:

            if attempt == DELETE_RETRIES:
                raise

            print(
                f"      delete blocked, retry "
                f"{attempt}/{DELETE_RETRIES}..."
            )

            time.sleep(DELETE_WAIT_SECONDS)


# ============================================================
# ZIP verification
# ============================================================

def get_folder_files(folder):

    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
    )


def verify_zip(zip_path, source_files=None):
    """
    Check that the ZIP is readable.

    If source_files is supplied, also verify that the archive
    contains exactly the same relative filenames.
    """

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:

            # CRC integrity check
            bad_file = zf.testzip()

            if bad_file is not None:
                raise RuntimeError(
                    f"Corrupt file inside ZIP:\n"
                    f"{zip_path}\n"
                    f"{bad_file}"
                )

            zip_names = sorted(
                name
                for name in zf.namelist()
                if not name.endswith("/")
            )

    except zipfile.BadZipFile as exc:
        raise RuntimeError(
            f"Invalid ZIP:\n{zip_path}"
        ) from exc

    if source_files is not None:

        source_root = source_files[0].parent if source_files else None

        # Relative names are calculated outside if necessary.
        return zip_names

    return zip_names


# ============================================================
# ZIP + remove
# ============================================================

def zip_and_remove(folder):

    folder = Path(folder)

    if not folder.is_dir():
        return

    zip_path = folder.with_suffix(".zip")

    source_files = get_folder_files(folder)

    source_names = sorted(
        path.relative_to(folder).as_posix()
        for path in source_files
    )

    # --------------------------------------------------------
    # Case 1:
    # ZIP already exists from a previous interrupted run
    # --------------------------------------------------------

    if zip_path.is_file():

        print(
            f"    existing {zip_path.name}, verifying..."
        )

        zip_names = verify_zip(zip_path)

        if zip_names != source_names:

            raise RuntimeError(
                "\nExisting ZIP does not match its source folder.\n"
                f"Folder: {folder}\n"
                f"ZIP:    {zip_path}\n"
                f"Folder files: {len(source_names)}\n"
                f"ZIP files:    {len(zip_names)}\n"
                "\nNothing was deleted."
            )

        remove_folder(folder)

        print(
            f"    {folder.name}/ removed "
            f"(existing {zip_path.name} verified, "
            f"{len(zip_names)} files)"
        )

        return

    # --------------------------------------------------------
    # Case 2:
    # Normal ZIP creation
    # --------------------------------------------------------

    if not source_files:

        raise RuntimeError(
            f"Source folder is empty:\n{folder}"
        )

    temp_zip = zip_path.with_suffix(
        zip_path.suffix + ".tmp"
    )

    # Remove stale temporary ZIP from an interrupted run
    if temp_zip.exists():
        temp_zip.unlink()

    try:

        with zipfile.ZipFile(
            temp_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=1,
            allowZip64=True,
        ) as zf:

            for file_path in source_files:

                zf.write(
                    file_path,
                    arcname=file_path.relative_to(folder),
                )

        # ----------------------------------------------------
        # Verify temporary archive
        # ----------------------------------------------------

        zip_names = verify_zip(temp_zip)

        if zip_names != source_names:

            raise RuntimeError(
                "\nZIP verification failed.\n"
                f"Folder: {folder}\n"
                f"Temporary ZIP: {temp_zip}\n"
                f"Folder files: {len(source_names)}\n"
                f"ZIP files:    {len(zip_names)}\n"
                "\nOriginal folder was NOT deleted."
            )

        # ----------------------------------------------------
        # Finalize ZIP atomically
        # ----------------------------------------------------

        temp_zip.replace(zip_path)

        # ----------------------------------------------------
        # Delete source only after successful verification
        # ----------------------------------------------------

        remove_folder(folder)

        print(
            f"    {folder.name}/ -> {zip_path.name} "
            f"({len(source_names)} files)"
        )

    except Exception:

        # Never delete source on failure.
        # Remove only incomplete temp archive.
        if temp_zip.exists():
            try:
                temp_zip.unlink()
            except Exception:
                pass

        raise


# ============================================================
# View processing
# ============================================================

def process_view(view_dir):

    print(f"  View: {view_dir.name}")

    # --------------------------------------------------------
    # Remove obsolete saccades.dat
    # --------------------------------------------------------

    old_saccades = view_dir / "saccades.dat"

    if old_saccades.is_file():

        old_saccades.unlink()

        print(
            "    removed saccades.dat"
        )

    # Keep this file
    final_saccades = (
        view_dir
        / "saccades_dxdy.dat"
    )

    if not final_saccades.is_file():

        print(
            "    WARNING: saccades_dxdy.dat not found"
        )

    # --------------------------------------------------------
    # tmp -> masks
    # --------------------------------------------------------

    tmp_dir = view_dir / "tmp"
    masks_dir = view_dir / "masks"
    masks_zip = view_dir / "masks.zip"

    if tmp_dir.is_dir():

        if masks_dir.exists():

            raise RuntimeError(
                "\nBoth tmp/ and masks/ exist:\n"
                f"{view_dir}\n"
                "Resolve manually before continuing."
            )

        # If masks.zip already exists but tmp remains,
        # treat tmp as the source folder to verify against it.
        if masks_zip.exists():

            tmp_files = get_folder_files(tmp_dir)

            tmp_names = sorted(
                p.relative_to(tmp_dir).as_posix()
                for p in tmp_files
            )

            zip_names = verify_zip(masks_zip)

            if zip_names != tmp_names:

                raise RuntimeError(
                    "\nExisting masks.zip does not match tmp/.\n"
                    f"{view_dir}\n"
                    "Nothing was deleted."
                )

            remove_folder(tmp_dir)

            print(
                "    tmp/ removed "
                "(existing masks.zip verified)"
            )

        else:

            tmp_dir.rename(masks_dir)

            print(
                "    tmp/ -> masks/"
            )

    # Compress masks if needed
    zip_and_remove(masks_dir)

    # --------------------------------------------------------
    # Modalities
    # --------------------------------------------------------

    for modality in [
        "RGB",
        "LUM",
        "EVENTS",
    ]:

        modality_dir = (
            view_dir
            / modality
        )

        if not modality_dir.is_dir():
            continue

        folders = sorted(
            path
            for path in modality_dir.iterdir()
            if path.is_dir()
        )

        for folder in folders:
            zip_and_remove(folder)


# ============================================================
# Object processing
# ============================================================

def process_object(
    object_dir,
    index,
    total,
):

    print(
        f"\n[{index}/{total}] "
        f"{object_dir.name}"
    )

    view_dirs = sorted(
        path
        for path in object_dir.iterdir()
        if (
            path.is_dir()
            and path.name.startswith("rot_")
        )
    )

    if not view_dirs:

        print(
            "  WARNING: no rot_* views found"
        )
        return

    for view_dir in view_dirs:
        process_view(view_dir)


# ============================================================
# Main
# ============================================================

def main():

    if not DATA_ROOT.is_dir():

        raise FileNotFoundError(
            f"Dataset root not found:\n"
            f"{DATA_ROOT}"
        )

    object_dirs = sorted(
        path
        for path in DATA_ROOT.glob("obj_*")
        if path.is_dir()
    )

    print(
        f"Dataset: {DATA_ROOT}"
    )

    print(
        f"Objects found: {len(object_dirs)}"
    )

    for index, object_dir in enumerate(
        object_dirs,
        start=1,
    ):

        try:

            process_object(
                object_dir,
                index,
                len(object_dirs),
            )

        except Exception as exc:

            print()
            print("=" * 80)
            print(
                f"ERROR processing "
                f"{object_dir.name}"
            )
            print(exc)
            print("=" * 80)

            raise

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()