"""Keep public figure builds out of archived releases."""

from pathlib import Path


def checked_output(root: Path, requested: Path) -> Path:
    root = root.resolve()
    target = requested.resolve()
    if target.is_relative_to(root) and not target.is_relative_to(root / "figure-build"):
        raise ValueError("Choose an output below figure-build/ or outside the checkout, not an archive path.")
    return target


def checked_artifact(root: Path, requested: Path) -> Path:
    if requested.is_symlink():
        raise ValueError("Figure rebuild refuses to overwrite a symbolic link.")
    return checked_output(root, requested)


def render_print_tiff(pdf: Path, tiff: Path) -> None:
    """Rasterize the vector PDF at 600 dpi without optional Poppler TIFF support."""
    import subprocess
    from tempfile import TemporaryDirectory

    from PIL import Image

    with TemporaryDirectory(prefix="figure-print-") as directory:
        prefix = Path(directory) / "raster"
        subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", str(pdf), str(prefix)],
                       check=True, capture_output=True, text=True)
        with Image.open(prefix.with_suffix(".png")) as image:
            image.convert("RGB").save(tiff, format="TIFF", dpi=(600, 600), compression="tiff_lzw")
