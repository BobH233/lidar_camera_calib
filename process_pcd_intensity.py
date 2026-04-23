#!/usr/bin/env python3
"""Filter PCD files by intensity and write the results to a new directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


DEFAULT_INPUT_DIR = Path("pcds")
DEFAULT_OUTPUT_DIR = Path("processed_pcd")
DEFAULT_MIN_INTENSITY = 40.0
DEFAULT_MAX_INTENSITY = 120.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keep only points whose intensity falls within the requested range."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing input .pcd files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where filtered .pcd files will be written.",
    )
    parser.add_argument(
        "--min-intensity",
        type=float,
        default=DEFAULT_MIN_INTENSITY,
        help="Minimum intensity to keep, inclusive.",
    )
    parser.add_argument(
        "--max-intensity",
        type=float,
        default=DEFAULT_MAX_INTENSITY,
        help="Maximum intensity to keep, inclusive.",
    )
    return parser.parse_args()


def list_pcd_files(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pcd")


def load_binary_pcd(pcd_path: Path) -> tuple[list[str], np.ndarray]:
    raw = pcd_path.read_bytes()
    marker = b"DATA binary\n"
    header_end = raw.find(marker)
    if header_end == -1:
        raise ValueError(f"Unsupported PCD format in {pcd_path}: only binary PCD is supported.")

    header = raw[: header_end + len(marker)].decode("ascii")
    payload = raw[header_end + len(marker) :]
    lines = header.splitlines()

    fields: list[str] | None = None
    sizes: list[int] | None = None
    types: list[str] | None = None
    counts: list[int] | None = None
    points: int | None = None

    for line in lines:
        if line.startswith("FIELDS "):
            fields = line.split()[1:]
        elif line.startswith("SIZE "):
            sizes = [int(value) for value in line.split()[1:]]
        elif line.startswith("TYPE "):
            types = line.split()[1:]
        elif line.startswith("COUNT "):
            counts = [int(value) for value in line.split()[1:]]
        elif line.startswith("POINTS "):
            points = int(line.split()[1])

    if not all([fields, sizes, types, counts]) or points is None:
        raise ValueError(f"Incomplete PCD header in {pcd_path}.")
    if "intensity" not in fields:
        raise ValueError(f"PCD file {pcd_path} does not contain an intensity field.")

    dtype_fields: list[tuple[str, str | tuple[str, int]]] = []
    for name, size, type_code, count in zip(fields, sizes, types, counts):
        if type_code == "F" and size == 4:
            base_dtype = "<f4"
        elif type_code == "F" and size == 8:
            base_dtype = "<f8"
        elif type_code == "U" and size == 1:
            base_dtype = "u1"
        elif type_code == "U" and size == 2:
            base_dtype = "<u2"
        elif type_code == "U" and size == 4:
            base_dtype = "<u4"
        elif type_code == "I" and size == 1:
            base_dtype = "i1"
        elif type_code == "I" and size == 2:
            base_dtype = "<i2"
        elif type_code == "I" and size == 4:
            base_dtype = "<i4"
        else:
            raise ValueError(
                f"Unsupported field layout in {pcd_path}: name={name}, size={size}, type={type_code}, count={count}."
            )

        dtype_fields.append((name, base_dtype if count == 1 else (base_dtype, count)))

    dtype = np.dtype(dtype_fields)
    array = np.frombuffer(payload, dtype=dtype, count=points)
    if array.shape[0] != points:
        raise ValueError(f"Expected {points} points in {pcd_path}, found {array.shape[0]}.")

    return lines, array


def update_header(lines: list[str], kept_points: int) -> bytes:
    updated_lines: list[str] = []
    for line in lines:
        if line.startswith("WIDTH "):
            updated_lines.append("WIDTH 1")
        elif line.startswith("HEIGHT "):
            updated_lines.append(f"HEIGHT {kept_points}")
        elif line.startswith("POINTS "):
            updated_lines.append(f"POINTS {kept_points}")
        else:
            updated_lines.append(line)
    return ("\n".join(updated_lines) + "\n").encode("ascii")


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    input_dir = (script_dir / args.input_dir).resolve()
    output_dir = (script_dir / args.output_dir).resolve()

    if args.min_intensity > args.max_intensity:
        raise ValueError("--min-intensity must be less than or equal to --max-intensity.")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    pcd_files = list_pcd_files(input_dir)
    if not pcd_files:
        raise FileNotFoundError(f"No .pcd files found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    for pcd_path in pcd_files:
        header_lines, points = load_binary_pcd(pcd_path)
        intensity = np.asarray(points["intensity"], dtype=np.float64)
        mask = np.isfinite(intensity) & (intensity >= args.min_intensity) & (intensity <= args.max_intensity)
        filtered_points = points[mask].copy()

        output_path = output_dir / pcd_path.name
        output_path.write_bytes(update_header(header_lines, int(filtered_points.shape[0])) + filtered_points.tobytes())

        print(f"{pcd_path.name}: {points.shape[0]} -> {filtered_points.shape[0]}", flush=True)


if __name__ == "__main__":
    main()
