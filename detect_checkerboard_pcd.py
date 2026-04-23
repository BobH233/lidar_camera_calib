#!/usr/bin/env python3
"""Review PCD files, detect checkerboard candidates, and persist keep/reject decisions."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sklearn.cluster import DBSCAN
from matplotlib.widgets import Button


# DEFAULT_INPUT_DIR = Path("processed_pcd")
DEFAULT_INPUT_DIR = Path("pcds")
DEFAULT_STATE_FILE = Path("checkerboard_review_state.json")
SUPPORTED_SUFFIXES = {".pcd"}


@dataclass
class PcdData:
    xyz: np.ndarray
    intensity: np.ndarray | None
    removed_invalid_points: int = 0
    removed_z_filtered_points: int = 0


@dataclass
class CandidateCluster:
    label: int
    points: np.ndarray
    center: np.ndarray
    basis: np.ndarray
    dims: np.ndarray
    width: float
    height: float
    thickness: float
    score: float


@dataclass
class PlaneFit:
    normal: np.ndarray
    offset: float
    inlier_mask: np.ndarray
    distances: np.ndarray


@dataclass
class DetectionResult:
    found: bool
    message: str
    cluster_count: int
    cluster_label: int | None = None
    cluster_points: int | None = None
    width: float | None = None
    height: float | None = None
    thickness: float | None = None
    score: float | None = None
    plane_inliers: int | None = None
    extent_points: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Review checkerboard detections across PCD files with persistent keep/reject decisions."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing PCD files.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_FILE,
        help="JSON file used to persist review decisions and resume progress.",
    )
    parser.add_argument(
        "--square-size-mm",
        type=float,
        default=160.0,
        help="Checkerboard square size in millimeters.",
    )
    parser.add_argument(
        "--squares-x",
        type=int,
        default=9,
        help="Number of checkerboard squares across the width.",
    )
    parser.add_argument(
        "--squares-y",
        type=int,
        default=7,
        help="Number of checkerboard squares across the height.",
    )
    parser.add_argument(
        "--cluster-eps",
        type=float,
        default=0.08,
        help="DBSCAN radius in meters for point clustering.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=8,
        help="DBSCAN minimum samples per dense neighborhood.",
    )
    parser.add_argument(
        "--min-cluster-points",
        type=int,
        default=300,
        help="Ignore clusters smaller than this many points.",
    )
    parser.add_argument(
        "--plane-threshold",
        type=float,
        default=0.05,
        help="Maximum point-to-plane distance in meters for plane inliers.",
    )
    parser.add_argument(
        "--max-thickness",
        type=float,
        default=0.35,
        help="Maximum allowed cluster thickness in meters.",
    )
    parser.add_argument(
        "--min-z",
        type=float,
        default=None,
        help="Optional minimum LiDAR z value in meters to keep before clustering.",
    )
    parser.add_argument(
        "--max-z",
        type=float,
        default=None,
        help="Optional maximum LiDAR z value in meters to keep before clustering.",
    )
    parser.add_argument(
        "--intensity-weight",
        type=float,
        default=0.0,
        help=(
            "How strongly intensity similarity influences clustering. "
            "0 disables intensity-aware clustering."
        ),
    )
    parser.add_argument(
        "--intensity-scale",
        type=float,
        default=None,
        help=(
            "Typical intensity difference treated as one intensity unit for clustering. "
            "Defaults to an automatic robust estimate from the cloud."
        ),
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5000,
        help="Maximum points to show from the full cloud for display performance.",
    )
    parser.add_argument(
        "--extent-trim-percentile",
        type=float,
        default=0.0,
        help=(
            "Trim this percentile from each side when estimating checkerboard width/height "
            "from plane inliers to reduce sparse attached outliers."
        ),
    )
    parser.add_argument(
        "--planar-cluster-eps",
        type=float,
        default=0.08,
        help=(
            "2D DBSCAN radius in meters on plane inliers before estimating checkerboard extent. "
            "Used to keep the main planar component and reject detached attached points."
        ),
    )
    parser.add_argument(
        "--planar-min-samples",
        type=int,
        default=20,
        help="DBSCAN minimum samples for planar connected-component filtering.",
    )
    parser.add_argument(
        "--extent-margin-ratio",
        type=float,
        default=0.08,
        help=(
            "Allow this relative margin beyond the expected checkerboard width/height "
            "when selecting the densest planar extent window."
        ),
    )
    parser.add_argument(
        "--start-at",
        type=str,
        default=None,
        help="Optional PCD file name to start reviewing from.",
    )
    return parser.parse_args()


def list_pcd_files(input_dir: Path) -> list[Path]:
    files = sorted(
        path.resolve()
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        raise FileNotFoundError(f"No PCD files found in {input_dir}")
    return files


def load_binary_pcd(
    path: Path,
    min_z: float | None = None,
    max_z: float | None = None,
) -> PcdData:
    with path.open("rb") as f:
        header: dict[str, list[str]] = {}
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Unexpected EOF while reading PCD header: {path}")
            line = raw_line.decode("ascii", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            header[parts[0]] = parts[1:]
            if parts[0] == "DATA":
                break

        if header.get("DATA", [""])[0].lower() != "binary":
            raise ValueError(f"Only binary PCD files are supported: {path}")

        fields = header["FIELDS"]
        count = int(header["POINTS"][0])
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(count, len(fields))

    xyz = data[:, :3]
    intensity = None
    if "intensity" in fields:
        intensity = data[:, fields.index("intensity")]

    valid_mask = np.isfinite(xyz).all(axis=1)
    removed_invalid_points = int((~valid_mask).sum())
    xyz = xyz[valid_mask]
    if intensity is not None:
        intensity = intensity[valid_mask]

    z_filtered_points = 0
    if min_z is not None or max_z is not None:
        z_mask = np.ones(len(xyz), dtype=bool)
        if min_z is not None:
            z_mask &= xyz[:, 2] >= min_z
        if max_z is not None:
            z_mask &= xyz[:, 2] <= max_z
        z_filtered_points = int((~z_mask).sum())
        xyz = xyz[z_mask]
        if intensity is not None:
            intensity = intensity[z_mask]

    return PcdData(
        xyz=xyz,
        intensity=intensity,
        removed_invalid_points=removed_invalid_points,
        removed_z_filtered_points=z_filtered_points,
    )


def principal_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    centered = points - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vh.T
    dims = projected.max(axis=0) - projected.min(axis=0)
    return center, vh, dims


def estimate_intensity_scale(intensity: np.ndarray) -> float:
    q10, q90 = np.percentile(intensity, [10.0, 90.0])
    scale = float(q90 - q10)
    if scale <= 1e-8:
        scale = float(np.std(intensity))
    if scale <= 1e-8:
        scale = 1.0
    return scale


def build_clustering_features(
    xyz: np.ndarray,
    intensity: np.ndarray | None,
    eps: float,
    intensity_weight: float,
    intensity_scale: float | None,
) -> np.ndarray:
    if intensity is None or intensity_weight <= 0.0:
        return xyz

    scale = intensity_scale
    if scale is None:
        scale = estimate_intensity_scale(intensity)
    elif scale <= 0.0:
        raise ValueError("--intensity-scale must be positive.")

    normalized_intensity = ((intensity - np.median(intensity)) / scale).reshape(-1, 1)
    intensity_feature = normalized_intensity * (eps * intensity_weight)
    return np.hstack([xyz, intensity_feature])


def find_candidate_clusters(
    xyz: np.ndarray,
    intensity: np.ndarray | None,
    board_width: float,
    board_height: float,
    eps: float,
    min_samples: int,
    min_cluster_points: int,
    max_thickness: float,
    intensity_weight: float,
    intensity_scale: float | None,
) -> list[CandidateCluster]:
    features = build_clustering_features(
        xyz=xyz,
        intensity=intensity,
        eps=eps,
        intensity_weight=intensity_weight,
        intensity_scale=intensity_scale,
    )
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(features)
    expected = np.array(sorted([board_width, board_height], reverse=True))
    candidates: list[CandidateCluster] = []

    for label in sorted(set(labels)):
        if label < 0:
            continue
        points = xyz[labels == label]
        if len(points) < min_cluster_points:
            continue

        center, basis, dims = principal_axes(points)
        dims_sorted = np.sort(dims)[::-1]
        width, height, thickness = dims_sorted
        if thickness > max_thickness:
            continue

        size_error = np.abs(np.array([width, height]) - expected)
        score = float(size_error.sum() + thickness * 2.0)
        candidates.append(
            CandidateCluster(
                label=int(label),
                points=points,
                center=center,
                basis=basis,
                dims=dims,
                width=float(width),
                height=float(height),
                thickness=float(thickness),
                score=score,
            )
        )

    candidates.sort(key=lambda item: item.score)
    return candidates


def fit_plane_ransac(
    points: np.ndarray,
    threshold: float,
    iterations: int = 800,
    seed: int = 7,
) -> PlaneFit:
    rng = np.random.default_rng(seed)
    best_mask: np.ndarray | None = None
    best_count = -1

    if len(points) < 3:
        raise ValueError("Need at least 3 points to fit a plane.")

    for _ in range(iterations):
        sample = points[rng.choice(len(points), size=3, replace=False)]
        v1 = sample[1] - sample[0]
        v2 = sample[2] - sample[0]
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal = normal / norm
        offset = -float(np.dot(normal, sample[0]))
        distances = np.abs(points @ normal + offset)
        mask = distances <= threshold
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask

    if best_mask is None:
        raise RuntimeError("RANSAC failed to find a plane.")

    inliers = points[best_mask]
    center = inliers.mean(axis=0)
    centered = inliers - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)
    offset = -float(np.dot(normal, center))
    distances = np.abs(points @ normal + offset)
    return PlaneFit(
        normal=normal,
        offset=offset,
        inlier_mask=distances <= threshold,
        distances=distances,
    )


def plane_basis_from_normal(normal: np.ndarray) -> np.ndarray:
    normal = normal / np.linalg.norm(normal)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, normal))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    axis0 = np.cross(normal, reference)
    axis0 = axis0 / np.linalg.norm(axis0)
    axis1 = np.cross(normal, axis0)
    axis1 = axis1 / np.linalg.norm(axis1)
    return np.vstack([axis0, axis1, normal])


def estimate_planar_extent_in_basis(
    points: np.ndarray,
    center: np.ndarray,
    plane_axes: np.ndarray,
    trim_percentile: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    projected = (points - center) @ plane_axes.T
    trim = float(np.clip(trim_percentile, 0.0, 49.0))
    if trim > 0.0:
        mins = np.percentile(projected, trim, axis=0)
        maxs = np.percentile(projected, 100.0 - trim, axis=0)
    else:
        mins = projected.min(axis=0)
        maxs = projected.max(axis=0)
    corners_2d = np.array(
        [
            [mins[0], mins[1]],
            [maxs[0], mins[1]],
            [maxs[0], maxs[1]],
            [mins[0], maxs[1]],
        ]
    )
    patch = center + corners_2d @ plane_axes
    extents = maxs - mins
    width, height = np.sort(extents)[::-1]
    return patch, center, plane_axes, float(width), float(height)


def estimate_planar_extent(
    points: np.ndarray,
    trim_percentile: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    center, basis, _ = principal_axes(points)
    return estimate_planar_extent_in_basis(
        points,
        center=center,
        plane_axes=basis[:2],
        trim_percentile=trim_percentile,
    )


def select_main_planar_component(
    points: np.ndarray,
    eps: float,
    min_samples: int,
) -> np.ndarray:
    if len(points) == 0:
        return points
    if len(points) < min_samples:
        return points

    center, basis, _ = principal_axes(points)
    projected = (points - center) @ basis[:2].T
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(projected)

    valid_labels = [label for label in set(labels) if label >= 0]
    if not valid_labels:
        return points

    best_label = max(valid_labels, key=lambda label: int(np.sum(labels == label)))
    component = points[labels == best_label]
    return component if len(component) >= 4 else points


def densest_interval_mask(values: np.ndarray, window_length: float) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(0, dtype=bool)
    if window_length <= 0.0:
        return np.ones(len(values), dtype=bool)

    order = np.argsort(values)
    sorted_values = values[order]
    best_left = 0
    best_right = 0
    left = 0
    for right in range(len(sorted_values)):
        while sorted_values[right] - sorted_values[left] > window_length:
            left += 1
        if right - left > best_right - best_left:
            best_left = left
            best_right = right

    lo = sorted_values[best_left]
    hi = lo + window_length
    return (values >= lo) & (values <= hi)


def densest_interval(values: np.ndarray, window_length: float) -> tuple[np.ndarray, float, float]:
    if len(values) == 0:
        return np.zeros(0, dtype=bool), 0.0, 0.0
    if window_length <= 0.0:
        lo = float(np.min(values))
        hi = float(np.max(values))
        return np.ones(len(values), dtype=bool), lo, hi

    order = np.argsort(values)
    sorted_values = values[order]
    best_left = 0
    best_right = 0
    left = 0
    for right in range(len(sorted_values)):
        while sorted_values[right] - sorted_values[left] > window_length:
            left += 1
        if right - left > best_right - best_left:
            best_left = left
            best_right = right

    lo = float(sorted_values[best_left])
    hi = lo + window_length
    mask = (values >= lo) & (values <= hi)
    return mask, lo, hi


def select_expected_extent_points(
    points: np.ndarray,
    normal: np.ndarray,
    expected_width: float,
    expected_height: float,
    margin_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(points) < 4:
        center = points.mean(axis=0) if len(points) else np.zeros(3, dtype=float)
        expected_dims = np.sort(np.array([expected_width, expected_height], dtype=float))[::-1]
        return points, center, plane_basis_from_normal(normal)[:2], expected_dims

    center = points.mean(axis=0)
    base_basis = plane_basis_from_normal(normal)
    projected = (points - center) @ base_basis[:2].T
    expected_dims = np.sort(np.array([expected_width, expected_height], dtype=float))[::-1]
    margin_scale = max(0.0, 1.0 + margin_ratio)
    best_mask = np.ones(len(points), dtype=bool)
    best_count = -1
    best_area = float("inf")
    best_axes = base_basis[:2]
    best_rotation = np.eye(2, dtype=float)
    best_dims = expected_dims.copy()

    for dims in (expected_dims, expected_dims[::-1]):
        for theta in np.linspace(0.0, np.pi / 2.0, num=91):
            c = float(np.cos(theta))
            s = float(np.sin(theta))
            rotation = np.array([[c, -s], [s, c]])
            rotated = projected @ rotation
            mask = np.ones(len(points), dtype=bool)
            interval_centers: list[float] = []
            for axis, dim in enumerate(dims):
                window = dim * margin_scale
                axis_mask, lo, hi = densest_interval(rotated[:, axis], window)
                mask &= axis_mask
                interval_centers.append((lo + hi) * 0.5)

            count = int(mask.sum())
            if count == 0:
                continue

            spans = rotated[mask].max(axis=0) - rotated[mask].min(axis=0)
            area = float(spans[0] * spans[1])
            if count > best_count or (count == best_count and area < best_area):
                best_count = count
                best_area = area
                best_mask = mask
                best_axes = rotation.T @ base_basis[:2]
                best_rotation = rotation
                best_dims = dims.copy()

    selected = points[best_mask]
    if len(selected) < max(50, int(0.4 * len(points))):
        return points, center, best_axes, expected_dims

    selected_projected = projected[best_mask] @ best_rotation
    q_low = np.percentile(selected_projected, 10.0, axis=0)
    q_high = np.percentile(selected_projected, 90.0, axis=0)
    board_center_2d = (q_low + q_high) * 0.5
    board_center = center + board_center_2d @ best_axes
    return selected, board_center, best_axes, best_dims


def make_expected_patch(
    center: np.ndarray,
    plane_axes: np.ndarray,
    dims: np.ndarray,
) -> np.ndarray:
    half = dims / 2.0
    corners_2d = np.array(
        [
            [-half[0], -half[1]],
            [half[0], -half[1]],
            [half[0], half[1]],
            [-half[0], half[1]],
        ]
    )
    return center + corners_2d @ plane_axes


def sample_points(points: np.ndarray, max_points: int, seed: int = 7) -> np.ndarray:
    if len(points) <= max_points:
        return points
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), size=max_points, replace=False)
    return points[idx]


def set_equal_axes(ax: plt.Axes, points: np.ndarray) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = (mins + maxs) / 2.0
    radius = float(np.max(maxs - mins) / 2.0)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def load_review_state(state_file: Path, files: list[Path]) -> dict:
    if state_file.is_file():
        with state_file.open("r", encoding="utf-8") as fp:
            state = json.load(fp)
    else:
        state = {}

    state.setdefault("version", 1)
    state.setdefault("files", [path.name for path in files])
    state.setdefault("decisions", {})
    state.setdefault("current_index", 0)
    state.setdefault("history", [])
    return state


def save_review_state(state_file: Path, state: dict) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    with state_file.open("w", encoding="utf-8") as fp:
        json.dump(state, fp, indent=2, ensure_ascii=False)


class CheckerboardReviewer:
    def __init__(self, args: argparse.Namespace, files: list[Path], state: dict) -> None:
        self.args = args
        self.files = files
        self.state = state
        self.state_file = args.state_file.expanduser().resolve()
        self.board_width = args.squares_x * args.square_size_mm / 1000.0
        self.board_height = args.squares_y * args.square_size_mm / 1000.0
        self.fig = plt.figure(figsize=(11, 8))
        self.fig.subplots_adjust(bottom=0.14)
        self.ax = self.fig.add_subplot(111, projection="3d")
        manager = getattr(self.fig.canvas, "manager", None)
        if manager is not None and hasattr(manager, "key_press_handler_id"):
            # Disable matplotlib's default single-key shortcuts so review keys like
            # "k" and "r" do not also toggle axis scaling or other toolbar actions.
            self.fig.canvas.mpl_disconnect(manager.key_press_handler_id)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.buttons = self.setup_buttons()
        self.current_index = self.resolve_start_index()
        self.redraw()

    def setup_buttons(self) -> dict[str, Button]:
        button_specs = [
            ("keep", [0.08, 0.03, 0.10, 0.05], "Keep"),
            ("reject", [0.20, 0.03, 0.10, 0.05], "Reject"),
            ("undo", [0.32, 0.03, 0.10, 0.05], "Undo"),
            ("prev", [0.49, 0.03, 0.10, 0.05], "Prev"),
            ("next", [0.61, 0.03, 0.10, 0.05], "Next"),
            ("next_unreviewed", [0.73, 0.03, 0.14, 0.05], "Next Unrev"),
            ("quit", [0.89, 0.03, 0.07, 0.05], "Quit"),
        ]
        buttons: dict[str, Button] = {}
        for action, rect, label in button_specs:
            ax_button = self.fig.add_axes(rect)
            button = Button(ax_button, label)
            button.on_clicked(lambda _event, action=action: self.handle_action(action))
            buttons[action] = button
        return buttons

    def resolve_start_index(self) -> int:
        if self.args.start_at is not None:
            names = [path.name for path in self.files]
            if self.args.start_at in names:
                return names.index(self.args.start_at)
        saved_index = int(self.state.get("current_index", 0))
        decisions = self.state.get("decisions", {})
        for index in range(saved_index, len(self.files)):
            if self.files[index].name not in decisions:
                return index
        return min(saved_index, len(self.files) - 1)

    def detect(self, pcd_file: Path) -> tuple[PcdData, DetectionResult, CandidateCluster | None, PlaneFit | None]:
        pcd = load_binary_pcd(
            pcd_file,
            min_z=self.args.min_z,
            max_z=self.args.max_z,
        )
        candidates = find_candidate_clusters(
            pcd.xyz,
            pcd.intensity,
            board_width=self.board_width,
            board_height=self.board_height,
            eps=self.args.cluster_eps,
            min_samples=self.args.min_samples,
            min_cluster_points=self.args.min_cluster_points,
            max_thickness=self.args.max_thickness,
            intensity_weight=self.args.intensity_weight,
            intensity_scale=self.args.intensity_scale,
        )
        if not candidates:
            result = DetectionResult(
                found=False,
                message="No checkerboard-like cluster found.",
                cluster_count=0,
            )
            return pcd, result, None, None

        best = candidates[0]
        plane = fit_plane_ransac(best.points, threshold=self.args.plane_threshold)
        inliers = best.points[plane.inlier_mask]
        extent_points = select_main_planar_component(
            inliers,
            eps=self.args.planar_cluster_eps,
            min_samples=self.args.planar_min_samples,
        )
        extent_points, extent_center, extent_axes, extent_dims = select_expected_extent_points(
            extent_points,
            normal=plane.normal,
            expected_width=self.board_width,
            expected_height=self.board_height,
            margin_ratio=self.args.extent_margin_ratio,
        )
        width, height = np.sort(extent_dims)[::-1]
        result = DetectionResult(
            found=True,
            message="Checkerboard candidate found.",
            cluster_count=len(candidates),
            cluster_label=best.label,
            cluster_points=len(best.points),
            width=width,
            height=height,
            thickness=best.thickness,
            score=best.score,
            plane_inliers=len(inliers),
            extent_points=len(extent_points),
        )
        return pcd, result, best, plane

    def redraw(self) -> None:
        self.current_index = max(0, min(self.current_index, len(self.files) - 1))
        pcd_file = self.files[self.current_index]
        pcd, result, best, plane = self.detect(pcd_file)
        self.ax.clear()

        display_points = sample_points(pcd.xyz, self.args.sample_size)
        self.ax.scatter(
            display_points[:, 0],
            display_points[:, 1],
            display_points[:, 2],
            s=1,
            c="#555555",
            alpha=0.35,
            label="Full cloud",
        )

        if best is not None and plane is not None:
            inliers = best.points[plane.inlier_mask]
            outliers = best.points[~plane.inlier_mask]
            extent_points = select_main_planar_component(
                inliers,
                eps=self.args.planar_cluster_eps,
                min_samples=self.args.planar_min_samples,
            )
            extent_points, extent_center, extent_axes, extent_dims = select_expected_extent_points(
                extent_points,
                normal=plane.normal,
                expected_width=self.board_width,
                expected_height=self.board_height,
                margin_ratio=self.args.extent_margin_ratio,
            )
            if len(outliers):
                self.ax.scatter(
                    outliers[:, 0],
                    outliers[:, 1],
                    outliers[:, 2],
                    s=4,
                    c="#f4d03f",
                    alpha=0.7,
                    label="Candidate cluster",
                )
            self.ax.scatter(
                inliers[:, 0],
                inliers[:, 1],
                inliers[:, 2],
                s=6,
                c="#00bfff",
                alpha=0.95,
                label="Plane inliers",
            )
            patch = make_expected_patch(extent_center, extent_axes, extent_dims)
            poly = Poly3DCollection(
                [patch], alpha=0.18, facecolor="#00bfff", edgecolor="#1f77b4"
            )
            self.ax.add_collection3d(poly)
            edges = np.vstack([patch, patch[0]])
            self.ax.plot(edges[:, 0], edges[:, 1], edges[:, 2], color="#1f77b4", linewidth=2.0)

        set_equal_axes(self.ax, pcd.xyz)
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.set_zlabel("Z (m)")

        name = pcd_file.name
        decision = self.state.get("decisions", {}).get(name, {}).get("decision", "unreviewed")
        keep_count = sum(
            1 for item in self.state.get("decisions", {}).values() if item.get("decision") == "keep"
        )
        reject_count = sum(
            1 for item in self.state.get("decisions", {}).values() if item.get("decision") == "reject"
        )

        summary = [
            f"{self.current_index + 1}/{len(self.files)}: {name}",
            f"Decision: {decision} | kept={keep_count} rejected={reject_count}",
            result.message,
        ]
        filter_parts: list[str] = []
        if self.args.min_z is not None:
            filter_parts.append(f"min_z={self.args.min_z:.3f}")
        if self.args.max_z is not None:
            filter_parts.append(f"max_z={self.args.max_z:.3f}")
        if filter_parts:
            summary.append(
                "Z filter: "
                + ", ".join(filter_parts)
                + f" | removed={pcd.removed_z_filtered_points}"
            )
        if result.found:
            summary.append(
                "Detected "
                f"{result.width:.3f} x {result.height:.3f} m, "
                f"thickness {result.thickness:.3f} m, "
                f"inliers {result.plane_inliers}/{result.cluster_points}, "
                f"extent pts {result.extent_points}"
            )
        summary.append(
            "Keys: k=keep, r=reject, u=undo, left/right=prev/next, n=next unreviewed, q=quit"
        )
        self.ax.set_title("\n".join(summary))
        self.ax.legend(loc="upper right")
        self.fig.canvas.draw_idle()

    def record_decision(self, decision: str) -> None:
        name = self.files[self.current_index].name
        _, result, _, _ = self.detect(self.files[self.current_index])
        self.state.setdefault("decisions", {})[name] = {
            "decision": decision,
            "detection": asdict(result),
        }
        self.state.setdefault("history", []).append(name)
        self.advance_to_next()
        save_review_state(self.state_file, self.state)

    def advance_to_next(self) -> None:
        for index in range(self.current_index + 1, len(self.files)):
            if self.files[index].name not in self.state.get("decisions", {}):
                self.current_index = index
                self.state["current_index"] = self.current_index
                self.redraw()
                return
        self.current_index = min(self.current_index + 1, len(self.files) - 1)
        self.state["current_index"] = self.current_index
        self.redraw()

    def move(self, delta: int) -> None:
        self.current_index = max(0, min(self.current_index + delta, len(self.files) - 1))
        self.state["current_index"] = self.current_index
        save_review_state(self.state_file, self.state)
        self.redraw()

    def jump_next_unreviewed(self) -> None:
        for index, path in enumerate(self.files):
            if path.name not in self.state.get("decisions", {}):
                self.current_index = index
                self.state["current_index"] = self.current_index
                save_review_state(self.state_file, self.state)
                self.redraw()
                return

    def undo(self) -> None:
        history = self.state.get("history", [])
        decisions = self.state.get("decisions", {})
        while history:
            name = history.pop()
            if name in decisions:
                decisions.pop(name, None)
                names = [path.name for path in self.files]
                if name in names:
                    self.current_index = names.index(name)
                self.state["current_index"] = self.current_index
                save_review_state(self.state_file, self.state)
                self.redraw()
                return

    def handle_action(self, action: str) -> None:
        if action == "keep":
            self.record_decision("keep")
        elif action == "reject":
            self.record_decision("reject")
        elif action == "undo":
            self.undo()
        elif action == "next":
            self.move(1)
        elif action == "prev":
            self.move(-1)
        elif action == "next_unreviewed":
            self.jump_next_unreviewed()
        elif action == "quit":
            plt.close(self.fig)

    def on_key(self, event) -> None:
        key = (event.key or "").lower()
        if key == "k":
            self.handle_action("keep")
        elif key == "r":
            self.handle_action("reject")
        elif key == "u":
            self.handle_action("undo")
        elif key == "right":
            self.handle_action("next")
        elif key == "left":
            self.handle_action("prev")
        elif key == "n":
            self.handle_action("next_unreviewed")
        elif key == "q":
            self.handle_action("quit")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    files = list_pcd_files(input_dir)
    state_file = args.state_file.expanduser().resolve()
    state = load_review_state(state_file, files)

    print(f"Reviewing {len(files)} PCD files from {input_dir}")
    print(f"State file: {state_file}")
    print("Keyboard shortcuts:")
    print("  k = keep current frame")
    print("  r = reject current frame")
    print("  u = undo last saved decision")
    print("  left/right = previous/next frame")
    print("  n = jump to next unreviewed frame")
    print("  q = quit")
    print("Close the window or press q when finished. Progress is saved automatically.")

    CheckerboardReviewer(args, files, state)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
