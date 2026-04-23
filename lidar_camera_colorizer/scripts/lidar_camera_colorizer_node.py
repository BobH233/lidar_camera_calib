#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from collections import deque
from typing import List

import cv2
import numpy as np
import rospy
import yaml
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs import point_cloud2 as pc2
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header


_PF_TO_NP = {
    PointField.INT8: np.int8,
    PointField.UINT8: np.uint8,
    PointField.INT16: np.int16,
    PointField.UINT16: np.uint16,
    PointField.INT32: np.int32,
    PointField.UINT32: np.uint32,
    PointField.FLOAT32: np.float32,
    PointField.FLOAT64: np.float64,
}


def load_yaml(path: str) -> dict:
    with open(path, "r") as fp:
        return yaml.safe_load(fp)


def pointcloud2_to_structured_array(msg: PointCloud2) -> np.ndarray:
    dtype_fields = []
    offset = 0
    for field in sorted(msg.fields, key=lambda item: item.offset):
        if field.datatype not in _PF_TO_NP:
            raise ValueError("Unsupported PointField datatype: {}".format(field.datatype))
        if offset < field.offset:
            dtype_fields.append(("__pad{}".format(offset), np.uint8, field.offset - offset))
            offset = field.offset
        base_dtype = _PF_TO_NP[field.datatype]
        if field.count == 1:
            dtype_fields.append((field.name, base_dtype))
        else:
            dtype_fields.append((field.name, base_dtype, field.count))
        offset += np.dtype(base_dtype).itemsize * field.count

    if offset < msg.point_step:
        dtype_fields.append(("__pad{}".format(offset), np.uint8, msg.point_step - offset))

    dtype = np.dtype(dtype_fields)
    array = np.frombuffer(msg.data, dtype=dtype)
    expected_points = msg.width * msg.height
    if array.shape[0] != expected_points:
        array = array[:expected_points]
    return array


def extract_xyz(structured: np.ndarray) -> np.ndarray:
    if not all(name in structured.dtype.names for name in ("x", "y", "z")):
        raise ValueError("PointCloud2 is missing x/y/z fields.")
    xyz = np.column_stack((structured["x"], structured["y"], structured["z"])).astype(np.float32, copy=False)
    return xyz


def get_optional_field(structured: np.ndarray, name: str) -> np.ndarray | None:
    if name not in structured.dtype.names:
        return None
    return np.asarray(structured[name])


def pack_rgb_to_float32(bgr_colors: np.ndarray) -> np.ndarray:
    bgr_u32 = bgr_colors.astype(np.uint32)
    rgb_u32 = (bgr_u32[:, 2] << 16) | (bgr_u32[:, 1] << 8) | bgr_u32[:, 0]
    return rgb_u32.view(np.float32)


def make_cloud_header(source_header: Header, frame_id: str) -> Header:
    header = Header()
    header.stamp = source_header.stamp
    header.frame_id = frame_id if frame_id else source_header.frame_id
    return header


class LidarCameraColorizer(object):
    def __init__(self) -> None:
        self.bridge = CvBridge()

        camera_intrinsics_file = rospy.get_param("~camera_intrinsics_file")
        extrinsics_file = rospy.get_param("~extrinsics_file")
        image_topic = rospy.get_param("~image_topic", "/image_raw")
        pointcloud_topic = rospy.get_param("~pointcloud_topic", "/rslidar_points")
        colored_pointcloud_topic = rospy.get_param("~colored_pointcloud_topic", "/rslidar_colored")
        self.camera_frame = rospy.get_param("~camera_frame", "camera")
        self.output_frame = rospy.get_param("~output_frame", "")
        self.publish_points_in_camera_frame = bool(rospy.get_param("~publish_points_in_camera_frame", False))
        image_queue_size = int(rospy.get_param("~image_queue_size", 1))
        pointcloud_queue_size = int(rospy.get_param("~pointcloud_queue_size", 1))
        self.image_buffer_size = int(rospy.get_param("~image_buffer_size", 20))
        self.max_pair_time_diff = float(rospy.get_param("~max_pair_time_diff", 0.08))
        self.undistort_alpha = float(rospy.get_param("~undistort_alpha", 0.0))
        self.crop_to_valid_roi = bool(rospy.get_param("~crop_to_valid_roi", False))
        self.min_distance_m = float(rospy.get_param("~min_distance_m", 0.3))
        self.max_distance_m = float(rospy.get_param("~max_distance_m", 120.0))
        self.only_publish_colored_points = bool(rospy.get_param("~only_publish_colored_points", True))
        self.default_color_bgr = np.asarray(
            rospy.get_param("~default_color_bgr", [80, 80, 80]), dtype=np.uint8
        ).reshape(1, 3)
        self.use_first_valid_image_encoding = bool(rospy.get_param("~use_first_valid_image_encoding", True))

        camera_cfg = load_yaml(camera_intrinsics_file)
        extrinsics_cfg = load_yaml(extrinsics_file)

        self.image_width = int(camera_cfg["image_width"])
        self.image_height = int(camera_cfg["image_height"])
        self.camera_matrix = np.asarray(camera_cfg["camera_matrix"], dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(camera_cfg["distortion_coefficients"], dtype=np.float64).reshape(1, -1)
        self.calibration_undistorted_camera_matrix = np.asarray(
            camera_cfg["undistorted_camera_matrix"], dtype=np.float64
        ).reshape(3, 3)
        self.transform_camera_lidar = np.asarray(extrinsics_cfg["T_camera_lidar"], dtype=np.float64).reshape(4, 4)
        self.rotation_camera_lidar = self.transform_camera_lidar[:3, :3]
        self.translation_camera_lidar = self.transform_camera_lidar[:3, 3]
        self.image_buffer = deque(maxlen=max(self.image_buffer_size, 1))
        self.undistort_camera_matrix, self.valid_roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix,
            self.dist_coeffs,
            (self.image_width, self.image_height),
            self.undistort_alpha,
            (self.image_width, self.image_height),
        )
        self.projection_camera_matrix = self.undistort_camera_matrix.copy()
        if self.crop_to_valid_roi:
            x, y, _, _ = self.valid_roi
            self.projection_camera_matrix[0, 2] -= float(x)
            self.projection_camera_matrix[1, 2] -= float(y)

        self.publisher = rospy.Publisher(colored_pointcloud_topic, PointCloud2, queue_size=1)

        self.image_sub = rospy.Subscriber(
            image_topic, Image, self.image_callback, queue_size=image_queue_size, buff_size=2 ** 24
        )
        self.cloud_sub = rospy.Subscriber(
            pointcloud_topic, PointCloud2, self.cloud_callback, queue_size=pointcloud_queue_size, buff_size=2 ** 24
        )

        rospy.loginfo("lidar_camera_colorizer ready.")
        rospy.loginfo("image_topic=%s, pointcloud_topic=%s, output=%s", image_topic, pointcloud_topic, colored_pointcloud_topic)
        rospy.loginfo("pairing by arrival time: buffer=%d, max_pair_time_diff=%.3f", self.image_buffer_size, self.max_pair_time_diff)
        rospy.loginfo(
            "undistort config: alpha=%.3f, crop_to_valid_roi=%s, roi=%s",
            self.undistort_alpha,
            str(self.crop_to_valid_roi),
            str(tuple(int(v) for v in self.valid_roi)),
        )

    def convert_image_to_bgr(self, image_msg: Image) -> np.ndarray:
        try:
            image = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding="passthrough")
        except CvBridgeError as exc:
            raise RuntimeError("Failed to convert image: {}".format(exc))

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            if image_msg.encoding.lower() in ("rgba8", "rgba16"):
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.ndim == 3 and image.shape[2] == 3:
            encoding = image_msg.encoding.lower()
            if encoding in ("rgb8", "rgb16"):
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif self.use_first_valid_image_encoding and encoding not in ("bgr8", "bgr16"):
                image = np.ascontiguousarray(image)
        else:
            raise RuntimeError("Unsupported image shape: {}".format(image.shape))

        return image

    def undistort_image(self, image_bgr: np.ndarray) -> np.ndarray:
        if image_bgr.shape[1] != self.image_width or image_bgr.shape[0] != self.image_height:
            rospy.logwarn_throttle(
                5.0,
                "Incoming image size (%d x %d) does not match calibration (%d x %d). Undistortion still runs, but projection may be biased.",
                image_bgr.shape[1],
                image_bgr.shape[0],
                self.image_width,
                self.image_height,
            )
        return cv2.undistort(
            image_bgr,
            self.camera_matrix,
            self.dist_coeffs,
            None,
            self.undistort_camera_matrix,
        )

    def transform_lidar_to_camera(self, xyz_lidar: np.ndarray) -> np.ndarray:
        return xyz_lidar.astype(np.float64) @ self.rotation_camera_lidar.T + self.translation_camera_lidar

    def project_points(self, xyz_camera: np.ndarray) -> np.ndarray:
        fx = self.projection_camera_matrix[0, 0]
        fy = self.projection_camera_matrix[1, 1]
        cx = self.projection_camera_matrix[0, 2]
        cy = self.projection_camera_matrix[1, 2]

        z = xyz_camera[:, 2]
        u = fx * (xyz_camera[:, 0] / z) + cx
        v = fy * (xyz_camera[:, 1] / z) + cy
        return np.column_stack((u, v))

    def colorize_points(
        self, image_bgr: np.ndarray, xyz_lidar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xyz_camera = self.transform_lidar_to_camera(xyz_lidar)
        distances = np.linalg.norm(xyz_lidar, axis=1)
        valid_depth = (
            np.isfinite(xyz_camera).all(axis=1)
            & np.isfinite(distances)
            & (xyz_camera[:, 2] > 0.0)
            & (distances >= self.min_distance_m)
            & (distances <= self.max_distance_m)
        )

        colors = np.repeat(self.default_color_bgr, xyz_lidar.shape[0], axis=0)
        if not np.any(valid_depth):
            return (
                xyz_lidar,
                xyz_camera.astype(np.float32),
                colors,
                np.zeros(xyz_lidar.shape[0], dtype=bool),
            )

        projected = self.project_points(xyz_camera[valid_depth])
        pixel_x = np.rint(projected[:, 0]).astype(np.int32)
        pixel_y = np.rint(projected[:, 1]).astype(np.int32)
        inside = (
            (pixel_x >= 0)
            & (pixel_x < image_bgr.shape[1])
            & (pixel_y >= 0)
            & (pixel_y < image_bgr.shape[0])
        )

        valid_indices = np.flatnonzero(valid_depth)
        colored_indices = valid_indices[inside]
        if colored_indices.size > 0:
            colors[colored_indices] = image_bgr[pixel_y[inside], pixel_x[inside]]

        projected_mask = np.zeros(xyz_lidar.shape[0], dtype=bool)
        projected_mask[colored_indices] = True
        return xyz_lidar, xyz_camera.astype(np.float32), colors, projected_mask

    def build_colored_cloud(
        self,
        header: Header,
        xyz: np.ndarray,
        bgr_colors: np.ndarray,
        intensity: np.ndarray | None,
    ) -> PointCloud2:
        xyz32 = np.asarray(xyz, dtype=np.float32)
        rgb32 = pack_rgb_to_float32(bgr_colors)

        if intensity is None:
            cloud_fields: List[PointField] = [
                PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
            ]
            points = np.column_stack((xyz32, rgb32)).tolist()
        else:
            cloud_fields = [
                PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
                PointField(name="rgb", offset=16, datatype=PointField.FLOAT32, count=1),
            ]
            points = np.column_stack((xyz32, intensity.astype(np.float32), rgb32)).tolist()

        return pc2.create_cloud(header, cloud_fields, points)

    def image_callback(self, image_msg: Image) -> None:
        try:
            self.image_buffer.append(
                {
                    "arrival_time": rospy.Time.now(),
                    "image_msg": image_msg,
                }
            )
        except Exception as exc:
            rospy.logerr_throttle(2.0, "lidar_camera_colorizer image callback failed: %s", exc)

    def find_best_image_for_cloud(self, cloud_arrival_time: rospy.Time) -> Image | None:
        if not self.image_buffer:
            return None

        best_entry = None
        best_diff = None
        for entry in self.image_buffer:
            diff = abs((cloud_arrival_time - entry["arrival_time"]).to_sec())
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_entry = entry

        if best_entry is None or best_diff is None or best_diff > self.max_pair_time_diff:
            rospy.logwarn_throttle(
                5.0,
                "No image matched cloud within %.3fs. Closest diff=%.3fs",
                self.max_pair_time_diff,
                best_diff if best_diff is not None else -1.0,
            )
            return None

        return best_entry["image_msg"]

    def cloud_callback(self, cloud_msg: PointCloud2) -> None:
        try:
            cloud_arrival_time = rospy.Time.now()
            if not self.image_buffer:
                rospy.logwarn_throttle(5.0, "No camera image received yet. Skipping point cloud.")
                return

            matched_image_msg = self.find_best_image_for_cloud(cloud_arrival_time)
            if matched_image_msg is None:
                return

            image_bgr = self.convert_image_to_bgr(matched_image_msg)
            undistorted_image = self.undistort_image(image_bgr)
            if self.crop_to_valid_roi:
                x, y, w, h = [int(v) for v in self.valid_roi]
                if w > 0 and h > 0:
                    undistorted_image = undistorted_image[y : y + h, x : x + w]

            structured = pointcloud2_to_structured_array(cloud_msg)
            xyz = extract_xyz(structured)
            intensity = get_optional_field(structured, "intensity")

            finite_xyz = np.isfinite(xyz).all(axis=1)
            if intensity is not None:
                finite_xyz &= np.isfinite(intensity)

            xyz = xyz[finite_xyz]
            if intensity is not None:
                intensity = intensity[finite_xyz]

            xyz_lidar, xyz_camera, colors, projected_mask = self.colorize_points(undistorted_image, xyz)
            xyz_out = xyz_camera if self.publish_points_in_camera_frame else xyz_lidar
            if self.only_publish_colored_points:
                xyz_out = xyz_out[projected_mask]
                colors = colors[projected_mask]
                if intensity is not None:
                    intensity = intensity[projected_mask]

            if xyz_out.shape[0] == 0:
                rospy.logwarn_throttle(5.0, "No LiDAR points landed inside the camera image.")
                return

            output_frame = self.output_frame
            if not output_frame and self.publish_points_in_camera_frame:
                output_frame = self.camera_frame

            header = make_cloud_header(cloud_msg.header, output_frame)
            cloud_out = self.build_colored_cloud(header, xyz_out, colors, intensity)
            self.publisher.publish(cloud_out)
        except Exception as exc:
            rospy.logerr_throttle(2.0, "lidar_camera_colorizer cloud callback failed: %s", exc)


def main() -> None:
    rospy.init_node("lidar_camera_colorizer")
    LidarCameraColorizer()
    rospy.spin()


if __name__ == "__main__":
    main()
