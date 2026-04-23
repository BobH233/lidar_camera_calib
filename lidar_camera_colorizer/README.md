# lidar_camera_colorizer

ROS1 package for:

- subscribing to `/rslidar_points` and `/image_raw`
- caching a short buffer of recent camera frames in memory
- undistorting the incoming camera image with the pinhole calibration result
- matching each incoming LiDAR frame to the closest camera frame by node receive time
- projecting the LiDAR frame into that matched undistorted image with the calibrated LiDAR-to-camera extrinsic
- publishing a colorized point cloud on `/rslidar_colored`

## Package contents

- `src/lidar_camera_colorizer_node.cpp`: high-performance `roscpp` main node
- `scripts/lidar_camera_colorizer_node.py`: reference Python implementation
- `config/camera_intrinsics.yaml`: camera intrinsics in the format expected by this node
- `config/extrinsics.yaml`: LiDAR-camera extrinsics in the format expected by this node
- `config/params.yaml`: runtime parameters
- `launch/lidar_camera_colorizer.launch`: launch file

## Recommended config source

Do not hand-edit the YAML files unless you are debugging.

The recommended workflow is:

1. run the calibration pipeline
2. run the export step
3. let the pipeline overwrite this package's `config/` directory

Example:

```bash
cd /path/to/lidar_cam_calib
python3 calibration_pipeline.py export-colorizer \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --install-colorizer-config
```

This updates:

- `lidar_camera_colorizer/config/camera_intrinsics.yaml`
- `lidar_camera_colorizer/config/extrinsics.yaml`
- `lidar_camera_colorizer/config/params.yaml`

## Build dependencies

Install the ROS1 dependencies on the target machine:

```bash
sudo apt update
sudo apt install \
  ros-${ROS_DISTRO}-cv-bridge \
  ros-${ROS_DISTRO}-image-transport \
  ros-${ROS_DISTRO}-roscpp \
  ros-${ROS_DISTRO}-sensor-msgs \
  ros-${ROS_DISTRO}-std-msgs \
  ros-${ROS_DISTRO}-rospy \
  libyaml-cpp-dev \
  python-numpy \
  python-opencv
```

If your Ubuntu/ROS image uses Python 3 packages instead, install:

```bash
sudo apt install python3-numpy python3-opencv
```

## Build

Copy this package into your catkin workspace `src/` directory, then:

```bash
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

## Run

```bash
roslaunch lidar_camera_colorizer lidar_camera_colorizer.launch
```

## Common parameters

- `image_topic`: defaults to `/image_raw`
- `pointcloud_topic`: defaults to `/rslidar_points`
- `colored_pointcloud_topic`: defaults to `/rslidar_colored`
- `image_buffer_size`: number of recent images kept for receive-time matching
- `max_pair_time_diff`: maximum allowed receive-time difference in seconds
- `undistort_alpha`: should match the `--undistort-alpha` used in the calibration pipeline. In the recommended workflow this is usually `0.0`.
- `crop_to_valid_roi`: Python node supports ROI cropping. The C++ node keeps the full frame by design for stability, so this parameter is mainly relevant to the Python reference node.
- `only_publish_colored_points`: if `true`, only publish points that project inside the image
- `publish_points_in_camera_frame`: if `true`, publish transformed XYZ in the camera frame
- `output_frame`: optional override for published point cloud frame id

## Consistency notes

- The exported `camera_intrinsics.yaml` stores:
  - original `camera_matrix`
  - original `distortion_coefficients`
  - the `undistorted_camera_matrix` that matches the undistorted images used during calibration
- The exported `extrinsics.yaml` stores both `T_camera_lidar` and `T_lidar_camera`
- For best results, do not mix:
  - one dataset's extrinsics
  - another dataset's intrinsics
  - a different `undistort_alpha`

Example:

```bash
roslaunch lidar_camera_colorizer lidar_camera_colorizer.launch \
  image_topic:=/image_raw \
  pointcloud_topic:=/rslidar_points \
  colored_pointcloud_topic:=/rslidar_colored \
  undistort_alpha:=0.0 \
  crop_to_valid_roi:=false \
  max_pair_time_diff:=0.05
```
