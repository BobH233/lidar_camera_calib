# lidar_camera_calib

LiDAR-camera calibration pipeline and ROS1 colorizer package.

## Main files

- `calibration_pipeline.py`: unified pipeline entrypoint
- `PIPELINE.md`: full workflow documentation in Chinese
- `environment.yml`: conda environment for the calibration pipeline
- `lidar_camera_colorizer/`: ROS1 package for online LiDAR point colorization
- `ros1_lidar_camera_capture_ws/`: ROS1 catkin workspace for capturing image-cloud-metadata pairs from live topics or rosbag playback

## Typical workflow

```bash
python3 calibration_pipeline.py create-env --env-name lidar-cam-calib
python3 calibration_pipeline.py prepare --dataset-dir my_new_collected_data
python3 calibration_pipeline.py camera --dataset-dir my_new_collected_data
python3 calibration_pipeline.py undistort --dataset-dir my_new_collected_data
python3 calibration_pipeline.py review --dataset-dir my_new_collected_data
python3 calibration_pipeline.py lidar --dataset-dir my_new_collected_data
python3 calibration_pipeline.py export-colorizer --dataset-dir my_new_collected_data --install-colorizer-config
```

See `PIPELINE.md` for the detailed step-by-step usage and parameter notes.
