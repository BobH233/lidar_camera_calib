# LiDAR-相机标定流程说明

## 现有脚本及其作用

- `ros1_lidar_camera_capture_ws/`
  - 一个 ROS1 catkin workspace，内部包含 `lidar_camera_capture` 采集包。
  - 用于从 ROS1 在线话题或 rosbag 回放中，手动采集时间上最近的一组：
    - 点云 `.pcd`
    - 图像 `.png`
    - 元数据 `.txt`
  - 采集出来的数据可以直接作为本 pipeline 的输入目录。

- `calibrate_camera.py`
  - 使用纯棋盘格图片完成相机内参标定。
  - 输出内容：
    - `calibration_result.yaml`
    - `calibration_summary.json`
    - `detection_report.json`
    - `annotated/`

- `undistort_images.py`
  - 根据相机内参 YAML 生成去畸变后的图像。
  - 在整理后的 pipeline 中，我们固定传入 `--keep-size`，否则去畸变图像被裁剪后，后续 LiDAR-相机联合标定可能会因为尺寸不一致而失败。

- `process_pcd_intensity.py`
  - 按强度范围过滤 PCD 点云。
  - 这一步在新 pipeline 里是可选的，但默认开启，以尽量保持和你同事原始流程一致。

- `detect_checkerboard_pcd.py`
  - 以交互方式复核 LiDAR 棋盘格候选帧。
  - 你可以逐帧选择 `keep` 或 `reject`。
  - 复核进度会保存在 `checkerboard_review_state.json` 中，因此可以中断后继续。

- `calibrate_lidar_camera.py`
  - 输入包括：
    - 在复核阶段保留下来的 LiDAR 帧
    - 去畸变后的图像
    - 相机内参
  - 计算 LiDAR 到相机的外参，并输出投影验证图和 JSON 结果摘要。

## 推荐的新工作流

### 1. 创建 conda 环境

```bash
python3 calibration_pipeline.py create-env --env-name lidar-cam-calib
```

### 2. 为一组数据准备干净的工作区

```bash
python3 calibration_pipeline.py prepare \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --conda-env lidar-cam-calib
```

这一步会：

- 扫描 `image_*`、`cloud_*`、`meta_*`
- 按时间戳 id 进行配对
- 将它们整理到一个独立的 pipeline 工作区中
- 生成以下文件：
  - `00_input/dataset_manifest.json`
  - `00_input/paired_frames.csv`
  - `pipeline_config.json`

### 3. 运行整条 pipeline

```bash
python3 calibration_pipeline.py all \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --conda-env lidar-cam-calib
```

这条命令会依次执行：

1. `prepare`
2. `camera`
3. `undistort`
4. `process-pcd`
5. `review`
6. `lidar`

其中 `review` 是交互步骤。你完成复核并关闭窗口后，pipeline 会自动继续进入 LiDAR-相机外参标定。

### 4. 从中断的位置继续

示例：

```bash
python3 calibration_pipeline.py review \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --conda-env lidar-cam-calib
```

```bash
python3 calibration_pipeline.py lidar \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --conda-env lidar-cam-calib
```

```bash
python3 calibration_pipeline.py export-colorizer \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --install-colorizer-config
```

```bash
python3 calibration_pipeline.py status \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data
```

## 工作区目录结构

```text
pipeline_runs/<dataset_name>/
├── 00_input/
│   ├── images_raw/
│   ├── pcds_raw/
│   ├── meta/
│   ├── dataset_manifest.json
│   └── paired_frames.csv
├── 01_camera_calibration/
├── 02_images_undistorted/
├── 03_pcd_filtered/
├── 04_checkerboard_review/
│   └── checkerboard_review_state.json
├── 05_lidar_camera_calibration/
├── 06_ros_colorizer_config/
│   ├── camera_intrinsics.yaml
│   ├── extrinsics.yaml
│   ├── params.yaml
│   └── README.txt
├── logs/
└── pipeline_config.json
```

## 常用参数

- 跳过 LiDAR 强度过滤：

```bash
python3 calibration_pipeline.py all \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --conda-env lidar-cam-calib \
  --skip-pcd-filter
```

- 在棋盘格检测和 LiDAR-相机标定前先过滤掉天花板等高处点：

```bash
python3 calibration_pipeline.py review \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --conda-env lidar-cam-calib \
  --max-z 1.3
```

- 启用可选的非线性 refinement：

```bash
python3 calibration_pipeline.py lidar \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --conda-env lidar-cam-calib \
  --refine
```

- 导出 `lidar_camera_colorizer` 直接可用的 YAML，并同步覆盖到包内 `config/`：

```bash
python3 calibration_pipeline.py export-colorizer \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --install-colorizer-config
```

- 向旧脚本透传一个高级调参参数：

```bash
python3 calibration_pipeline.py review \
  --dataset-dir my_new_collected_data \
  --workspace-dir pipeline_runs/my_new_collected_data \
  --conda-env lidar-cam-calib \
  --review-extra-arg=--cluster-eps \
  --review-extra-arg=0.06
```

## 说明

- 这套整理后的 pipeline 是建立在现有脚本基础上的，并没有把标定算法从头重写一遍。这样做的目的是尽量保持与您同事原来代码的行为一致。
- 所有关键的中间结果都会保存在工作区中，而不是继续散落在仓库根目录里。
- 原始输入数据默认通过软链接方式整理进工作区，这样不会额外占用太多空间。如果你想保留一份完全独立的输入副本，可以使用 `--link-mode copy`。
- `export-colorizer` 会把结果导出到工作区的 `06_ros_colorizer_config/`，并且在传入 `--install-colorizer-config` 时同步写入 `lidar_camera_colorizer/config/`。
- `undistort_alpha` 必须在 `undistort`、`lidar` 和 `export-colorizer` 这几步保持一致，否则离线验证和 ROS 在线投影可能出现偏差。
