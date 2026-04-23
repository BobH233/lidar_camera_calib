# ROS1 LiDAR-Camera Capture Workspace

一个用于 ROS1 Noetic 的简单采集节点：

- 订阅 `/rslidar_points` (`sensor_msgs/PointCloud2`)
- 订阅 `/image_raw` (`sensor_msgs/Image`)
- 不依赖 `header.stamp` 同步，而是按节点收到消息的时间做最近配对
- 在终端中按下任意键时，保存当前最接近的一组点云和图像
- 点云保存为 `.pcd`，图像保存为 `.png`
- 同时保存一个 `.txt` 元数据文件，记录 header 时间戳和接收时间戳

## 编译

当前目录已经是一个 catkin workspace，ROS 包位于 `src/lidar_camera_capture/`。

直接在当前目录编译：

```bash
cd /Users/bobh/Documents/Coding/lidar_cam_calib/ros1_lidar_camera_capture_ws
catkin_make
```

## 运行

```bash
source devel/setup.bash
roslaunch lidar_camera_capture lidar_camera_capture.launch
```

默认保存目录：

```bash
$HOME/lidar_camera_capture_data
```

## 自定义参数

```bash
rosrun lidar_camera_capture lidar_camera_capture_node _save_dir:=/tmp/calib_data
```

可用参数：

- `~pointcloud_topic`，默认 `/rslidar_points`
- `~image_topic`，默认 `/image_raw`
- `~save_dir`，默认 `/tmp/lidar_camera_capture_data`
- `~subscriber_queue_size`，默认 `10`
- `~buffer_size`，默认 `50`
- `~max_pair_dt`，默认 `0.2` 秒

## 使用方式

- 节点启动后，等待同步数据到来
- 在启动节点的那个终端里按任意键，会保存一组“接收时间最接近”的点云和图像
- 按 `q` 退出节点

保存文件示例：

- `cloud_1712481234_123456789.pcd`
- `image_1712481234_123456789.png`
- `meta_1712481234_123456789.txt`
