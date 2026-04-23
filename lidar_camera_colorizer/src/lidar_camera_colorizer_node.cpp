#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/opencv.hpp>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <std_msgs/Header.h>
#include <yaml-cpp/yaml.h>

namespace
{
struct BufferedImage
{
  ros::Time arrival_time;
  sensor_msgs::ImageConstPtr image_msg;
};

cv::Mat loadMatrix3x3(const YAML::Node& node)
{
  if (!node || !node.IsSequence() || node.size() != 3) {
    throw std::runtime_error("Expected a 3x3 matrix.");
  }
  cv::Mat mat(3, 3, CV_64F);
  for (std::size_t row = 0; row < 3; ++row) {
    if (!node[row].IsSequence() || node[row].size() != 3) {
      throw std::runtime_error("Expected a 3x3 matrix row.");
    }
    for (std::size_t col = 0; col < 3; ++col) {
      mat.at<double>(static_cast<int>(row), static_cast<int>(col)) = node[row][col].as<double>();
    }
  }
  return mat;
}

cv::Mat loadMatrix4x4(const YAML::Node& node)
{
  if (!node || !node.IsSequence() || node.size() != 4) {
    throw std::runtime_error("Expected a 4x4 matrix.");
  }
  cv::Mat mat(4, 4, CV_64F);
  for (std::size_t row = 0; row < 4; ++row) {
    if (!node[row].IsSequence() || node[row].size() != 4) {
      throw std::runtime_error("Expected a 4x4 matrix row.");
    }
    for (std::size_t col = 0; col < 4; ++col) {
      mat.at<double>(static_cast<int>(row), static_cast<int>(col)) = node[row][col].as<double>();
    }
  }
  return mat;
}

cv::Mat loadDistortionCoefficients(const YAML::Node& node)
{
  if (!node || !node.IsSequence() || node.size() != 1 || !node[0].IsSequence()) {
    throw std::runtime_error("Expected distortion_coefficients to be [[...]].");
  }
  const YAML::Node coeffs = node[0];
  cv::Mat mat(1, static_cast<int>(coeffs.size()), CV_64F);
  for (std::size_t idx = 0; idx < coeffs.size(); ++idx) {
    mat.at<double>(0, static_cast<int>(idx)) = coeffs[idx].as<double>();
  }
  return mat;
}

void buildUndistortMapsManual(
  const cv::Mat& camera_matrix,
  const cv::Mat& dist_coeffs,
  const cv::Mat& undistorted_camera_matrix,
  const cv::Size& image_size,
  cv::Mat& map1,
  cv::Mat& map2)
{
  const double fx = camera_matrix.at<double>(0, 0);
  const double fy = camera_matrix.at<double>(1, 1);
  const double cx = camera_matrix.at<double>(0, 2);
  const double cy = camera_matrix.at<double>(1, 2);

  const double fx_new = undistorted_camera_matrix.at<double>(0, 0);
  const double fy_new = undistorted_camera_matrix.at<double>(1, 1);
  const double cx_new = undistorted_camera_matrix.at<double>(0, 2);
  const double cy_new = undistorted_camera_matrix.at<double>(1, 2);

  const double k1 = dist_coeffs.cols > 0 ? dist_coeffs.at<double>(0, 0) : 0.0;
  const double k2 = dist_coeffs.cols > 1 ? dist_coeffs.at<double>(0, 1) : 0.0;
  const double p1 = dist_coeffs.cols > 2 ? dist_coeffs.at<double>(0, 2) : 0.0;
  const double p2 = dist_coeffs.cols > 3 ? dist_coeffs.at<double>(0, 3) : 0.0;
  const double k3 = dist_coeffs.cols > 4 ? dist_coeffs.at<double>(0, 4) : 0.0;

  map1.create(image_size, CV_32FC1);
  map2.create(image_size, CV_32FC1);

  for (int v = 0; v < image_size.height; ++v) {
    float* map1_row = map1.ptr<float>(v);
    float* map2_row = map2.ptr<float>(v);
    for (int u = 0; u < image_size.width; ++u) {
      const double x = (static_cast<double>(u) - cx_new) / fx_new;
      const double y = (static_cast<double>(v) - cy_new) / fy_new;
      const double r2 = x * x + y * y;
      const double r4 = r2 * r2;
      const double r6 = r4 * r2;
      const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
      const double x_distorted = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
      const double y_distorted = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
      map1_row[u] = static_cast<float>(fx * x_distorted + cx);
      map2_row[u] = static_cast<float>(fy * y_distorted + cy);
    }
  }
}

std::vector<int> sanitizeColorBgr(const std::vector<int>& value)
{
  if (value.size() != 3) {
    throw std::runtime_error("default_color_bgr must contain exactly three integers.");
  }
  std::vector<int> color(3, 80);
  for (std::size_t i = 0; i < 3; ++i) {
    color[i] = value[i];
  }
  return color;
}

float packRgbFloat(std::uint8_t b, std::uint8_t g, std::uint8_t r)
{
  const std::uint32_t rgb = (static_cast<std::uint32_t>(r) << 16U) |
                            (static_cast<std::uint32_t>(g) << 8U) |
                            static_cast<std::uint32_t>(b);
  float packed = 0.0F;
  std::memcpy(&packed, &rgb, sizeof(float));
  return packed;
}
}  // namespace

class LidarCameraColorizer
{
public:
  LidarCameraColorizer()
    : nh_(),
      pnh_("~")
  {
    std::string camera_intrinsics_file;
    std::string extrinsics_file;
    std::string image_topic;
    std::string pointcloud_topic;
    std::string colored_pointcloud_topic;

    pnh_.param<std::string>("camera_intrinsics_file", camera_intrinsics_file, "");
    pnh_.param<std::string>("extrinsics_file", extrinsics_file, "");
    pnh_.param<std::string>("image_topic", image_topic, "/image_raw");
    pnh_.param<std::string>("pointcloud_topic", pointcloud_topic, "/rslidar_points");
    pnh_.param<std::string>("colored_pointcloud_topic", colored_pointcloud_topic, "/rslidar_colored");
    pnh_.param<std::string>("camera_frame", camera_frame_, "camera");
    pnh_.param<std::string>("output_frame", output_frame_, "");
    pnh_.param("publish_points_in_camera_frame", publish_points_in_camera_frame_, false);
    pnh_.param("image_queue_size", image_queue_size_, 1);
    pnh_.param("pointcloud_queue_size", pointcloud_queue_size_, 1);
    pnh_.param("image_buffer_size", image_buffer_size_, 20);
    pnh_.param("max_pair_time_diff", max_pair_time_diff_, 0.08);
    pnh_.param("undistort_alpha", undistort_alpha_, 0.0);
    pnh_.param("crop_to_valid_roi", crop_to_valid_roi_, false);
    pnh_.param("min_distance_m", min_distance_m_, 0.3);
    pnh_.param("max_distance_m", max_distance_m_, 120.0);
    pnh_.param("only_publish_colored_points", only_publish_colored_points_, true);

    std::vector<int> default_color_value;
    if (!pnh_.getParam("default_color_bgr", default_color_value)) {
      default_color_value = {80, 80, 80};
    }
    const std::vector<int> color_bgr = sanitizeColorBgr(default_color_value);
    default_bgr_ = cv::Vec3b(
      static_cast<std::uint8_t>(color_bgr[0]),
      static_cast<std::uint8_t>(color_bgr[1]),
      static_cast<std::uint8_t>(color_bgr[2]));

    loadCalibration(camera_intrinsics_file, extrinsics_file);

    image_sub_ = nh_.subscribe(image_topic, image_queue_size_, &LidarCameraColorizer::imageCallback, this);
    cloud_sub_ = nh_.subscribe(pointcloud_topic, pointcloud_queue_size_, &LidarCameraColorizer::cloudCallback, this);
    cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(colored_pointcloud_topic, 1);

    ROS_INFO("lidar_camera_colorizer C++ ready.");
    ROS_INFO("image_topic=%s pointcloud_topic=%s output=%s",
             image_topic.c_str(),
             pointcloud_topic.c_str(),
             colored_pointcloud_topic.c_str());
    ROS_INFO("pairing by arrival time: buffer=%d max_pair_time_diff=%.3f",
             image_buffer_size_,
             max_pair_time_diff_);
    ROS_INFO("undistort config: alpha=%.3f crop_to_valid_roi=%s roi=(%d,%d,%d,%d)",
             undistort_alpha_,
             crop_to_valid_roi_ ? "true" : "false",
             valid_roi_.x,
             valid_roi_.y,
             valid_roi_.width,
             valid_roi_.height);
  }

private:
  void loadCalibration(const std::string& camera_intrinsics_file, const std::string& extrinsics_file)
  {
    if (camera_intrinsics_file.empty() || extrinsics_file.empty()) {
      throw std::runtime_error("camera_intrinsics_file and extrinsics_file are required.");
    }

    const YAML::Node camera_cfg = YAML::LoadFile(camera_intrinsics_file);
    const YAML::Node extrinsics_cfg = YAML::LoadFile(extrinsics_file);

    image_width_ = camera_cfg["image_width"].as<int>();
    image_height_ = camera_cfg["image_height"].as<int>();
    camera_matrix_ = loadMatrix3x3(camera_cfg["camera_matrix"]);
    dist_coeffs_ = loadDistortionCoefficients(camera_cfg["distortion_coefficients"]);
    undistort_camera_matrix_ = loadMatrix3x3(camera_cfg["undistorted_camera_matrix"]);
    transform_camera_lidar_ = loadMatrix4x4(extrinsics_cfg["T_camera_lidar"]);
    rotation_camera_lidar_ = transform_camera_lidar_(cv::Rect(0, 0, 3, 3)).clone();
    translation_camera_lidar_ = transform_camera_lidar_(cv::Rect(3, 0, 1, 3)).clone();
    valid_roi_ = cv::Rect(0, 0, image_width_, image_height_);
    projection_camera_matrix_ = undistort_camera_matrix_.clone();
    if (crop_to_valid_roi_) {
      ROS_WARN("crop_to_valid_roi=true requested, but C++ node is using the precomputed undistorted camera matrix and full-frame ROI for stability.");
    }

    buildUndistortMapsManual(
      camera_matrix_,
      dist_coeffs_,
      undistort_camera_matrix_,
      cv::Size(image_width_, image_height_),
      undistort_map1_,
      undistort_map2_);
  }

  cv::Mat convertImageToBgr(const sensor_msgs::ImageConstPtr& image_msg) const
  {
    cv_bridge::CvImageConstPtr cv_ptr = cv_bridge::toCvShare(image_msg, image_msg->encoding);
    const cv::Mat& image = cv_ptr->image;

    if (image.channels() == 1) {
      cv::Mat bgr;
      cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
      return bgr;
    }

    const std::string encoding = image_msg->encoding;
    if (image.channels() == 4) {
      cv::Mat bgr;
      if (encoding == "rgba8" || encoding == "rgba16") {
        cv::cvtColor(image, bgr, cv::COLOR_RGBA2BGR);
      } else {
        cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
      }
      return bgr;
    }

    if (image.channels() == 3) {
      if (encoding == "rgb8" || encoding == "rgb16") {
        cv::Mat bgr;
        cv::cvtColor(image, bgr, cv::COLOR_RGB2BGR);
        return bgr;
      }
      return image.clone();
    }

    throw std::runtime_error("Unsupported image channel count.");
  }

  cv::Mat undistortAndCrop(const cv::Mat& image_bgr) const
  {
    if (image_bgr.cols != image_width_ || image_bgr.rows != image_height_) {
      ROS_WARN_THROTTLE(5.0,
                        "Incoming image size (%d x %d) does not match calibration (%d x %d). Projection may be biased.",
                        image_bgr.cols,
                        image_bgr.rows,
                        image_width_,
                        image_height_);
    }

    cv::Mat undistorted;
    cv::remap(image_bgr, undistorted, undistort_map1_, undistort_map2_, cv::INTER_LINEAR);
    if (crop_to_valid_roi_ && valid_roi_.width > 0 && valid_roi_.height > 0) {
      return undistorted(valid_roi_).clone();
    }
    return undistorted;
  }

  void imageCallback(const sensor_msgs::ImageConstPtr& image_msg)
  {
    std::lock_guard<std::mutex> lock(image_mutex_);
    image_buffer_.push_back(BufferedImage{ros::Time::now(), image_msg});
    while (static_cast<int>(image_buffer_.size()) > std::max(image_buffer_size_, 1)) {
      image_buffer_.pop_front();
    }
  }

  sensor_msgs::ImageConstPtr findBestImageForCloud(const ros::Time& cloud_arrival_time)
  {
    std::lock_guard<std::mutex> lock(image_mutex_);
    if (image_buffer_.empty()) {
      return sensor_msgs::ImageConstPtr();
    }

    double best_diff = std::numeric_limits<double>::max();
    sensor_msgs::ImageConstPtr best_image;
    for (const BufferedImage& buffered : image_buffer_) {
      const double diff = std::abs((cloud_arrival_time - buffered.arrival_time).toSec());
      if (diff < best_diff) {
        best_diff = diff;
        best_image = buffered.image_msg;
      }
    }

    if (!best_image || best_diff > max_pair_time_diff_) {
      ROS_WARN_THROTTLE(5.0,
                        "No image matched cloud within %.3fs. Closest diff=%.3fs",
                        max_pair_time_diff_,
                        std::isfinite(best_diff) ? best_diff : -1.0);
      return sensor_msgs::ImageConstPtr();
    }

    return best_image;
  }

  void cloudCallback(const sensor_msgs::PointCloud2ConstPtr& cloud_msg)
  {
    try {
      const ros::Time cloud_arrival_time = ros::Time::now();
      const sensor_msgs::ImageConstPtr matched_image_msg = findBestImageForCloud(cloud_arrival_time);
      if (!matched_image_msg) {
        ROS_WARN_THROTTLE(5.0, "No camera image received yet or no valid match. Skipping point cloud.");
        return;
      }

      const cv::Mat image_bgr = convertImageToBgr(matched_image_msg);
      const cv::Mat undistorted_image = undistortAndCrop(image_bgr);

      bool has_intensity = false;
      for (const sensor_msgs::PointField& field : cloud_msg->fields) {
        if (field.name == "intensity") {
          has_intensity = true;
          break;
        }
      }

      sensor_msgs::PointCloud2Modifier modifier(output_cloud_);
      if (has_intensity) {
        modifier.setPointCloud2Fields(
          5,
          "x", 1, sensor_msgs::PointField::FLOAT32,
          "y", 1, sensor_msgs::PointField::FLOAT32,
          "z", 1, sensor_msgs::PointField::FLOAT32,
          "intensity", 1, sensor_msgs::PointField::FLOAT32,
          "rgb", 1, sensor_msgs::PointField::FLOAT32);
      } else {
        modifier.setPointCloud2Fields(
          4,
          "x", 1, sensor_msgs::PointField::FLOAT32,
          "y", 1, sensor_msgs::PointField::FLOAT32,
          "z", 1, sensor_msgs::PointField::FLOAT32,
          "rgb", 1, sensor_msgs::PointField::FLOAT32);
      }

      std::vector<cv::Point3f> xyz_out;
      std::vector<float> intensity_out;
      std::vector<float> rgb_out;
      xyz_out.reserve(cloud_msg->width * cloud_msg->height);
      if (has_intensity) {
        intensity_out.reserve(cloud_msg->width * cloud_msg->height);
      }
      rgb_out.reserve(cloud_msg->width * cloud_msg->height);

      sensor_msgs::PointCloud2ConstIterator<float> iter_x(*cloud_msg, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iter_y(*cloud_msg, "y");
      sensor_msgs::PointCloud2ConstIterator<float> iter_z(*cloud_msg, "z");
      std::unique_ptr<sensor_msgs::PointCloud2ConstIterator<float>> iter_intensity;
      if (has_intensity) {
        iter_intensity = std::make_unique<sensor_msgs::PointCloud2ConstIterator<float>>(*cloud_msg, "intensity");
      }

      const double fx = projection_camera_matrix_.at<double>(0, 0);
      const double fy = projection_camera_matrix_.at<double>(1, 1);
      const double cx = projection_camera_matrix_.at<double>(0, 2);
      const double cy = projection_camera_matrix_.at<double>(1, 2);

      for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
        const float x = *iter_x;
        const float y = *iter_y;
        const float z = *iter_z;
        const float intensity = has_intensity ? **iter_intensity : 0.0F;
        if (has_intensity) {
          ++(*iter_intensity);
        }

        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
          continue;
        }
        if (has_intensity && !std::isfinite(intensity)) {
          continue;
        }

        const double distance = std::sqrt(
          static_cast<double>(x) * static_cast<double>(x) +
          static_cast<double>(y) * static_cast<double>(y) +
          static_cast<double>(z) * static_cast<double>(z));
        if (!std::isfinite(distance) || distance < min_distance_m_ || distance > max_distance_m_) {
          continue;
        }

        const double xc = rotation_camera_lidar_.at<double>(0, 0) * x +
                          rotation_camera_lidar_.at<double>(0, 1) * y +
                          rotation_camera_lidar_.at<double>(0, 2) * z +
                          translation_camera_lidar_.at<double>(0, 0);
        const double yc = rotation_camera_lidar_.at<double>(1, 0) * x +
                          rotation_camera_lidar_.at<double>(1, 1) * y +
                          rotation_camera_lidar_.at<double>(1, 2) * z +
                          translation_camera_lidar_.at<double>(1, 0);
        const double zc = rotation_camera_lidar_.at<double>(2, 0) * x +
                          rotation_camera_lidar_.at<double>(2, 1) * y +
                          rotation_camera_lidar_.at<double>(2, 2) * z +
                          translation_camera_lidar_.at<double>(2, 0);
        if (!std::isfinite(xc) || !std::isfinite(yc) || !std::isfinite(zc) || zc <= 0.0) {
          continue;
        }

        const int pixel_x = static_cast<int>(std::lround(fx * (xc / zc) + cx));
        const int pixel_y = static_cast<int>(std::lround(fy * (yc / zc) + cy));
        const bool inside = pixel_x >= 0 &&
                            pixel_x < undistorted_image.cols &&
                            pixel_y >= 0 &&
                            pixel_y < undistorted_image.rows;

        if (only_publish_colored_points_ && !inside) {
          continue;
        }

        const cv::Vec3b bgr = inside ? undistorted_image.at<cv::Vec3b>(pixel_y, pixel_x) : default_bgr_;
        if (publish_points_in_camera_frame_) {
          xyz_out.emplace_back(static_cast<float>(xc), static_cast<float>(yc), static_cast<float>(zc));
        } else {
          xyz_out.emplace_back(x, y, z);
        }
        if (has_intensity) {
          intensity_out.push_back(intensity);
        }
        rgb_out.push_back(packRgbFloat(bgr[0], bgr[1], bgr[2]));
      }

      if (xyz_out.empty()) {
        ROS_WARN_THROTTLE(5.0, "No LiDAR points landed inside the camera image.");
        return;
      }

      modifier.resize(xyz_out.size());
      output_cloud_.header = cloud_msg->header;
      if (!output_frame_.empty()) {
        output_cloud_.header.frame_id = output_frame_;
      } else if (publish_points_in_camera_frame_) {
        output_cloud_.header.frame_id = camera_frame_;
      }
      output_cloud_.height = 1;
      output_cloud_.width = static_cast<std::uint32_t>(xyz_out.size());
      output_cloud_.is_dense = false;

      sensor_msgs::PointCloud2Iterator<float> out_x(output_cloud_, "x");
      sensor_msgs::PointCloud2Iterator<float> out_y(output_cloud_, "y");
      sensor_msgs::PointCloud2Iterator<float> out_z(output_cloud_, "z");
      std::unique_ptr<sensor_msgs::PointCloud2Iterator<float>> out_intensity;
      if (has_intensity) {
        out_intensity = std::make_unique<sensor_msgs::PointCloud2Iterator<float>>(output_cloud_, "intensity");
      }
      sensor_msgs::PointCloud2Iterator<float> out_rgb(output_cloud_, "rgb");

      for (std::size_t i = 0; i < xyz_out.size(); ++i, ++out_x, ++out_y, ++out_z, ++out_rgb) {
        *out_x = xyz_out[i].x;
        *out_y = xyz_out[i].y;
        *out_z = xyz_out[i].z;
        if (has_intensity) {
          **out_intensity = intensity_out[i];
          ++(*out_intensity);
        }
        *out_rgb = rgb_out[i];
      }

      cloud_pub_.publish(output_cloud_);
    } catch (const std::exception& exc) {
      ROS_ERROR_THROTTLE(2.0, "lidar_camera_colorizer C++ node failed: %s", exc.what());
    }
  }

  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  ros::Subscriber image_sub_;
  ros::Subscriber cloud_sub_;
  ros::Publisher cloud_pub_;

  std::mutex image_mutex_;
  std::deque<BufferedImage> image_buffer_;

  std::string camera_frame_;
  std::string output_frame_;
  bool publish_points_in_camera_frame_{false};
  int image_queue_size_{1};
  int pointcloud_queue_size_{1};
  int image_buffer_size_{20};
  double max_pair_time_diff_{0.08};
  double undistort_alpha_{0.0};
  bool crop_to_valid_roi_{false};
  double min_distance_m_{0.3};
  double max_distance_m_{120.0};
  bool only_publish_colored_points_{true};

  int image_width_{0};
  int image_height_{0};
  cv::Mat camera_matrix_;
  cv::Mat dist_coeffs_;
  cv::Mat undistort_camera_matrix_;
  cv::Mat projection_camera_matrix_;
  cv::Rect valid_roi_;
  cv::Mat undistort_map1_;
  cv::Mat undistort_map2_;
  cv::Mat transform_camera_lidar_;
  cv::Mat rotation_camera_lidar_;
  cv::Mat translation_camera_lidar_;
  cv::Vec3b default_bgr_{80, 80, 80};
  sensor_msgs::PointCloud2 output_cloud_;
};

int main(int argc, char** argv)
{
  ros::init(argc, argv, "lidar_camera_colorizer");
  try {
    LidarCameraColorizer node;
    ros::spin();
  } catch (const std::exception& exc) {
    ROS_FATAL("Failed to start lidar_camera_colorizer: %s", exc.what());
    return 1;
  }
  return 0;
}
