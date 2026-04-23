#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <deque>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/select.h>
#include <sys/stat.h>
#include <termios.h>
#include <thread>
#include <unistd.h>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgcodecs.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl_conversions/pcl_conversions.h>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/image_encodings.h>

namespace
{

bool ensureDirectory(const std::string& path)
{
  if (path.empty())
  {
    return false;
  }

  std::string current;
  if (path.front() == '/')
  {
    current = "/";
  }

  std::stringstream ss(path);
  std::string segment;
  while (std::getline(ss, segment, '/'))
  {
    if (segment.empty())
    {
      continue;
    }

    if (!current.empty() && current.back() != '/')
    {
      current += "/";
    }
    current += segment;

    if (::mkdir(current.c_str(), 0755) != 0 && errno != EEXIST)
    {
      ROS_ERROR("Failed to create directory '%s': %s", current.c_str(), std::strerror(errno));
      return false;
    }
  }

  return true;
}

std::string stampToString(const ros::Time& stamp)
{
  std::ostringstream oss;
  oss << stamp.sec << "_" << std::setw(9) << std::setfill('0') << stamp.nsec;
  return oss.str();
}

class TerminalGuard
{
public:
  TerminalGuard()
    : active_(false)
  {
    if (!::isatty(STDIN_FILENO))
    {
      ROS_WARN("STDIN is not a TTY. Keyboard capture is disabled.");
      return;
    }

    if (::tcgetattr(STDIN_FILENO, &original_) != 0)
    {
      ROS_WARN("Failed to read terminal attributes. Keyboard capture is disabled.");
      return;
    }

    termios raw = original_;
    raw.c_lflag &= static_cast<unsigned>(~(ICANON | ECHO));
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0)
    {
      ROS_WARN("Failed to switch terminal to raw mode. Keyboard capture is disabled.");
      return;
    }

    active_ = true;
  }

  ~TerminalGuard()
  {
    if (active_)
    {
      ::tcsetattr(STDIN_FILENO, TCSANOW, &original_);
    }
  }

  bool active() const
  {
    return active_;
  }

private:
  termios original_{};
  bool active_;
};

class CaptureNode
{
public:
  CaptureNode()
    : nh_(),
      pnh_("~")
  {
    save_dir_ = pnh_.param<std::string>("save_dir", "/tmp/lidar_camera_capture_data");
    pointcloud_topic_ = pnh_.param<std::string>("pointcloud_topic", "/rslidar_points");
    image_topic_ = pnh_.param<std::string>("image_topic", "/image_raw");
    const int queue_size = pnh_.param("subscriber_queue_size", 10);
    buffer_size_ = static_cast<std::size_t>(pnh_.param("buffer_size", 50));
    max_pair_dt_sec_ = pnh_.param("max_pair_dt", 0.2);

    if (!ensureDirectory(save_dir_))
    {
      throw std::runtime_error("Failed to create save_dir: " + save_dir_);
    }

    cloud_sub_ = nh_.subscribe(pointcloud_topic_, queue_size, &CaptureNode::cloudCallback, this);
    image_sub_ = nh_.subscribe(image_topic_, queue_size, &CaptureNode::imageCallback, this);

    terminal_guard_.reset(new TerminalGuard());
    keyboard_enabled_ = terminal_guard_->active();
    keyboard_thread_ = std::thread(&CaptureNode::keyboardLoop, this);

    ROS_INFO("Capture node ready.");
    ROS_INFO("PointCloud topic: %s", pointcloud_topic_.c_str());
    ROS_INFO("Image topic: %s", image_topic_.c_str());
    ROS_INFO("Save dir: %s", save_dir_.c_str());
    ROS_INFO("Pairing mode: nearest receive-time match, max dt = %.3f sec", max_pair_dt_sec_);
    if (keyboard_enabled_)
    {
      ROS_INFO("Press any key to save the best matched cloud/image pair. Press q to quit.");
    }
    else
    {
      ROS_WARN("Keyboard input unavailable. Run this node in a terminal to use key-triggered capture.");
    }
  }

  ~CaptureNode()
  {
    running_ = false;
    if (keyboard_thread_.joinable())
    {
      keyboard_thread_.join();
    }
  }

private:
  struct TimedCloud
  {
    sensor_msgs::PointCloud2ConstPtr msg;
    ros::Time receive_time;
  };

  struct TimedImage
  {
    sensor_msgs::ImageConstPtr msg;
    ros::Time receive_time;
  };

  void cloudCallback(const sensor_msgs::PointCloud2ConstPtr& cloud_msg)
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    cloud_buffer_.push_back({cloud_msg, ros::Time::now()});
    trimBuffer(cloud_buffer_);
  }

  void imageCallback(const sensor_msgs::ImageConstPtr& image_msg)
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    image_buffer_.push_back({image_msg, ros::Time::now()});
    trimBuffer(image_buffer_);
  }

  template <typename T>
  void trimBuffer(std::deque<T>& buffer)
  {
    while (buffer.size() > buffer_size_)
    {
      buffer.pop_front();
    }
  }

  void keyboardLoop()
  {
    while (running_ && ros::ok())
    {
      if (!keyboard_enabled_)
      {
        ::usleep(200000);
        continue;
      }

      fd_set readfds;
      FD_ZERO(&readfds);
      FD_SET(STDIN_FILENO, &readfds);

      timeval timeout;
      timeout.tv_sec = 0;
      timeout.tv_usec = 200000;

      const int ret = ::select(STDIN_FILENO + 1, &readfds, nullptr, nullptr, &timeout);
      if (ret <= 0 || !FD_ISSET(STDIN_FILENO, &readfds))
      {
        continue;
      }

      char ch = 0;
      if (::read(STDIN_FILENO, &ch, 1) <= 0)
      {
        continue;
      }

      if (ch == 'q' || ch == 'Q')
      {
        ROS_INFO("Quit requested from keyboard.");
        ros::shutdown();
        return;
      }

      saveLatestPair();
    }
  }

  void saveLatestPair()
  {
    TimedCloud selected_cloud;
    TimedImage selected_image;
    bool found_pair = false;
    double best_dt_sec = std::numeric_limits<double>::max();

    {
      std::lock_guard<std::mutex> lock(data_mutex_);
      if (cloud_buffer_.empty() || image_buffer_.empty())
      {
        ROS_WARN("No cloud/image data received yet.");
        return;
      }

      for (const auto& cloud : cloud_buffer_)
      {
        for (const auto& image : image_buffer_)
        {
          const double dt_sec = std::abs((cloud.receive_time - image.receive_time).toSec());
          if (dt_sec < best_dt_sec)
          {
            best_dt_sec = dt_sec;
            selected_cloud = cloud;
            selected_image = image;
            found_pair = true;
          }
        }
      }
    }

    if (!found_pair)
    {
      ROS_WARN("No cloud/image pair candidate found.");
      return;
    }

    if (best_dt_sec > max_pair_dt_sec_)
    {
      ROS_WARN("Best cloud/image receive-time gap is %.6f sec, larger than max_pair_dt %.6f sec.",
               best_dt_sec, max_pair_dt_sec_);
      return;
    }

    pcl::PointCloud<pcl::PointXYZI> cloud_xyzi;
    pcl::PointCloud<pcl::PointXYZ> cloud_xyz;
    bool pcd_saved = false;

    const std::string stamp_str = stampToString(ros::Time::now());
    const std::string cloud_path = save_dir_ + "/cloud_" + stamp_str + ".pcd";
    const std::string image_path = save_dir_ + "/image_" + stamp_str + ".png";
    const std::string meta_path = save_dir_ + "/meta_" + stamp_str + ".txt";

    pcl::fromROSMsg(*selected_cloud.msg, cloud_xyzi);
    if (!cloud_xyzi.empty())
    {
      if (pcl::io::savePCDFileBinary(cloud_path, cloud_xyzi) == 0)
      {
        pcd_saved = true;
      }
    }

    if (!pcd_saved)
    {
      pcl::fromROSMsg(*selected_cloud.msg, cloud_xyz);
      if (cloud_xyz.empty() || pcl::io::savePCDFileBinary(cloud_path, cloud_xyz) != 0)
      {
        ROS_ERROR("Failed to save point cloud to %s", cloud_path.c_str());
        return;
      }
    }

    cv_bridge::CvImageConstPtr cv_ptr;
    try
    {
      const std::string& encoding = selected_image.msg->encoding;
      if (encoding == sensor_msgs::image_encodings::MONO8 ||
          encoding == sensor_msgs::image_encodings::TYPE_8UC1)
      {
        cv_ptr = cv_bridge::toCvCopy(selected_image.msg, sensor_msgs::image_encodings::MONO8);
      }
      else
      {
        cv_ptr = cv_bridge::toCvCopy(selected_image.msg, sensor_msgs::image_encodings::BGR8);
      }
    }
    catch (const cv_bridge::Exception& ex)
    {
      ROS_ERROR("cv_bridge conversion failed: %s", ex.what());
      return;
    }

    try
    {
      cv::imwrite(image_path, cv_ptr->image);
    }
    catch (const cv::Exception& ex)
    {
      ROS_ERROR("Failed to save image to %s: %s", image_path.c_str(), ex.what());
      return;
    }

    std::FILE* meta_file = std::fopen(meta_path.c_str(), "w");
    if (meta_file != nullptr)
    {
      std::fprintf(meta_file, "cloud_topic=%s\n", pointcloud_topic_.c_str());
      std::fprintf(meta_file, "image_topic=%s\n", image_topic_.c_str());
      std::fprintf(meta_file, "cloud_header_stamp=%.9f\n", selected_cloud.msg->header.stamp.toSec());
      std::fprintf(meta_file, "image_header_stamp=%.9f\n", selected_image.msg->header.stamp.toSec());
      std::fprintf(meta_file, "cloud_receive_time=%.9f\n", selected_cloud.receive_time.toSec());
      std::fprintf(meta_file, "image_receive_time=%.9f\n", selected_image.receive_time.toSec());
      std::fprintf(meta_file, "receive_time_gap=%.9f\n", best_dt_sec);
      std::fprintf(meta_file, "cloud_frame_id=%s\n", selected_cloud.msg->header.frame_id.c_str());
      std::fprintf(meta_file, "image_frame_id=%s\n", selected_image.msg->header.frame_id.c_str());
      std::fclose(meta_file);
    }
    else
    {
      ROS_WARN("Failed to save metadata to %s", meta_path.c_str());
    }

    ROS_INFO("Saved synchronized sample:");
    ROS_INFO("  cloud: %s", cloud_path.c_str());
    ROS_INFO("  image: %s", image_path.c_str());
    ROS_INFO("  meta:  %s", meta_path.c_str());
    ROS_INFO("  |t_receive_cloud - t_receive_image| = %.6f sec", best_dt_sec);
  }

  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  ros::Subscriber cloud_sub_;
  ros::Subscriber image_sub_;

  std::string save_dir_;
  std::string pointcloud_topic_;
  std::string image_topic_;
  std::size_t buffer_size_{50};
  double max_pair_dt_sec_{0.2};
  std::mutex data_mutex_;
  std::deque<TimedCloud> cloud_buffer_;
  std::deque<TimedImage> image_buffer_;

  std::atomic<bool> running_{true};
  bool keyboard_enabled_{false};
  std::unique_ptr<TerminalGuard> terminal_guard_;
  std::thread keyboard_thread_;
};

}  // namespace

int main(int argc, char** argv)
{
  ros::init(argc, argv, "lidar_camera_capture_node");

  try
  {
    CaptureNode node;
    ros::spin();
  }
  catch (const std::exception& ex)
  {
    ROS_FATAL("%s", ex.what());
    return 1;
  }

  return 0;
}
