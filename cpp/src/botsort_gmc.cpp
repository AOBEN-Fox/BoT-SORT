#include "internal/botsort_gmc.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace botsort::internal {

GmcEstimator::GmcEstimator(int downscale) : downscale_(downscale) {}

void GmcEstimator::reset() {
    initialized_ = false;
    prev_gray_.release();
    prev_points_.clear();
}

cv::Mat GmcEstimator::apply(const cv::Mat& frame_bgr) {
    cv::Mat gray;
    cv::cvtColor(frame_bgr, gray, cv::COLOR_BGR2GRAY);
    if (downscale_ > 1) {
        cv::resize(gray, gray, cv::Size(gray.cols / downscale_, gray.rows / downscale_));
    }

    cv::Mat warp = cv::Mat::eye(2, 3, CV_64F);
    std::vector<cv::Point2f> curr_points;
    cv::goodFeaturesToTrack(gray, curr_points, 1000, 0.01, 1.0);

    if (initialized_ && prev_gray_.size() != gray.size()) {
        prev_gray_ = gray.clone();
        prev_points_ = curr_points;
        return warp;
    }

    if (!initialized_) {
        prev_gray_ = gray.clone();
        prev_points_ = curr_points;
        initialized_ = true;
        return warp;
    }

    if (prev_points_.size() < 5 || curr_points.size() < 5) {
        prev_gray_ = gray.clone();
        prev_points_ = curr_points;
        return warp;
    }

    std::vector<cv::Point2f> next_points;
    std::vector<unsigned char> status;
    std::vector<float> err;
    cv::calcOpticalFlowPyrLK(prev_gray_, gray, prev_points_, next_points, status, err);
    std::vector<cv::Point2f> src;
    std::vector<cv::Point2f> dst;
    for (std::size_t i = 0; i < status.size(); ++i) {
        if (status[i]) {
            src.push_back(prev_points_[i]);
            dst.push_back(next_points[i]);
        }
    }
    if (src.size() >= 5) {
        const cv::Mat affine = cv::estimateAffinePartial2D(src, dst);
        if (!affine.empty()) {
            warp = affine;
            if (downscale_ > 1) {
                warp.at<double>(0, 2) *= downscale_;
                warp.at<double>(1, 2) *= downscale_;
            }
        }
    }

    prev_gray_ = gray.clone();
    prev_points_ = curr_points;
    return warp;
}

}  // namespace botsort::internal
