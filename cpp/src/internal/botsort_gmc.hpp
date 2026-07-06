#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace botsort::internal {

class GmcEstimator {
public:
    explicit GmcEstimator(int downscale);
    cv::Mat apply(const cv::Mat& frame_bgr);
    void reset();

private:
    int downscale_;
    bool initialized_ = false;
    cv::Mat prev_gray_;
    std::vector<cv::Point2f> prev_points_;
};

}  // namespace botsort::internal
