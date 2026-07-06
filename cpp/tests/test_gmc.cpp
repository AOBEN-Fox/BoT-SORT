#include "src/internal/botsort_gmc.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <stdexcept>

static void expect_first_frame_identity() {
    botsort::internal::GmcEstimator gmc(2);
    cv::Mat frame(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
    const auto warp = gmc.apply(frame);
    if (warp.at<double>(0, 0) != 1.0 || warp.at<double>(1, 1) != 1.0) {
        throw std::runtime_error("first frame should return identity");
    }
}

static void expect_translation_or_identity_fallback() {
    botsort::internal::GmcEstimator gmc(2);
    cv::Mat base_gray(80, 140, CV_8UC1);
    cv::RNG rng(12345);
    rng.fill(base_gray, cv::RNG::UNIFORM, 0, 255);
    cv::Mat frame_a;
    cv::cvtColor(base_gray, frame_a, cv::COLOR_GRAY2BGR);
    cv::Mat frame_b;
    const cv::Mat affine = (cv::Mat_<double>(2, 3) << 1.0, 0.0, 4.0, 0.0, 1.0, 0.0);
    cv::warpAffine(frame_a, frame_b, affine, frame_a.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    (void)gmc.apply(frame_a);
    const auto warp = gmc.apply(frame_b);
    if (warp.cols != 3 || warp.rows != 2) {
        throw std::runtime_error("warp should stay 2x3");
    }
    if (std::abs(warp.at<double>(0, 2) - 4.0) > 1.0) {
        throw std::runtime_error("downscaled GMC should rescale translation back to image coordinates");
    }
}


static cv::Mat make_feature_frame(int width, int height, int shift_x) {
    cv::Mat base_gray(height, width, CV_8UC1);
    cv::RNG rng(12345);
    rng.fill(base_gray, cv::RNG::UNIFORM, 0, 255);
    cv::Mat base;
    cv::cvtColor(base_gray, base, cv::COLOR_GRAY2BGR);
    cv::Mat shifted;
    const cv::Mat affine = (cv::Mat_<double>(2, 3) << 1.0, 0.0, shift_x, 0.0, 1.0, 0.0);
    cv::warpAffine(base, shifted, affine, base.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    return shifted;
}

static void expect_reset_discards_stale_history() {
    botsort::internal::GmcEstimator gmc(2);
    const cv::Mat frame_a = make_feature_frame(140, 80, 0);
    const cv::Mat frame_b = make_feature_frame(140, 80, 4);
    (void)gmc.apply(frame_a);
    gmc.reset();
    const auto warp = gmc.apply(frame_b);
    if (std::abs(warp.at<double>(0, 2)) > 0.25) {
        throw std::runtime_error("reset should force the next frame to reinitialize and return identity");
    }
}

static void expect_size_change_reinitializes_history() {
    botsort::internal::GmcEstimator gmc(2);
    const cv::Mat frame_a = make_feature_frame(140, 80, 0);
    const cv::Mat frame_b = make_feature_frame(120, 72, 4);
    (void)gmc.apply(frame_a);
    const auto warp = gmc.apply(frame_b);
    if (std::abs(warp.at<double>(0, 2)) > 0.25 || std::abs(warp.at<double>(1, 2)) > 0.25) {
        throw std::runtime_error("size change should reinitialize GMC instead of using stale optical-flow history");
    }
}

int main() {
    expect_first_frame_identity();
    expect_translation_or_identity_fallback();
    expect_reset_discards_stale_history();
    expect_size_change_reinitializes_history();
    return 0;
}
