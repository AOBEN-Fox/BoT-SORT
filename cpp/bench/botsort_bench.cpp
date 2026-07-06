#include "botsort/config.hpp"
#include "botsort/tracker.hpp"
#include "botsort/types.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

botsort::Detection make_det(float cx, float cy, float w, float h, float score, int class_id) {
    botsort::Detection d{};
    d.x1 = cx - w * 0.5F;
    d.y1 = cy - h * 0.5F;
    d.x2 = cx + w * 0.5F;
    d.y2 = cy + h * 0.5F;
    d.score = score;
    d.class_id = class_id;
    return d;
}

cv::Mat make_base_frame() {
    cv::Mat base_gray(480, 640, CV_8UC1);
    cv::RNG rng(12345);
    rng.fill(base_gray, cv::RNG::UNIFORM, 0, 255);
    cv::Mat base;
    cv::cvtColor(base_gray, base, cv::COLOR_GRAY2BGR);
    return base;
}

cv::Mat shifted_frame(const cv::Mat& base, int shift_x) {
    cv::Mat shifted;
    const cv::Mat affine = (cv::Mat_<double>(2, 3) << 1.0, 0.0, shift_x, 0.0, 1.0, 0.0);
    cv::warpAffine(base, shifted, affine, base.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    return shifted;
}

botsort::FrameImageView view_of(const cv::Mat& frame) {
    botsort::FrameImageView view{};
    view.data = frame.ptr<std::uint8_t>();
    view.width = frame.cols;
    view.height = frame.rows;
    view.stride = static_cast<std::size_t>(frame.step);
    return view;
}

std::vector<botsort::FrameDetections> make_sequence(int objects, int frames) {
    std::vector<botsort::FrameDetections> seq;
    seq.reserve(frames);
    for (int f = 0; f < frames; ++f) {
        botsort::FrameDetections dets;
        dets.reserve(objects);
        for (int i = 0; i < objects; ++i) {
            const int row = i / 10;
            const int col = i % 10;
            const float base_x = 40.0F + static_cast<float>(col) * 55.0F;
            const float base_y = 50.0F + static_cast<float>(row) * 70.0F;
            const float cx = base_x + static_cast<float>(f) * (1.5F + 0.03F * static_cast<float>(i));
            const float cy = base_y + ((i % 2 == 0) ? 0.4F * static_cast<float>(f) : -0.2F * static_cast<float>(f));
            const float w = 24.0F + static_cast<float>(i % 3);
            const float h = 48.0F + static_cast<float>(i % 5);
            const float score = (f % 7 == 3 && i % 6 == 0) ? 0.28F : 0.93F;
            dets.push_back(make_det(cx, cy, w, h, score, 1));
        }
        seq.push_back(std::move(dets));
    }
    return seq;
}

void run_case(int objects, bool use_gmc) {
    botsort::TrackerConfig cfg{};
    cfg.enable_score_fuse = false;
    cfg.track_high_thresh = 0.6F;
    cfg.track_low_thresh = 0.1F;
    cfg.match_thresh = 0.8F;
    cfg.gmc_method = use_gmc ? botsort::GmcMethod::kSparseOptFlow : botsort::GmcMethod::kNone;

    botsort::BoTSortTracker tracker(cfg);
    constexpr int kFrames = 240;
    const auto seq = make_sequence(objects, kFrames);
    const cv::Mat base = make_base_frame();

    const auto start = std::chrono::steady_clock::now();
    std::size_t output_count = 0;
    for (int f = 0; f < kFrames; ++f) {
        if (use_gmc) {
            cv::Mat frame = shifted_frame(base, f % 9);
            auto result = tracker.update(seq[f], view_of(frame));
            output_count += result.detections.size();
        } else {
            auto result = tracker.update(seq[f]);
            output_count += result.detections.size();
        }
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const double total_ms = std::chrono::duration<double, std::milli>(elapsed).count();
    const double avg_ms = total_ms / static_cast<double>(kFrames);
    const double fps = 1000.0 / avg_ms;

    std::cout << "objects=" << std::setw(2) << objects
              << " mode=" << (use_gmc ? "gmc-on " : "gmc-off")
              << " avg_ms=" << std::fixed << std::setprecision(3) << avg_ms
              << " fps=" << std::fixed << std::setprecision(1) << fps
              << " outputs=" << output_count << '\n';
}

}  // namespace

int main() {
    for (int objects : {10, 30, 50}) {
        run_case(objects, false);
    }
    for (int objects : {10, 30, 50}) {
        run_case(objects, true);
    }
    return 0;
}
