#include "botsort/config.hpp"
#include "botsort/tracker.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <string>

using json = nlohmann::json;

namespace {

botsort::Detection parse_detection(const json& item) {
    botsort::Detection det{};
    det.x1 = item.at("x1").get<float>();
    det.y1 = item.at("y1").get<float>();
    det.x2 = item.at("x2").get<float>();
    det.y2 = item.at("y2").get<float>();
    det.score = item.at("score").get<float>();
    det.class_id = item.value("class_id", -1);
    det.class_name = item.value("class_name", std::string{});
    return det;
}

botsort::TrackerConfig parse_config(const json& cfg_json) {
    botsort::TrackerConfig cfg{};
    cfg.track_low_thresh = cfg_json.value("track_low_thresh", cfg.track_low_thresh);
    cfg.track_high_thresh = cfg_json.value("track_high_thresh", cfg.track_high_thresh);
    cfg.new_track_thresh = cfg_json.value("new_track_thresh", cfg.new_track_thresh);
    cfg.match_thresh = cfg_json.value("match_thresh", cfg.match_thresh);
    cfg.track_thresh = cfg_json.value("track_thresh", cfg.track_thresh);
    cfg.track_buffer = cfg_json.value("track_buffer", cfg.track_buffer);
    cfg.frame_rate = cfg_json.value("frame_rate", cfg.frame_rate);
    cfg.gmc_downscale = cfg_json.value("gmc_downscale", cfg.gmc_downscale);
    cfg.enable_score_fuse = cfg_json.value("enable_score_fuse", cfg.enable_score_fuse);
    cfg.enable_class_constraint = cfg_json.value("enable_class_constraint", cfg.enable_class_constraint);

    const std::string gmc_method = cfg_json.value("gmc_method", std::string{"sparse-opt-flow"});
    cfg.gmc_method = gmc_method == "none" ? botsort::GmcMethod::kNone : botsort::GmcMethod::kSparseOptFlow;
    return cfg;
}

botsort::FrameImageView make_view(const cv::Mat& frame) {
    botsort::FrameImageView view{};
    view.data = frame.ptr<std::uint8_t>();
    view.width = frame.cols;
    view.height = frame.rows;
    view.stride = static_cast<std::size_t>(frame.step);
    return view;
}

void print_result(std::size_t frame_index, const botsort::UpdateResult& result) {
    for (std::size_t i = 0; i < result.detections.size(); ++i) {
        const auto& det = result.detections[i];
        const char* state = det.track_state == botsort::TrackState::kNew
            ? "NEW"
            : (det.track_state == botsort::TrackState::kMatched ? "MATCHED" : "UNTRACKED");
        std::cout << "frame=" << frame_index
                  << " det=" << i
                  << " track_id=" << det.track_id
                  << " state=" << state
                  << " occluded=" << (det.occluded ? 1 : 0)
                  << " class_id=" << det.class_id
                  << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: botsort_cli <frames.json>\n";
        return 1;
    }

    const std::filesystem::path input_path(argv[1]);
    std::ifstream input(input_path);
    if (!input) {
        std::cerr << "failed to open input\n";
        return 1;
    }

    json root;
    input >> root;

    const bool object_format = root.is_object();
    const json& frames = object_format ? root.at("frames") : root;
    const botsort::TrackerConfig cfg = object_format && root.contains("config")
        ? parse_config(root.at("config"))
        : botsort::TrackerConfig{};

    botsort::BoTSortTracker tracker(cfg);

    for (std::size_t frame_index = 0; frame_index < frames.size(); ++frame_index) {
        const auto& frame = frames.at(frame_index);
        const json& det_items = frame.is_object() ? frame.at("detections") : frame;

        botsort::FrameDetections detections;
        detections.reserve(det_items.size());
        for (const auto& item : det_items) {
            detections.push_back(parse_detection(item));
        }

        if (frame.is_object() && frame.contains("image")) {
            const std::filesystem::path image_path = input_path.parent_path() / frame.at("image").get<std::string>();
            const cv::Mat image = cv::imread(image_path.string(), cv::IMREAD_COLOR);
            if (image.empty()) {
                std::cerr << "failed to read image: " << image_path.string() << "\n";
                return 1;
            }
            print_result(frame_index, tracker.update(detections, make_view(image)));
        } else {
            print_result(frame_index, tracker.update(detections));
        }
    }

    return 0;
}
