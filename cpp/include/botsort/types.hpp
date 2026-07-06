#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace botsort {

enum class TrackState : std::uint8_t {
    kUntracked = 0,
    kNew = 1,
    kMatched = 2,
};

struct Detection {
    float x1 = 0.0F;
    float y1 = 0.0F;
    float x2 = 0.0F;
    float y2 = 0.0F;
    float score = 0.0F;
    int class_id = -1;
    std::string class_name;
    int input_index = -1;
    int track_id = -1;
    TrackState track_state = TrackState::kUntracked;
    bool occluded = false;
};

using FrameDetections = std::vector<Detection>;

struct FrameImageView {
    const std::uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
    std::size_t stride = 0;
};

struct DebugStats {
    int frame_id = 0;
    int input_count = 0;
    int filtered_count = 0;
    int high_count = 0;
    int low_count = 0;
    int matched_first_stage = 0;
    int matched_second_stage = 0;
    int new_tracks = 0;
    int lost_tracks = 0;
    int removed_tracks = 0;
    bool gmc_applied = false;
    bool gmc_fallback_identity = false;
};

struct UpdateResult {
    FrameDetections detections;
    DebugStats stats;
};

}  // namespace botsort
