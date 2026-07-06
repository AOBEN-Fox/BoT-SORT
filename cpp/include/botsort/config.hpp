#pragma once

#include <cstdint>

namespace botsort {

enum class GmcMethod : std::uint8_t {
    kNone = 0,
    kSparseOptFlow = 1,
};

struct TrackerConfig {
    float track_low_thresh = 0.1F;
    float track_high_thresh = 0.6F;
    float new_track_thresh = 0.7F;
    float match_thresh = 0.8F;
    float track_thresh = 0.5F;
    int track_buffer = 30;
    int frame_rate = 30;
    int gmc_downscale = 2;
    bool enable_score_fuse = true;
    bool enable_class_constraint = true;
    GmcMethod gmc_method = GmcMethod::kSparseOptFlow;
};

void validate_config(const TrackerConfig& cfg);

}  // namespace botsort
