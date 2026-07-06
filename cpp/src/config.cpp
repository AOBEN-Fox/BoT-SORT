#include "botsort/config.hpp"

#include <stdexcept>

namespace botsort {

static void validate_unit_interval(float value, const char* name) {
    if (value < 0.0F || value > 1.0F) {
        throw std::invalid_argument(name);
    }
}

void validate_config(const TrackerConfig& cfg) {
    validate_unit_interval(cfg.track_low_thresh, "track_low_thresh");
    validate_unit_interval(cfg.track_high_thresh, "track_high_thresh");
    validate_unit_interval(cfg.new_track_thresh, "new_track_thresh");
    validate_unit_interval(cfg.match_thresh, "match_thresh");
    validate_unit_interval(cfg.track_thresh, "track_thresh");
    if (cfg.frame_rate <= 0) {
        throw std::invalid_argument("frame_rate");
    }
    if (cfg.track_buffer < 0) {
        throw std::invalid_argument("track_buffer");
    }
    if (cfg.gmc_downscale <= 0) {
        throw std::invalid_argument("gmc_downscale");
    }
}

}  // namespace botsort
