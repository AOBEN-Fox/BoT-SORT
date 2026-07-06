#include "botsort/config.hpp"

#include <stdexcept>

static void expect_throw() {
    botsort::TrackerConfig cfg;
    cfg.track_low_thresh = 1.2F;
    bool thrown = false;
    try {
        botsort::validate_config(cfg);
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    if (!thrown) {
        throw std::runtime_error("validate_config should reject thresholds outside [0, 1]");
    }
}

static void expect_defaults() {
    const botsort::TrackerConfig cfg{};
    if (cfg.track_low_thresh != 0.1F) throw std::runtime_error("unexpected track_low_thresh default");
    if (cfg.track_high_thresh != 0.6F) throw std::runtime_error("unexpected track_high_thresh default");
    if (cfg.new_track_thresh != 0.7F) throw std::runtime_error("unexpected new_track_thresh default");
    if (cfg.match_thresh != 0.8F) throw std::runtime_error("unexpected match_thresh default");
}

int main() {
    expect_throw();
    expect_defaults();
    return 0;
}
