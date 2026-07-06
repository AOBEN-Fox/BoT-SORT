#pragma once

#include "botsort/config.hpp"
#include "botsort/types.hpp"

#include <memory>

namespace botsort {

class BoTSortTracker {
public:
    explicit BoTSortTracker(TrackerConfig config);
    ~BoTSortTracker();
    BoTSortTracker(BoTSortTracker&&) noexcept;
    BoTSortTracker& operator=(BoTSortTracker&&) noexcept;
    BoTSortTracker(const BoTSortTracker&) = delete;
    BoTSortTracker& operator=(const BoTSortTracker&) = delete;

    UpdateResult update(const FrameDetections& detections);
    UpdateResult update(const FrameDetections& detections, const FrameImageView& frame_bgr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace botsort
