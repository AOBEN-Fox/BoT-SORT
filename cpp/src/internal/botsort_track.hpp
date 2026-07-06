#pragma once

#include "botsort_kalman.hpp"

namespace botsort::internal {

enum class LifecycleState { kNew, kTracked, kLost, kRemoved };

struct Track {
    int track_id = -1;
    int class_id = -1;
    int frame_id = 0;
    int start_frame = 0;
    bool is_activated = false;
    LifecycleState state = LifecycleState::kNew;
    KalmanState kf_state{};
};

}  // namespace botsort::internal
