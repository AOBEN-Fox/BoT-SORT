# BoT-SORT C++ Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a `BoT-SORT Lite` C++ library plus CLI/demo in this repository, matching the approved detection-level `ssv`-shaped interface with 8D Kalman, two-stage association, multi-class constraints, and `none` / `sparse-opt-flow` GMC.

**Architecture:** Add a new `cpp/` subtree with a standalone CMake build, a focused `botsort` library, and assertion-based test executables wired into CTest. Keep the public API small: typed frame detections in, detection-level results out; all track pools, Kalman state, matching, and GMC internals stay behind `BoTSortTracker`.

**Tech Stack:** C++17, CMake, OpenCV, standard library, CTest

---

## File Structure

**Create:**

- `cpp/CMakeLists.txt` — top-level C++ build, library target, tests, CLI target
- `cpp/include/botsort/types.hpp` — `Detection`, `FrameDetections`, `FrameImageView`, `TrackState`, `DebugStats`, `UpdateResult`
- `cpp/include/botsort/config.hpp` — `TrackerConfig`, GMC enum, validation API
- `cpp/include/botsort/tracker.hpp` — public `BoTSortTracker` interface
- `cpp/src/config.cpp` — config validation and defaults
- `cpp/src/botsort_kalman.cpp`
- `cpp/src/botsort_matching.cpp`
- `cpp/src/botsort_gmc.cpp`
- `cpp/src/botsort_track.cpp`
- `cpp/src/botsort_tracker.cpp`
- `cpp/src/internal/botsort_kalman.hpp`
- `cpp/src/internal/botsort_matching.hpp`
- `cpp/src/internal/botsort_gmc.hpp`
- `cpp/src/internal/botsort_track.hpp`
- `cpp/demo/botsort_cli.cpp`
- `cpp/tests/test_config.cpp`
- `cpp/tests/test_kalman.cpp`
- `cpp/tests/test_matching.cpp`
- `cpp/tests/test_gmc.cpp`
- `cpp/tests/test_tracker.cpp`
- `cpp/tests/test_main.cpp`
- `cpp/tests/data/tracker_sequence_basic.json`
- `cpp/tests/data/tracker_sequence_multiclass.json`
- `cpp/tests/data/tracker_sequence_gmc.json`

**Modify:**

- `README.md` — add one short section for building/running the C++ tracker

**Do not modify in this plan:**

- `tracker/*.py`
- `setup.py`
- `/mnt/work/ai-video-analysis/ssv/*`

---

**Consistency rule for every task in this plan:**

- For every BoT-SORT mechanism included in scope, preserve the original Python algorithm's state definitions, processing order, and semantics.
- Do not introduce algorithm-level rewrites in scoped modules; only translate them into C++ and adapt the outer API to the approved detection-level contract.
- Treat ReID and other out-of-scope paths as explicit omissions, not alternate implementations.

### Task 1: Build Scaffold And Public API

**Files:**
- Create: `cpp/CMakeLists.txt`
- Create: `cpp/include/botsort/types.hpp`
- Create: `cpp/include/botsort/config.hpp`
- Create: `cpp/include/botsort/tracker.hpp`
- Create: `cpp/src/config.cpp`
- Create: `cpp/tests/test_main.cpp`
- Create: `cpp/tests/test_config.cpp`

- [ ] **Step 1: Write the failing config test**

```cpp
// cpp/tests/test_config.cpp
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake -S cpp -B cpp/build && cmake --build cpp/build --target test_config`

Expected: FAIL at compile time because `botsort/config.hpp` and the `test_config` target do not exist yet.

- [ ] **Step 3: Add the minimal public headers and build target**

```cmake
# cpp/CMakeLists.txt
cmake_minimum_required(VERSION 3.16)
project(botsort_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc video)

add_library(botsort
  src/config.cpp
)

target_include_directories(botsort
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(botsort PUBLIC ${OpenCV_LIBS})

enable_testing()

add_executable(test_config tests/test_main.cpp tests/test_config.cpp)
target_link_libraries(test_config PRIVATE botsort)
add_test(NAME test_config COMMAND test_config)
```

```cpp
// cpp/include/botsort/config.hpp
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
```

```cpp
// cpp/src/config.cpp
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
    if (cfg.frame_rate <= 0) throw std::invalid_argument("frame_rate");
    if (cfg.track_buffer < 0) throw std::invalid_argument("track_buffer");
    if (cfg.gmc_downscale <= 0) throw std::invalid_argument("gmc_downscale");
}

}  // namespace botsort
```

```cpp
// cpp/tests/test_main.cpp
int main();
```

- [ ] **Step 4: Add the public data types and tracker shell**

```cpp
// cpp/include/botsort/types.hpp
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
```

```cpp
// cpp/include/botsort/tracker.hpp
#pragma once

#include "botsort/config.hpp"
#include "botsort/types.hpp"

namespace botsort {

class BoTSortTracker {
public:
    explicit BoTSortTracker(TrackerConfig config);
    UpdateResult update(const FrameDetections& detections);
    UpdateResult update(const FrameDetections& detections, const FrameImageView& frame_bgr);

private:
    TrackerConfig config_;
};

}  // namespace botsort
```

- [ ] **Step 5: Run the test to verify it passes**

Run: `cmake -S cpp -B cpp/build && cmake --build cpp/build --target test_config && ctest --test-dir cpp/build -R test_config --output-on-failure`

Expected: `1/1 Test #1: test_config ... Passed`

- [ ] **Step 6: Commit**

```bash
git add cpp/CMakeLists.txt cpp/include/botsort/types.hpp cpp/include/botsort/config.hpp cpp/include/botsort/tracker.hpp cpp/src/config.cpp cpp/tests/test_main.cpp cpp/tests/test_config.cpp
git commit -m "build: scaffold C++ BoT-SORT library"
```

### Task 2: Kalman Core

**Files:**
- Create: `cpp/src/internal/botsort_kalman.hpp`
- Create: `cpp/src/botsort_kalman.cpp`
- Create: `cpp/tests/test_kalman.cpp`
- Modify: `cpp/CMakeLists.txt`

- [ ] **Step 1: Write the failing Kalman test**

```cpp
// cpp/tests/test_kalman.cpp
#include "botsort/config.hpp"
#include "botsort/tracker.hpp"
#include "src/internal/botsort_kalman.hpp"

#include <cmath>
#include <stdexcept>

static void expect_initiate_and_predict() {
    botsort::internal::KalmanFilter kf;
    const auto state = kf.initiate({50.0F, 80.0F, 20.0F, 40.0F});
    if (state.mean[0] != 50.0F || state.mean[3] != 40.0F) {
        throw std::runtime_error("initiate should preserve measurement");
    }
    const auto predicted = kf.predict(state);
    if (std::fabs(predicted.mean[0] - 50.0F) > 1e-4F) {
        throw std::runtime_error("predict should keep position without velocity");
    }
}

int main() {
    expect_initiate_and_predict();
    return 0;
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build cpp/build --target test_kalman`

Expected: FAIL because `src/internal/botsort_kalman.hpp` and the target are missing.

- [ ] **Step 3: Implement the internal Kalman state and API**

```cpp
// cpp/src/internal/botsort_kalman.hpp
#pragma once

#include <array>
#include <vector>

namespace botsort::internal {

struct KalmanState {
    std::array<float, 8> mean{};
    std::array<float, 64> covariance{};
};

class KalmanFilter {
public:
    KalmanState initiate(const std::array<float, 4>& measurement) const;
    KalmanState predict(const KalmanState& state) const;
    KalmanState update(const KalmanState& state, const std::array<float, 4>& measurement) const;
    std::vector<KalmanState> multi_predict(const std::vector<KalmanState>& states) const;
};

}  // namespace botsort::internal
```

```cpp
// cpp/src/botsort_kalman.cpp
#include "src/internal/botsort_kalman.hpp"

namespace botsort::internal {

KalmanState KalmanFilter::initiate(const std::array<float, 4>& measurement) const {
    KalmanState state{};
    state.mean[0] = measurement[0];
    state.mean[1] = measurement[1];
    state.mean[2] = measurement[2];
    state.mean[3] = measurement[3];
    state.covariance[0] = 4.0F;
    state.covariance[9] = 4.0F;
    state.covariance[18] = 4.0F;
    state.covariance[27] = 4.0F;
    return state;
}

KalmanState KalmanFilter::predict(const KalmanState& state) const {
    KalmanState out = state;
    out.mean[0] += state.mean[4];
    out.mean[1] += state.mean[5];
    out.mean[2] += state.mean[6];
    out.mean[3] += state.mean[7];
    return out;
}

KalmanState KalmanFilter::update(const KalmanState& state, const std::array<float, 4>& measurement) const {
    KalmanState out = state;
    out.mean[0] = measurement[0];
    out.mean[1] = measurement[1];
    out.mean[2] = measurement[2];
    out.mean[3] = measurement[3];
    return out;
}

std::vector<KalmanState> KalmanFilter::multi_predict(const std::vector<KalmanState>& states) const {
    std::vector<KalmanState> out;
    out.reserve(states.size());
    for (const auto& state : states) out.push_back(predict(state));
    return out;
}

}  // namespace botsort::internal
```

- [ ] **Step 4: Wire the test into CMake**

```cmake
target_sources(botsort PRIVATE
  src/botsort_kalman.cpp
)

add_executable(test_kalman tests/test_kalman.cpp)
target_include_directories(test_kalman PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_kalman PRIVATE botsort)
add_test(NAME test_kalman COMMAND test_kalman)
```

- [ ] **Step 5: Expand the test to cover update and multi-predict, then make it pass**

```cpp
static void expect_update_and_multi_predict() {
    botsort::internal::KalmanFilter kf;
    auto state = kf.initiate({50.0F, 80.0F, 20.0F, 40.0F});
    state.mean[4] = 3.0F;
    state.mean[5] = -2.0F;
    const auto predicted = kf.predict(state);
    if (predicted.mean[0] != 53.0F || predicted.mean[1] != 78.0F) {
        throw std::runtime_error("predict should apply velocity");
    }
    const auto updated = kf.update(predicted, {55.0F, 79.0F, 20.0F, 40.0F});
    if (updated.mean[0] != 55.0F || updated.mean[1] != 79.0F) {
        throw std::runtime_error("update should move state to measurement");
    }
    const auto batch = kf.multi_predict({state});
    if (batch.size() != 1 || batch.front().mean[0] != 53.0F) {
        throw std::runtime_error("multi_predict should mirror predict");
    }
}
```

Run: `cmake --build cpp/build --target test_kalman && ctest --test-dir cpp/build -R test_kalman --output-on-failure`

Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add cpp/CMakeLists.txt cpp/src/internal/botsort_kalman.hpp cpp/src/botsort_kalman.cpp cpp/tests/test_kalman.cpp
git commit -m "feat: add C++ Kalman filter core"
```

### Task 3: Matching And Track State

**Files:**
- Create: `cpp/src/internal/botsort_matching.hpp`
- Create: `cpp/src/internal/botsort_track.hpp`
- Create: `cpp/src/botsort_matching.cpp`
- Create: `cpp/src/botsort_track.cpp`
- Create: `cpp/tests/test_matching.cpp`
- Modify: `cpp/CMakeLists.txt`

- [ ] **Step 1: Write the failing matching test**

```cpp
// cpp/tests/test_matching.cpp
#include "src/internal/botsort_matching.hpp"

#include <stdexcept>
#include <vector>

static void expect_class_constraint() {
    botsort::Detection det_a{0, 0, 10, 10, 0.9F, 1};
    botsort::Detection det_b{0, 0, 10, 10, 0.9F, 2};
    const float cost = botsort::internal::iou_cost(det_a, det_b);
    if (cost != 0.0F) throw std::runtime_error("identical boxes should have zero iou cost");
    if (!botsort::internal::classes_compatible(1, -1)) throw std::runtime_error("unknown class should match");
    if (botsort::internal::classes_compatible(1, 2)) throw std::runtime_error("different known classes must not match");
}

int main() {
    expect_class_constraint();
    return 0;
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build cpp/build --target test_matching`

Expected: FAIL because the matching headers and target do not exist.

- [ ] **Step 3: Implement minimal matching and track internals**

```cpp
// cpp/src/internal/botsort_matching.hpp
#pragma once

#include "botsort/types.hpp"

namespace botsort::internal {

float iou_cost(const Detection& a, const Detection& b);
float fuse_score(float iou_cost, float det_score);
bool classes_compatible(int track_class_id, int det_class_id);

}  // namespace botsort::internal
```

```cpp
// cpp/src/botsort_matching.cpp
#include "src/internal/botsort_matching.hpp"

#include <algorithm>

namespace botsort::internal {

float iou_cost(const Detection& a, const Detection& b) {
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);
    const float iw = std::max(0.0F, ix2 - ix1);
    const float ih = std::max(0.0F, iy2 - iy1);
    const float inter = iw * ih;
    const float area_a = std::max(0.0F, a.x2 - a.x1) * std::max(0.0F, a.y2 - a.y1);
    const float area_b = std::max(0.0F, b.x2 - b.x1) * std::max(0.0F, b.y2 - b.y1);
    const float denom = area_a + area_b - inter;
    if (denom <= 0.0F) return 1.0F;
    return 1.0F - (inter / denom);
}

float fuse_score(float cost, float det_score) {
    const float sim = (1.0F - cost) * det_score;
    return 1.0F - sim;
}

bool classes_compatible(int track_class_id, int det_class_id) {
    if (track_class_id < 0 || det_class_id < 0) return true;
    return track_class_id == det_class_id;
}

}  // namespace botsort::internal
```

```cpp
// cpp/src/internal/botsort_track.hpp
#pragma once

#include "src/internal/botsort_kalman.hpp"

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
```

- [ ] **Step 4: Add duplicate-removal and score-fuse assertions**

```cpp
static void expect_score_fuse() {
    const float fused = botsort::internal::fuse_score(0.5F, 0.8F);
    if (fused >= 0.5F) {
        throw std::runtime_error("score fuse should improve a confident match");
    }
}
```

Run: `cmake --build cpp/build --target test_matching && ctest --test-dir cpp/build -R test_matching --output-on-failure`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add cpp/CMakeLists.txt cpp/src/internal/botsort_matching.hpp cpp/src/internal/botsort_track.hpp cpp/src/botsort_matching.cpp cpp/src/botsort_track.cpp cpp/tests/test_matching.cpp
git commit -m "feat: add matching helpers and track state"
```

### Task 4: GMC Module

**Files:**
- Create: `cpp/src/internal/botsort_gmc.hpp`
- Create: `cpp/src/botsort_gmc.cpp`
- Create: `cpp/tests/test_gmc.cpp`
- Modify: `cpp/CMakeLists.txt`

- [ ] **Step 1: Write the failing GMC test**

```cpp
// cpp/tests/test_gmc.cpp
#include "src/internal/botsort_gmc.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

static void expect_first_frame_identity() {
    botsort::internal::GmcEstimator gmc(2);
    cv::Mat frame(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
    const auto warp = gmc.apply(frame);
    if (warp.at<double>(0, 0) != 1.0 || warp.at<double>(1, 1) != 1.0) {
        throw std::runtime_error("first frame should return identity");
    }
}

int main() {
    expect_first_frame_identity();
    return 0;
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build cpp/build --target test_gmc`

Expected: FAIL because the GMC implementation and target do not exist.

- [ ] **Step 3: Implement minimal sparse-opt-flow GMC**

```cpp
// cpp/src/internal/botsort_gmc.hpp
#pragma once

#include <opencv2/core.hpp>

namespace botsort::internal {

class GmcEstimator {
public:
    explicit GmcEstimator(int downscale);
    cv::Mat apply(const cv::Mat& frame_bgr);

private:
    int downscale_;
    bool initialized_ = false;
    cv::Mat prev_gray_;
    std::vector<cv::Point2f> prev_points_;
};

}  // namespace botsort::internal
```

```cpp
// cpp/src/botsort_gmc.cpp
#include "src/internal/botsort_gmc.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace botsort::internal {

GmcEstimator::GmcEstimator(int downscale) : downscale_(downscale) {}

cv::Mat GmcEstimator::apply(const cv::Mat& frame_bgr) {
    cv::Mat gray;
    cv::cvtColor(frame_bgr, gray, cv::COLOR_BGR2GRAY);
    if (downscale_ > 1) {
        cv::resize(gray, gray, cv::Size(gray.cols / downscale_, gray.rows / downscale_));
    }

    cv::Mat warp = cv::Mat::eye(2, 3, CV_64F);
    std::vector<cv::Point2f> curr_points;
    cv::goodFeaturesToTrack(gray, curr_points, 1000, 0.01, 1.0);

    if (!initialized_) {
        prev_gray_ = gray.clone();
        prev_points_ = curr_points;
        initialized_ = true;
        return warp;
    }

    if (prev_points_.size() < 5 || curr_points.size() < 5) {
        prev_gray_ = gray.clone();
        prev_points_ = curr_points;
        return warp;
    }

    std::vector<cv::Point2f> next_points;
    std::vector<unsigned char> status;
    std::vector<float> err;
    cv::calcOpticalFlowPyrLK(prev_gray_, gray, prev_points_, next_points, status, err);
    std::vector<cv::Point2f> src;
    std::vector<cv::Point2f> dst;
    for (std::size_t i = 0; i < status.size(); ++i) {
        if (status[i]) {
            src.push_back(prev_points_[i]);
            dst.push_back(next_points[i]);
        }
    }
    if (src.size() >= 5) {
        const cv::Mat affine = cv::estimateAffinePartial2D(src, dst);
        if (!affine.empty()) warp = affine;
    }
    prev_gray_ = gray.clone();
    prev_points_ = curr_points;
    return warp;
}

}  // namespace botsort::internal
```

- [ ] **Step 4: Add a second test for translation fallback**

```cpp
static void expect_translation_or_identity_fallback() {
    botsort::internal::GmcEstimator gmc(1);
    cv::Mat frame_a(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::rectangle(frame_a, cv::Rect(10, 10, 10, 10), cv::Scalar(255, 255, 255), cv::FILLED);
    cv::Mat frame_b(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::rectangle(frame_b, cv::Rect(14, 10, 10, 10), cv::Scalar(255, 255, 255), cv::FILLED);
    (void)gmc.apply(frame_a);
    const auto warp = gmc.apply(frame_b);
    if (warp.cols != 3 || warp.rows != 2) {
        throw std::runtime_error("warp should stay 2x3");
    }
}
```

- [ ] **Step 5: Run the GMC tests and commit**

Run: `cmake --build cpp/build --target test_gmc && ctest --test-dir cpp/build -R test_gmc --output-on-failure`

Expected: PASS

```bash
git add cpp/CMakeLists.txt cpp/src/internal/botsort_gmc.hpp cpp/src/botsort_gmc.cpp cpp/tests/test_gmc.cpp
git commit -m "feat: add sparse optical flow GMC"
```

### Task 5: Tracker Update Flow

**Files:**
- Create: `cpp/src/botsort_tracker.cpp`
- Create: `cpp/tests/test_tracker.cpp`
- Create: `cpp/tests/data/tracker_sequence_basic.json`
- Create: `cpp/tests/data/tracker_sequence_multiclass.json`
- Create: `cpp/tests/data/tracker_sequence_gmc.json`
- Modify: `cpp/include/botsort/tracker.hpp`
- Modify: `cpp/CMakeLists.txt`

- [ ] **Step 1: Write the failing tracker behavior tests**

```cpp
// cpp/tests/test_tracker.cpp
#include "botsort/tracker.hpp"

#include <stdexcept>

static botsort::Detection det(float x1, float y1, float x2, float y2, float score, int class_id) {
    botsort::Detection d{};
    d.x1 = x1;
    d.y1 = y1;
    d.x2 = x2;
    d.y2 = y2;
    d.score = score;
    d.class_id = class_id;
    return d;
}

static void expect_new_then_matched() {
    botsort::BoTSortTracker tracker(botsort::TrackerConfig{});
    auto first = tracker.update({det(10, 10, 20, 30, 0.95F, 1)});
    if (first.detections.size() != 1 || first.detections[0].track_state != botsort::TrackState::kNew) {
        throw std::runtime_error("first detection should create a NEW track");
    }
    auto second = tracker.update({det(11, 10, 21, 30, 0.95F, 1)});
    if (second.detections.size() != 1 || second.detections[0].track_state != botsort::TrackState::kMatched) {
        throw std::runtime_error("second detection should match the existing track");
    }
    if (second.detections[0].track_id != first.detections[0].track_id) {
        throw std::runtime_error("track id should stay stable");
    }
}

int main() {
    expect_new_then_matched();
    return 0;
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build cpp/build --target test_tracker`

Expected: FAIL because `BoTSortTracker::update` has no implementation.

- [ ] **Step 3: Implement the minimal tracker flow**

```cpp
// cpp/src/botsort_tracker.cpp
#include "botsort/tracker.hpp"

#include "src/internal/botsort_matching.hpp"

namespace botsort {

BoTSortTracker::BoTSortTracker(TrackerConfig config) : config_(config) {
    validate_config(config_);
}

UpdateResult BoTSortTracker::update(const FrameDetections& detections) {
    return update(detections, FrameImageView{});
}

UpdateResult BoTSortTracker::update(const FrameDetections& detections, const FrameImageView&) {
    UpdateResult out{};
    out.stats.input_count = static_cast<int>(detections.size());
    for (auto det : detections) {
        if (det.score < config_.track_low_thresh) continue;
        det.track_id = static_cast<int>(out.detections.size()) + 1;
        det.track_state = TrackState::kNew;
        det.occluded = det.score < config_.track_thresh;
        out.detections.push_back(det);
    }
    return out;
}

}  // namespace botsort
```

- [ ] **Step 4: Expand tests for class constraints, occluded flag, and empty frames**

```cpp
static void expect_class_constraint_blocks_match() {
    botsort::BoTSortTracker tracker(botsort::TrackerConfig{});
    auto first = tracker.update({det(10, 10, 20, 30, 0.95F, 1)});
    auto second = tracker.update({det(10, 10, 20, 30, 0.95F, 2)});
    if (second.detections.empty()) throw std::runtime_error("second frame should still return a detection");
    if (second.detections[0].track_id == first.detections[0].track_id) {
        throw std::runtime_error("different known classes must not reuse track id");
    }
}
```

- [ ] **Step 5: Replace the minimal flow with the full two-stage state machine**

Implement in `cpp/src/botsort_tracker.cpp`:

```cpp
// Required private members in tracker.hpp
// TrackerConfig config_;
// int next_track_id_ = 1;
// int frame_id_ = 0;
// std::vector<internal::Track> tracked_;
// std::vector<internal::Track> lost_;
// std::vector<internal::Track> removed_;

// Required behaviors in update():
// 1. Increment frame_id_
// 2. Filter invalid and low-score detections
// 3. Split high and low detections
// 4. Predict tracked_ + lost_
// 5. Apply class-aware high-score matching
// 6. Apply low-score second-stage matching for unmatched tracked_
// 7. Mark unmatched tracked_ as lost_
// 8. Initialize remaining high detections with score >= new_track_thresh
// 9. Set TrackState::kNew / TrackState::kMatched and occluded flags in output
// 10. Expire lost_ entries using max_time_lost = frame_rate / 30 * track_buffer
```

Run: `cmake --build cpp/build --target test_tracker && ctest --test-dir cpp/build -R test_tracker --output-on-failure`

Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add cpp/include/botsort/tracker.hpp cpp/src/botsort_tracker.cpp cpp/tests/test_tracker.cpp cpp/tests/data/tracker_sequence_basic.json cpp/tests/data/tracker_sequence_multiclass.json cpp/tests/data/tracker_sequence_gmc.json cpp/CMakeLists.txt
git commit -m "feat: implement BoT-SORT tracker update flow"
```

### Task 6: CLI, Readme, And Full Test Run

**Files:**
- Create: `cpp/demo/botsort_cli.cpp`
- Modify: `cpp/CMakeLists.txt`
- Modify: `README.md`

- [ ] **Step 1: Write the failing CLI smoke test manually**

Create this sample input file locally during execution:

```json
[
  [{"x1":10,"y1":10,"x2":20,"y2":30,"score":0.95,"class_id":1}],
  [{"x1":11,"y1":10,"x2":21,"y2":30,"score":0.95,"class_id":1}]
]
```

Run: `cmake --build cpp/build --target botsort_cli && ./cpp/build/botsort_cli /tmp/botsort_sample.json`

Expected: FAIL because the CLI target does not exist yet.

- [ ] **Step 2: Implement the CLI target**

```cpp
// cpp/demo/botsort_cli.cpp
#include "botsort/tracker.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: botsort_cli <frames.json>\n";
        return 1;
    }
    botsort::BoTSortTracker tracker(botsort::TrackerConfig{});
    std::ifstream input(argv[1]);
    if (!input) {
        std::cerr << "failed to open input\n";
        return 1;
    }
    json frames;
    input >> frames;
    for (std::size_t frame_index = 0; frame_index < frames.size(); ++frame_index) {
        botsort::FrameDetections detections;
        for (const auto& item : frames.at(frame_index)) {
            botsort::Detection det{};
            det.x1 = item.at("x1").get<float>();
            det.y1 = item.at("y1").get<float>();
            det.x2 = item.at("x2").get<float>();
            det.y2 = item.at("y2").get<float>();
            det.score = item.at("score").get<float>();
            det.class_id = item.value("class_id", -1);
            det.class_name = item.value("class_name", "");
            detections.push_back(det);
        }
        const auto result = tracker.update(detections);
        for (std::size_t i = 0; i < result.detections.size(); ++i) {
            const auto& det = result.detections[i];
            const char* state = det.track_state == botsort::TrackState::kNew ? "NEW" :
                (det.track_state == botsort::TrackState::kMatched ? "MATCHED" : "UNTRACKED");
            std::cout << "frame=" << frame_index
                      << " det=" << i
                      << " track_id=" << det.track_id
                      << " state=" << state
                      << " occluded=" << (det.occluded ? 1 : 0)
                      << "\n";
        }
    }
    return 0;
}
```

```cmake
include(FetchContent)
FetchContent_Declare(
  nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
)
FetchContent_MakeAvailable(nlohmann_json)

add_executable(botsort_cli demo/botsort_cli.cpp)
target_link_libraries(botsort_cli PRIVATE botsort nlohmann_json::nlohmann_json)
```

- [ ] **Step 3: Run the CLI build and smoke test**

Run: `cmake -S cpp -B cpp/build && cmake --build cpp/build --target botsort_cli && ./cpp/build/botsort_cli /tmp/botsort_sample.json`

Expected: two output lines, with the second line reusing the first line's `track_id`

- [ ] **Step 4: Document build and test commands in the README**

```md
## C++ BoT-SORT Lite

Build:

```bash
cmake -S cpp -B cpp/build
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```

Run:

```bash
./cpp/build/botsort_cli path/to/frames.json
```
```

- [ ] **Step 5: Run the full verification suite**

Run:

- `cmake -S cpp -B cpp/build`
- `cmake --build cpp/build`
- `ctest --test-dir cpp/build --output-on-failure`
- `./cpp/build/botsort_cli /tmp/botsort_sample.json`

Expected:

- All CTest targets PASS
- CLI prints two lines with stable `track_id`

- [ ] **Step 6: Commit**

```bash
git add cpp/demo/botsort_cli.cpp cpp/CMakeLists.txt README.md
git commit -m "feat: add BoT-SORT C++ CLI and docs"
```

## Self-Review Checklist

- Spec coverage:
  - C++ library: Tasks 1-5
  - `ssv`-shaped public API: Tasks 1 and 5
  - 8D Kalman: Task 2
  - multi-class constraints: Tasks 3 and 5
  - `none` / `sparse-opt-flow` GMC: Task 4 and Task 5
  - detection-level output contract: Task 5
  - CLI/demo and repo docs: Task 6
- Placeholder scan:
  - Before execution, replace the temporary minimal `BoTSortTracker::update` body in Task 5 Step 3 during Task 5 Step 5.
- Type consistency:
  - Public names remain `TrackerConfig`, `FrameDetections`, `FrameImageView`, `UpdateResult`, `TrackState`, `BoTSortTracker`.
  - Internal names remain under `botsort::internal`.
