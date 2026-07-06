#include "botsort/tracker.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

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

static void expect_class_constraint_blocks_match() {
    botsort::BoTSortTracker tracker(botsort::TrackerConfig{});
    auto first = tracker.update({det(10, 10, 20, 30, 0.95F, 1)});
    auto second = tracker.update({det(10, 10, 20, 30, 0.95F, 2)});
    if (second.detections.empty()) {
        throw std::runtime_error("second frame should still return a detection");
    }
    if (second.detections[0].track_id == first.detections[0].track_id) {
        throw std::runtime_error("different known classes must not reuse track id");
    }
}


static void expect_lost_track_reactivated_with_same_id() {
    botsort::TrackerConfig cfg{};
    cfg.track_buffer = 2;
    botsort::BoTSortTracker tracker(cfg);
    auto first = tracker.update({det(10, 10, 20, 30, 0.95F, 1)});
    auto empty = tracker.update({});
    if (!empty.detections.empty()) {
        throw std::runtime_error("empty frame should not emit detections");
    }
    auto third = tracker.update({det(11, 10, 21, 30, 0.95F, 1)});
    if (third.detections.size() != 1 || third.detections[0].track_state != botsort::TrackState::kMatched) {
        throw std::runtime_error("lost track should reactivate as MATCHED");
    }
    if (third.detections[0].track_id != first.detections[0].track_id) {
        throw std::runtime_error("reactivated track should keep its original id");
    }
}

static void expect_low_score_second_stage_match() {
    botsort::TrackerConfig cfg{};
    cfg.track_high_thresh = 0.6F;
    cfg.track_low_thresh = 0.1F;
    botsort::BoTSortTracker tracker(cfg);
    auto first = tracker.update({det(10, 10, 20, 30, 0.95F, 1)});
    auto second = tracker.update({det(10, 10, 20, 30, 0.3F, 1)});
    if (second.detections.size() != 1 || second.detections[0].track_state != botsort::TrackState::kMatched) {
        throw std::runtime_error("low-score detection should match in second stage");
    }
    if (second.detections[0].track_id != first.detections[0].track_id) {
        throw std::runtime_error("second-stage match should preserve track id");
    }
}

static void expect_lost_track_expires_after_buffer() {
    botsort::TrackerConfig cfg{};
    cfg.track_buffer = 1;
    botsort::BoTSortTracker tracker(cfg);
    auto first = tracker.update({det(10, 10, 20, 30, 0.95F, 1)});
    (void)tracker.update({});
    (void)tracker.update({});
    auto fourth = tracker.update({det(10, 10, 20, 30, 0.95F, 1)});
    if (fourth.detections.size() != 1 || fourth.detections[0].track_state != botsort::TrackState::kNew) {
        throw std::runtime_error("expired lost track should create a NEW track");
    }
    if (fourth.detections[0].track_id == first.detections[0].track_id) {
        throw std::runtime_error("expired lost track should not reuse the old id");
    }
}


static cv::Mat make_feature_frame(int shift_x) {
    cv::Mat base_gray(80, 140, CV_8UC1);
    cv::RNG rng(12345);
    rng.fill(base_gray, cv::RNG::UNIFORM, 0, 255);
    cv::Mat base;
    cv::cvtColor(base_gray, base, cv::COLOR_GRAY2BGR);
    cv::Mat shifted;
    const cv::Mat affine = (cv::Mat_<double>(2, 3) << 1.0, 0.0, shift_x, 0.0, 1.0, 0.0);
    cv::warpAffine(base, shifted, affine, base.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    return shifted;
}

static botsort::FrameImageView view_of(const cv::Mat& frame) {
    botsort::FrameImageView view{};
    view.data = frame.ptr<std::uint8_t>();
    view.width = frame.cols;
    view.height = frame.rows;
    view.stride = static_cast<std::size_t>(frame.step);
    return view;
}

static void expect_frame_path_uses_gmc_for_large_shift() {
    botsort::TrackerConfig cfg{};
    cfg.track_high_thresh = 0.6F;
    cfg.track_low_thresh = 0.1F;
    cfg.match_thresh = 0.8F;

    botsort::BoTSortTracker no_frame_tracker(cfg);
    auto first_no_frame = no_frame_tracker.update({det(10, 10, 13, 30, 0.95F, 1)});
    auto second_no_frame = no_frame_tracker.update({det(14, 10, 17, 30, 0.95F, 1)});
    if (second_no_frame.detections.size() != 1 || second_no_frame.detections[0].track_state != botsort::TrackState::kNew) {
        throw std::runtime_error("large shift without frame input should create a new track");
    }
    if (second_no_frame.detections[0].track_id == first_no_frame.detections[0].track_id) {
        throw std::runtime_error("large shift without GMC should not preserve track id");
    }

    botsort::BoTSortTracker with_frame_tracker(cfg);
    const cv::Mat frame_a = make_feature_frame(0);
    const cv::Mat frame_b = make_feature_frame(4);
    auto first_with_frame = with_frame_tracker.update({det(10, 10, 13, 30, 0.95F, 1)}, view_of(frame_a));
    auto second_with_frame = with_frame_tracker.update({det(14, 10, 17, 30, 0.95F, 1)}, view_of(frame_b));
    if (second_with_frame.detections.size() != 1 || second_with_frame.detections[0].track_state != botsort::TrackState::kMatched) {
        throw std::runtime_error("frame path should use GMC to preserve the track across camera shift");
    }
    if (second_with_frame.detections[0].track_id != first_with_frame.detections[0].track_id) {
        throw std::runtime_error("GMC-compensated match should preserve track id");
    }
}


static void expect_kalman_prediction_preserves_track_after_large_step() {
    botsort::TrackerConfig cfg{};
    cfg.enable_score_fuse = false;
    cfg.match_thresh = 0.8F;
    botsort::BoTSortTracker tracker(cfg);

    auto first = tracker.update({det(10, 10, 20, 30, 0.95F, 1)});
    auto second = tracker.update({det(14, 10, 24, 30, 0.95F, 1)});
    auto third = tracker.update({det(18, 10, 28, 30, 0.95F, 1)});

    if (second.detections.size() != 1 || second.detections[0].track_state != botsort::TrackState::kMatched) {
        throw std::runtime_error("second frame should match and establish velocity");
    }
    if (third.detections.size() != 1 || third.detections[0].track_state != botsort::TrackState::kMatched) {
        throw std::runtime_error("third frame should match via prediction-aware motion model");
    }
    if (third.detections[0].track_id != first.detections[0].track_id) {
        throw std::runtime_error("prediction-aware update should preserve the original track id");
    }
}


static void expect_unconfirmed_track_is_removed_if_not_matched_again() {
    botsort::TrackerConfig cfg{};
    cfg.track_buffer = 3;
    botsort::BoTSortTracker tracker(cfg);

    (void)tracker.update({det(0, 0, 10, 20, 0.95F, 1)});
    auto second = tracker.update({det(40, 0, 50, 20, 0.95F, 1)});
    const int transient_id = second.detections[0].track_id;

    auto empty = tracker.update({});
    if (!empty.detections.empty()) {
        throw std::runtime_error("empty frame should not emit detections while unconfirmed tracks are pending removal");
    }

    auto fourth = tracker.update({det(40, 0, 50, 20, 0.95F, 1)});
    if (fourth.detections.size() != 1 || fourth.detections[0].track_state != botsort::TrackState::kNew) {
        throw std::runtime_error("unconfirmed track should be removed instead of reactivated after a miss");
    }
    if (fourth.detections[0].track_id == transient_id) {
        throw std::runtime_error("removed unconfirmed track must not keep its old id");
    }
}


static void expect_multi_target_matching_keeps_ids_consistent() {
    botsort::TrackerConfig cfg{};
    cfg.enable_score_fuse = false;
    botsort::BoTSortTracker tracker(cfg);

    auto first = tracker.update({
        det(10, 10, 20, 30, 0.95F, 1),
        det(40, 10, 50, 30, 0.95F, 1),
    });
    const int left_id = first.detections[0].track_id;
    const int right_id = first.detections[1].track_id;

    auto second = tracker.update({
        det(14, 10, 24, 30, 0.95F, 1),
        det(36, 10, 46, 30, 0.95F, 1),
    });
    auto third = tracker.update({
        det(18, 10, 28, 30, 0.95F, 1),
        det(32, 10, 42, 30, 0.95F, 1),
    });

    if (second.detections.size() != 2 || third.detections.size() != 2) {
        throw std::runtime_error("multi-target scenario should keep both tracks active");
    }

    int second_leftmost_id = second.detections[0].x1 < second.detections[1].x1
        ? second.detections[0].track_id
        : second.detections[1].track_id;
    int second_rightmost_id = second.detections[0].x1 < second.detections[1].x1
        ? second.detections[1].track_id
        : second.detections[0].track_id;
    int third_leftmost_id = third.detections[0].x1 < third.detections[1].x1
        ? third.detections[0].track_id
        : third.detections[1].track_id;
    int third_rightmost_id = third.detections[0].x1 < third.detections[1].x1
        ? third.detections[1].track_id
        : third.detections[0].track_id;

    if (second_leftmost_id != left_id || second_rightmost_id != right_id ||
        third_leftmost_id != left_id || third_rightmost_id != right_id) {
        throw std::runtime_error("multi-target matching should preserve consistent identities across frames");
    }
}


static void expect_duplicate_tracks_are_pruned() {
    botsort::TrackerConfig cfg{};
    cfg.enable_score_fuse = false;
    botsort::BoTSortTracker tracker(cfg);

    auto first = tracker.update({det(10, 10, 20, 30, 0.95F, 1)});
    auto second = tracker.update({
        det(12, 10, 22, 30, 0.95F, 1),
        det(12, 10, 22, 30, 0.94F, 1),
    });
    auto third = tracker.update({det(14, 10, 24, 30, 0.95F, 1)});

    if (second.detections.size() != 2) {
        throw std::runtime_error("duplicate scenario should temporarily create two overlapping active ids");
    }
    if (second.detections[0].track_id == second.detections[1].track_id) {
        throw std::runtime_error("duplicate scenario should surface two distinct ids before pruning");
    }
    if (third.detections.size() != 1) {
        throw std::runtime_error("duplicate tracks should be pruned so only one detection remains active");
    }
    if (third.detections[0].track_id != first.detections[0].track_id) {
        throw std::runtime_error("duplicate removal should keep the longer-lived track id");
    }
}



static void expect_low_confidence_occlusion_then_recovery_keeps_id() {
    botsort::TrackerConfig cfg{};
    cfg.track_high_thresh = 0.6F;
    cfg.track_low_thresh = 0.1F;
    botsort::BoTSortTracker tracker(cfg);

    auto first = tracker.update({det(10, 10, 20, 30, 0.95F, 1)});
    auto second = tracker.update({det(10, 10, 20, 30, 0.25F, 1)});
    auto third = tracker.update({det(11, 10, 21, 30, 0.95F, 1)});

    if (second.detections.size() != 1 || second.detections[0].track_state != botsort::TrackState::kMatched) {
        throw std::runtime_error("low-confidence occlusion frame should still match the existing track");
    }
    if (!second.detections[0].occluded) {
        throw std::runtime_error("low-confidence second-stage match should be marked occluded");
    }
    if (second.detections[0].track_id != first.detections[0].track_id) {
        throw std::runtime_error("low-confidence occlusion should preserve the original track id");
    }
    if (third.detections.size() != 1 || third.detections[0].track_state != botsort::TrackState::kMatched) {
        throw std::runtime_error("recovery frame should reactivate the same track as MATCHED");
    }
    if (third.detections[0].track_id != first.detections[0].track_id) {
        throw std::runtime_error("recovery after low-confidence occlusion should keep the original track id");
    }
    if (third.detections[0].occluded) {
        throw std::runtime_error("high-confidence recovery frame should not remain marked occluded");
    }
}

static void expect_multi_object_short_disappearance_preserves_reappearing_id() {
    botsort::TrackerConfig cfg{};
    cfg.track_buffer = 3;
    cfg.enable_score_fuse = false;
    botsort::BoTSortTracker tracker(cfg);

    auto first = tracker.update({
        det(10, 10, 20, 30, 0.95F, 1),
        det(50, 10, 60, 30, 0.95F, 1),
    });
    const int left_id = first.detections[0].x1 < first.detections[1].x1
        ? first.detections[0].track_id
        : first.detections[1].track_id;
    const int right_id = first.detections[0].x1 < first.detections[1].x1
        ? first.detections[1].track_id
        : first.detections[0].track_id;

    auto second = tracker.update({det(14, 10, 24, 30, 0.95F, 1)});
    if (second.detections.size() != 1 || second.detections[0].track_id != left_id) {
        throw std::runtime_error("visible track should stay stable while the other target is temporarily missing");
    }

    auto third = tracker.update({det(18, 10, 28, 30, 0.95F, 1)});
    if (third.detections.size() != 1 || third.detections[0].track_id != left_id) {
        throw std::runtime_error("continuously visible track should remain stable across multiple misses of another target");
    }

    auto fourth = tracker.update({
        det(22, 10, 32, 30, 0.95F, 1),
        det(52, 10, 62, 30, 0.95F, 1),
    });
    if (fourth.detections.size() != 2) {
        throw std::runtime_error("both tracks should be active again after the short disappearance");
    }

    int fourth_left_id = fourth.detections[0].x1 < fourth.detections[1].x1
        ? fourth.detections[0].track_id
        : fourth.detections[1].track_id;
    int fourth_right_id = fourth.detections[0].x1 < fourth.detections[1].x1
        ? fourth.detections[1].track_id
        : fourth.detections[0].track_id;

    if (fourth_left_id != left_id) {
        throw std::runtime_error("the continuously visible target should keep its original id");
    }
    if (fourth_right_id != right_id) {
        throw std::runtime_error("the short-term missing target should reactivate with its original id");
    }
}
static void expect_gmc_keeps_lost_state_in_camera_motion() {
    botsort::TrackerConfig cfg{};
    cfg.track_buffer = 3;
    cfg.track_high_thresh = 0.6F;
    cfg.track_low_thresh = 0.1F;
    cfg.match_thresh = 0.8F;

    botsort::BoTSortTracker tracker(cfg);
    const cv::Mat frame_a = make_feature_frame(0);
    const cv::Mat frame_b = make_feature_frame(4);
    const cv::Mat frame_c = make_feature_frame(8);

    auto first = tracker.update({det(10, 10, 13, 30, 0.95F, 1)}, view_of(frame_a));
    auto second = tracker.update({}, view_of(frame_b));
    if (!second.detections.empty()) {
        throw std::runtime_error("missing frame should not emit detections during GMC lost-state test");
    }

    auto third = tracker.update({det(18, 10, 21, 30, 0.95F, 1)}, view_of(frame_c));
    if (third.detections.size() != 1 || third.detections[0].track_state != botsort::TrackState::kMatched) {
        throw std::runtime_error("lost track should reactivate after consecutive camera motion when GMC updates state");
    }
    if (third.detections[0].track_id != first.detections[0].track_id) {
        throw std::runtime_error("GMC-updated lost state should preserve the original track id");
    }
}


static void expect_update_result_preserves_input_indices_for_writeback() {
    botsort::TrackerConfig cfg{};
    cfg.track_high_thresh = 0.6F;
    cfg.track_low_thresh = 0.1F;
    botsort::BoTSortTracker tracker(cfg);

    auto first = tracker.update({
        det(10, 10, 20, 30, 0.95F, 1),
        det(40, 10, 50, 30, 0.95F, 2),
    });
    if (first.detections.size() != 2) {
        throw std::runtime_error("first frame should emit both detections");
    }
    if (first.detections[0].input_index != 0 || first.detections[1].input_index != 1) {
        throw std::runtime_error("new tracks should preserve original input indices");
    }

    auto second = tracker.update({
        det(41, 10, 51, 30, 0.95F, 2),
        det(10, 10, 20, 30, 0.30F, 1),
    });
    if (second.detections.size() != 2) {
        throw std::runtime_error("mixed stage output should still surface both detections");
    }
    if (second.detections[0].input_index != 0 || second.detections[1].input_index != 1) {
        throw std::runtime_error("update result should be ordered by original input index for writeback");
    }
    if (second.detections[0].class_id != 2 || second.detections[1].class_id != 1) {
        throw std::runtime_error("input-index ordering should match the original detection order");
    }
    if (second.detections[0].track_state != botsort::TrackState::kMatched ||
        second.detections[1].track_state != botsort::TrackState::kMatched) {
        throw std::runtime_error("both stage-1 and stage-2 results should remain valid matches after reordering");
    }
}

int main() {
    expect_new_then_matched();
    expect_class_constraint_blocks_match();
    expect_lost_track_reactivated_with_same_id();
    expect_low_score_second_stage_match();
    expect_lost_track_expires_after_buffer();
    expect_frame_path_uses_gmc_for_large_shift();
    expect_kalman_prediction_preserves_track_after_large_step();
    expect_unconfirmed_track_is_removed_if_not_matched_again();
    expect_multi_target_matching_keeps_ids_consistent();
    expect_duplicate_tracks_are_pruned();
    expect_low_confidence_occlusion_then_recovery_keeps_id();
    expect_multi_object_short_disappearance_preserves_reappearing_id();
    expect_gmc_keeps_lost_state_in_camera_motion();
    expect_update_result_preserves_input_indices_for_writeback();
    return 0;
}
