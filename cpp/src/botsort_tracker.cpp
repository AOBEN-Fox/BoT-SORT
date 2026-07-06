#include "botsort/tracker.hpp"

#include "internal/botsort_gmc.hpp"
#include "internal/botsort_kalman.hpp"
#include "internal/botsort_matching.hpp"

#include <algorithm>
#include <array>
#include <opencv2/core.hpp>
#include <utility>
#include <vector>

namespace botsort {

struct BoTSortTracker::Impl {
    struct TrackRecord {
        Detection det;
        internal::KalmanState kf_state{};
        int start_frame = 0;
        int last_frame = 0;
    };

    struct GmcState {
        explicit GmcState(int downscale) : estimator(downscale) {}
        internal::GmcEstimator estimator;
    };

    explicit Impl(TrackerConfig config) : config_(config) {}

    TrackerConfig config_;
    int next_track_id_ = 1;
    int frame_id_ = 0;
    internal::KalmanFilter kalman_;
    std::vector<TrackRecord> tracked_;
    std::vector<TrackRecord> lost_;
    std::vector<TrackRecord> unconfirmed_;
    std::vector<TrackRecord> removed_;
    std::unique_ptr<GmcState> gmc_;
};

namespace {

float compute_cost(const Detection& track, const Detection& det, const TrackerConfig& cfg) {
    float cost = internal::iou_cost(track, det);
    if (cfg.enable_score_fuse) {
        cost = internal::fuse_score(cost, det.score);
    }
    return cost;
}

int max_time_lost(const TrackerConfig& cfg) {
    return std::max(1, static_cast<int>((static_cast<float>(cfg.frame_rate) / 30.0F) * cfg.track_buffer));
}

cv::Mat view_to_bgr(const FrameImageView& view) {
    if (!view.data || view.width <= 0 || view.height <= 0 || view.stride == 0) {
        return {};
    }
    return cv::Mat(view.height, view.width, CV_8UC3, const_cast<std::uint8_t*>(view.data), view.stride).clone();
}

std::array<float, 4> to_xywh(const Detection& det) {
    return {
        (det.x1 + det.x2) * 0.5F,
        (det.y1 + det.y2) * 0.5F,
        det.x2 - det.x1,
        det.y2 - det.y1,
    };
}

Detection from_xywh(const Detection& det_template, const internal::KalmanState& state) {
    Detection out = det_template;
    const float cx = state.mean[0];
    const float cy = state.mean[1];
    const float w = state.mean[2];
    const float h = state.mean[3];
    out.x1 = cx - w * 0.5F;
    out.y1 = cy - h * 0.5F;
    out.x2 = cx + w * 0.5F;
    out.y2 = cy + h * 0.5F;
    return out;
}

internal::KalmanState warp_state(const internal::KalmanState& state, const cv::Mat& warp) {
    if (warp.empty() || warp.rows != 2 || warp.cols != 3) {
        return state;
    }

    const float a00 = static_cast<float>(warp.at<double>(0, 0));
    const float a01 = static_cast<float>(warp.at<double>(0, 1));
    const float a10 = static_cast<float>(warp.at<double>(1, 0));
    const float a11 = static_cast<float>(warp.at<double>(1, 1));
    const float tx = static_cast<float>(warp.at<double>(0, 2));
    const float ty = static_cast<float>(warp.at<double>(1, 2));

    internal::KalmanState out = state;
    const std::array<float, 8> mean = state.mean;
    out.mean[0] = a00 * mean[0] + a01 * mean[1] + tx;
    out.mean[1] = a10 * mean[0] + a11 * mean[1] + ty;
    out.mean[2] = a00 * mean[2] + a01 * mean[3];
    out.mean[3] = a10 * mean[2] + a11 * mean[3];
    out.mean[4] = a00 * mean[4] + a01 * mean[5];
    out.mean[5] = a10 * mean[4] + a11 * mean[5];
    out.mean[6] = a00 * mean[6] + a01 * mean[7];
    out.mean[7] = a10 * mean[6] + a11 * mean[7];

    std::array<float, 64> r8{};
    for (int block = 0; block < 4; ++block) {
        const int base = block * 2;
        r8[(base + 0) * 8 + (base + 0)] = a00;
        r8[(base + 0) * 8 + (base + 1)] = a01;
        r8[(base + 1) * 8 + (base + 0)] = a10;
        r8[(base + 1) * 8 + (base + 1)] = a11;
    }

    std::array<float, 64> temp{};
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            float sum = 0.0F;
            for (int k = 0; k < 8; ++k) sum += r8[r * 8 + k] * state.covariance[k * 8 + c];
            temp[r * 8 + c] = sum;
        }
    }
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            float sum = 0.0F;
            for (int k = 0; k < 8; ++k) sum += temp[r * 8 + k] * r8[c * 8 + k];
            out.covariance[r * 8 + c] = sum;
        }
    }

    return out;
}

}  // namespace

BoTSortTracker::BoTSortTracker(TrackerConfig config) : impl_(std::make_unique<Impl>(config)) {
    validate_config(impl_->config_);
    if (impl_->config_.gmc_method == GmcMethod::kSparseOptFlow) {
        impl_->gmc_ = std::make_unique<Impl::GmcState>(impl_->config_.gmc_downscale);
    }
}

BoTSortTracker::~BoTSortTracker() = default;
BoTSortTracker::BoTSortTracker(BoTSortTracker&&) noexcept = default;
BoTSortTracker& BoTSortTracker::operator=(BoTSortTracker&&) noexcept = default;

UpdateResult BoTSortTracker::update(const FrameDetections& detections) {
    return update(detections, FrameImageView{});
}

UpdateResult BoTSortTracker::update(const FrameDetections& detections, const FrameImageView& frame_view) {
    auto& config = impl_->config_;
    auto& kalman = impl_->kalman_;
    auto& tracked = impl_->tracked_;
    auto& lost = impl_->lost_;
    auto& unconfirmed = impl_->unconfirmed_;
    auto& removed = impl_->removed_;
    auto& frame_id = impl_->frame_id_;
    auto& next_track_id = impl_->next_track_id_;
    auto& gmc = impl_->gmc_;
    using TrackRecord = Impl::TrackRecord;

    ++frame_id;

    UpdateResult out{};
    out.stats.frame_id = frame_id;
    out.stats.input_count = static_cast<int>(detections.size());

    cv::Mat warp = cv::Mat::eye(2, 3, CV_64F);
    if (gmc) {
        if (frame_view.data) {
            const cv::Mat frame = view_to_bgr(frame_view);
            if (!frame.empty()) {
                warp = gmc->estimator.apply(frame);
                out.stats.gmc_applied = true;
            } else {
                gmc->estimator.reset();
                out.stats.gmc_fallback_identity = true;
            }
        } else {
            gmc->estimator.reset();
            out.stats.gmc_fallback_identity = true;
        }
    }

    std::vector<Detection> high_dets;
    std::vector<Detection> low_dets;
    for (std::size_t input_index = 0; input_index < detections.size(); ++input_index) {
        auto det = detections[input_index];
        det.input_index = static_cast<int>(input_index);
        if (det.x2 <= det.x1 || det.y2 <= det.y1) continue;
        if (det.score < config.track_low_thresh) continue;
        if (det.score >= config.track_high_thresh) {
            high_dets.push_back(det);
        } else {
            low_dets.push_back(det);
        }
    }
    out.stats.filtered_count = static_cast<int>(high_dets.size() + low_dets.size());
    out.stats.high_count = static_cast<int>(high_dets.size());
    out.stats.low_count = static_cast<int>(low_dets.size());

    auto predict_record = [&](const TrackRecord& rec, bool zero_size_velocity, bool do_predict) {
        auto out_rec = rec;
        if (zero_size_velocity) {
            out_rec.kf_state.mean[6] = 0.0F;
            out_rec.kf_state.mean[7] = 0.0F;
        }
        if (do_predict) {
            out_rec.kf_state = kalman.predict(out_rec.kf_state);
        }
        out_rec.kf_state = warp_state(out_rec.kf_state, warp);
        out_rec.det = from_xywh(out_rec.det, out_rec.kf_state);
        return out_rec;
    };

    auto remove_duplicates = [](std::vector<TrackRecord>& tracked_tracks, std::vector<TrackRecord>& lost_tracks) {
        std::vector<int> drop_tracked;
        std::vector<int> drop_lost;
        for (std::size_t i = 0; i < tracked_tracks.size(); ++i) {
            for (std::size_t j = 0; j < lost_tracks.size(); ++j) {
                if (internal::iou_cost(tracked_tracks[i].det, lost_tracks[j].det) >= 0.15F) continue;
                const int time_tracked = tracked_tracks[i].last_frame - tracked_tracks[i].start_frame;
                const int time_lost = lost_tracks[j].last_frame - lost_tracks[j].start_frame;
                if (time_tracked > time_lost) {
                    drop_lost.push_back(static_cast<int>(j));
                } else {
                    drop_tracked.push_back(static_cast<int>(i));
                }
            }
        }
        std::sort(drop_tracked.begin(), drop_tracked.end());
        drop_tracked.erase(std::unique(drop_tracked.begin(), drop_tracked.end()), drop_tracked.end());
        std::sort(drop_lost.begin(), drop_lost.end());
        drop_lost.erase(std::unique(drop_lost.begin(), drop_lost.end()), drop_lost.end());

        std::vector<TrackRecord> tracked_out;
        tracked_out.reserve(tracked_tracks.size());
        for (std::size_t i = 0; i < tracked_tracks.size(); ++i) {
            if (!std::binary_search(drop_tracked.begin(), drop_tracked.end(), static_cast<int>(i))) {
                tracked_out.push_back(tracked_tracks[i]);
            }
        }
        std::vector<TrackRecord> lost_out;
        lost_out.reserve(lost_tracks.size());
        for (std::size_t i = 0; i < lost_tracks.size(); ++i) {
            if (!std::binary_search(drop_lost.begin(), drop_lost.end(), static_cast<int>(i))) {
                lost_out.push_back(lost_tracks[i]);
            }
        }
        tracked_tracks = std::move(tracked_out);
        lost_tracks = std::move(lost_out);
    };

    std::vector<TrackRecord> predicted_tracked;
    predicted_tracked.reserve(tracked.size());
    for (const auto& rec : tracked) predicted_tracked.push_back(predict_record(rec, false, true));

    std::vector<TrackRecord> predicted_lost;
    predicted_lost.reserve(lost.size());
    for (const auto& rec : lost) predicted_lost.push_back(predict_record(rec, true, true));

    std::vector<TrackRecord> warped_unconfirmed;
    warped_unconfirmed.reserve(unconfirmed.size());
    for (const auto& rec : unconfirmed) warped_unconfirmed.push_back(predict_record(rec, false, false));

    std::vector<TrackRecord> next_tracked;
    std::vector<TrackRecord> next_lost;
    std::vector<TrackRecord> next_removed = removed;
    std::vector<bool> high_used(high_dets.size(), false);
    std::vector<bool> tracked_matched(predicted_tracked.size(), false);
    std::vector<bool> lost_matched(predicted_lost.size(), false);
    std::vector<bool> unconfirmed_matched(warped_unconfirmed.size(), false);

    std::vector<Detection> stage1_tracks;
    std::vector<bool> stage1_from_lost;
    std::vector<int> stage1_orig_index;
    for (std::size_t i = 0; i < predicted_tracked.size(); ++i) {
        stage1_tracks.push_back(predicted_tracked[i].det);
        stage1_from_lost.push_back(false);
        stage1_orig_index.push_back(static_cast<int>(i));
    }
    for (std::size_t i = 0; i < predicted_lost.size(); ++i) {
        stage1_tracks.push_back(predicted_lost[i].det);
        stage1_from_lost.push_back(true);
        stage1_orig_index.push_back(static_cast<int>(i));
    }

    std::vector<std::vector<float>> stage1_cost(stage1_tracks.size(), std::vector<float>(high_dets.size(), 1.0F));
    for (std::size_t ti = 0; ti < stage1_tracks.size(); ++ti) {
        for (std::size_t di = 0; di < high_dets.size(); ++di) {
            const Detection& ref = stage1_from_lost[ti] ? lost[stage1_orig_index[ti]].det : tracked[stage1_orig_index[ti]].det;
            if (config.enable_class_constraint && !internal::classes_compatible(ref.class_id, high_dets[di].class_id)) {
                stage1_cost[ti][di] = 2.0F;
                continue;
            }
            stage1_cost[ti][di] = compute_cost(stage1_tracks[ti], high_dets[di], config);
        }
    }

    const auto stage1 = internal::linear_assignment(stage1_cost, config.match_thresh);
    for (const auto& match : stage1.matches) {
        const int ti = match.first;
        const int di = match.second;
        auto det = high_dets[di];
        const bool from_lost = stage1_from_lost[ti];
        auto rec = from_lost ? predicted_lost[stage1_orig_index[ti]] : predicted_tracked[stage1_orig_index[ti]];
        det.track_id = rec.det.track_id;
        det.track_state = TrackState::kMatched;
        det.occluded = det.score < config.track_thresh;
        rec.kf_state = kalman.update(rec.kf_state, to_xywh(det));
        rec.det = det;
        rec.last_frame = frame_id;
        next_tracked.push_back(rec);
        out.detections.push_back(det);
        high_used[di] = true;
        if (from_lost) {
            lost_matched[stage1_orig_index[ti]] = true;
        } else {
            tracked_matched[stage1_orig_index[ti]] = true;
        }
        ++out.stats.matched_first_stage;
    }

    std::vector<int> second_track_indices;
    for (std::size_t i = 0; i < predicted_tracked.size(); ++i) {
        if (!tracked_matched[i]) second_track_indices.push_back(static_cast<int>(i));
    }
    std::vector<int> low_indices;
    for (std::size_t di = 0; di < low_dets.size(); ++di) low_indices.push_back(static_cast<int>(di));

    std::vector<std::vector<float>> stage2_cost(second_track_indices.size(), std::vector<float>(low_indices.size(), 1.0F));
    for (std::size_t r = 0; r < second_track_indices.size(); ++r) {
        const int ti = second_track_indices[r];
        for (std::size_t c = 0; c < low_indices.size(); ++c) {
            const int di = low_indices[c];
            if (config.enable_class_constraint && !internal::classes_compatible(tracked[ti].det.class_id, low_dets[di].class_id)) {
                stage2_cost[r][c] = 2.0F;
                continue;
            }
            stage2_cost[r][c] = internal::iou_cost(predicted_tracked[ti].det, low_dets[di]);
        }
    }

    const auto stage2 = internal::linear_assignment(stage2_cost, 0.5F);
    for (const auto& match : stage2.matches) {
        const int ti = second_track_indices[match.first];
        const int di = low_indices[match.second];
        auto det = low_dets[di];
        auto rec = predicted_tracked[ti];
        det.track_id = rec.det.track_id;
        det.track_state = TrackState::kMatched;
        det.occluded = det.score < config.track_thresh;
        rec.kf_state = kalman.update(rec.kf_state, to_xywh(det));
        rec.det = det;
        rec.last_frame = frame_id;
        next_tracked.push_back(rec);
        out.detections.push_back(det);
        tracked_matched[ti] = true;
        ++out.stats.matched_second_stage;
    }

    std::vector<int> unconfirmed_indices;
    for (std::size_t i = 0; i < warped_unconfirmed.size(); ++i) {
        unconfirmed_indices.push_back(static_cast<int>(i));
    }
    std::vector<int> remaining_high_indices;
    for (std::size_t di = 0; di < high_dets.size(); ++di) {
        if (!high_used[di]) remaining_high_indices.push_back(static_cast<int>(di));
    }

    std::vector<std::vector<float>> stage3_cost(unconfirmed_indices.size(), std::vector<float>(remaining_high_indices.size(), 1.0F));
    for (std::size_t r = 0; r < unconfirmed_indices.size(); ++r) {
        const int ui = unconfirmed_indices[r];
        for (std::size_t c = 0; c < remaining_high_indices.size(); ++c) {
            const int di = remaining_high_indices[c];
            if (config.enable_class_constraint && !internal::classes_compatible(unconfirmed[ui].det.class_id, high_dets[di].class_id)) {
                stage3_cost[r][c] = 2.0F;
                continue;
            }
            stage3_cost[r][c] = compute_cost(warped_unconfirmed[ui].det, high_dets[di], config);
        }
    }

    const auto stage3 = internal::linear_assignment(stage3_cost, 0.7F);
    for (const auto& match : stage3.matches) {
        const int ui = unconfirmed_indices[match.first];
        const int di = remaining_high_indices[match.second];
        auto det = high_dets[di];
        auto rec = warped_unconfirmed[ui];
        det.track_id = rec.det.track_id;
        det.track_state = TrackState::kMatched;
        det.occluded = det.score < config.track_thresh;
        rec.kf_state = kalman.update(rec.kf_state, to_xywh(det));
        rec.det = det;
        rec.last_frame = frame_id;
        next_tracked.push_back(rec);
        out.detections.push_back(det);
        high_used[di] = true;
        unconfirmed_matched[ui] = true;
    }

    for (std::size_t i = 0; i < warped_unconfirmed.size(); ++i) {
        if (!unconfirmed_matched[i]) {
            next_removed.push_back(warped_unconfirmed[i]);
            ++out.stats.removed_tracks;
        }
    }

    for (std::size_t i = 0; i < predicted_tracked.size(); ++i) {
        if (!tracked_matched[i]) {
            next_lost.push_back(predicted_tracked[i]);
            ++out.stats.lost_tracks;
        }
    }

    const int ttl = max_time_lost(config);
    for (std::size_t i = 0; i < predicted_lost.size(); ++i) {
        if (lost_matched[i]) continue;
        if (frame_id - predicted_lost[i].last_frame > ttl) {
            next_removed.push_back(predicted_lost[i]);
            ++out.stats.removed_tracks;
            continue;
        }
        next_lost.push_back(predicted_lost[i]);
    }

    std::vector<TrackRecord> next_unconfirmed;
    for (std::size_t di = 0; di < high_dets.size(); ++di) {
        if (high_used[di]) continue;
        auto det = high_dets[di];
        if (det.score < config.new_track_thresh) continue;
        det.track_id = next_track_id++;
        det.track_state = TrackState::kNew;
        det.occluded = det.score < config.track_thresh;
        TrackRecord rec{};
        rec.det = det;
        rec.kf_state = kalman.initiate(to_xywh(det));
        rec.start_frame = frame_id;
        rec.last_frame = frame_id;
        if (frame_id == 1) {
            next_tracked.push_back(rec);
        } else {
            next_unconfirmed.push_back(rec);
        }
        out.detections.push_back(det);
        ++out.stats.new_tracks;
    }

    remove_duplicates(next_tracked, next_lost);

    std::stable_sort(out.detections.begin(), out.detections.end(), [](const Detection& lhs, const Detection& rhs) {
        return lhs.input_index < rhs.input_index;
    });

    tracked = std::move(next_tracked);
    lost = std::move(next_lost);
    unconfirmed = std::move(next_unconfirmed);
    removed = std::move(next_removed);
    return out;
}

}  // namespace botsort
