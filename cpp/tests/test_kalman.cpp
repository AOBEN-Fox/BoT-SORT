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
    if (!(updated.mean[0] > predicted.mean[0] && updated.mean[0] < 55.0F) ||
        !(updated.mean[1] > predicted.mean[1] && updated.mean[1] < 79.0F)) {
        throw std::runtime_error("update should move state toward the measurement");
    }
    const auto batch = kf.multi_predict({state});
    if (batch.size() != 1 || batch.front().mean[0] != 53.0F) {
        throw std::runtime_error("multi_predict should mirror predict");
    }
}

static void expect_kalman_uses_full_motion_covariance_and_soft_update() {
    botsort::internal::KalmanFilter kf;
    auto state = kf.initiate({50.0F, 80.0F, 20.0F, 40.0F});

    if (std::fabs(state.covariance[9] - 16.0F) > 1e-4F) {
        throw std::runtime_error("initiate should scale covariance by box size");
    }
    if (std::fabs(state.covariance[36] - 1.5625F) > 1e-4F) {
        throw std::runtime_error("initiate should seed velocity covariance");
    }

    state.mean[4] = 3.0F;
    state.mean[5] = -2.0F;
    state.mean[6] = 1.0F;
    state.mean[7] = -1.0F;
    const auto predicted = kf.predict(state);
    if (predicted.covariance[4] == 0.0F || predicted.covariance[32] == 0.0F) {
        throw std::runtime_error("predict should propagate covariance across position and velocity");
    }

    const auto updated = kf.update(predicted, {60.0F, 70.0F, 24.0F, 38.0F});
    if (!(updated.mean[0] > predicted.mean[0] && updated.mean[0] < 60.0F)) {
        throw std::runtime_error("update should blend prediction with measurement instead of snapping");
    }
    if (!(updated.mean[1] < predicted.mean[1] && updated.mean[1] > 70.0F)) {
        throw std::runtime_error("update should correct toward the measurement");
    }
}

int main() {
    expect_initiate_and_predict();
    expect_update_and_multi_predict();
    expect_kalman_uses_full_motion_covariance_and_soft_update();
    return 0;
}
