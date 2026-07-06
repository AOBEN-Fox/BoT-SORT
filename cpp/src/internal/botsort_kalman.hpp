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
