#include "botsort/types.hpp"
#include "src/internal/botsort_matching.hpp"

#include <chrono>
#include <stdexcept>
#include <vector>

static void expect_class_constraint() {
    botsort::Detection det_a{};
    det_a.x1 = 0.0F;
    det_a.y1 = 0.0F;
    det_a.x2 = 10.0F;
    det_a.y2 = 10.0F;
    det_a.score = 0.9F;
    det_a.class_id = 1;

    botsort::Detection det_b{};
    det_b.x1 = 0.0F;
    det_b.y1 = 0.0F;
    det_b.x2 = 10.0F;
    det_b.y2 = 10.0F;
    det_b.score = 0.9F;
    det_b.class_id = 2;

    const float cost = botsort::internal::iou_cost(det_a, det_b);
    if (cost != 0.0F) {
        throw std::runtime_error("identical boxes should have zero iou cost");
    }
    if (!botsort::internal::classes_compatible(1, -1)) {
        throw std::runtime_error("unknown class should match");
    }
    if (botsort::internal::classes_compatible(1, 2)) {
        throw std::runtime_error("different known classes must not match");
    }
}

static void expect_score_fuse() {
    const float fused = botsort::internal::fuse_score(0.5F, 0.8F);
    if (fused != 0.6F) {
        throw std::runtime_error("score fuse should match the Python BoT-SORT formula");
    }
}

static void expect_global_assignment_beats_greedy() {
    const std::vector<std::vector<float>> cost = {
        {0.20F, 0.21F},
        {0.19F, 0.90F},
    };
    const auto result = botsort::internal::linear_assignment(cost, 1.0F);
    if (result.matches.size() != 2) {
        throw std::runtime_error("global assignment should match both rows");
    }
    bool saw_row0_col1 = false;
    bool saw_row1_col0 = false;
    for (const auto& match : result.matches) {
        if (match.first == 0 && match.second == 1) saw_row0_col1 = true;
        if (match.first == 1 && match.second == 0) saw_row1_col0 = true;
    }
    if (!saw_row0_col1 || !saw_row1_col0) {
        throw std::runtime_error("linear assignment should prefer the lower total-cost pairing over the greedy local minimum");
    }
}

static void expect_dense_assignment_scales_beyond_bruteforce() {
    std::vector<std::vector<float>> cost(8, std::vector<float>(8, 0.25F));
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            cost[r][c] += static_cast<float>((r + c) % 3) * 0.01F;
        }
        cost[r][r] = 0.05F + static_cast<float>(r) * 0.01F;
    }

    const auto start = std::chrono::steady_clock::now();
    const auto result = botsort::internal::linear_assignment(cost, 1.0F);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();

    if (result.matches.size() != 8) {
        throw std::runtime_error("dense assignment should still return a full optimal matching");
    }
    if (elapsed_ms > 50) {
        throw std::runtime_error("linear assignment should scale beyond brute-force search on dense 8x8 inputs");
    }
}

int main() {
    expect_class_constraint();
    expect_score_fuse();
    expect_global_assignment_beats_greedy();
    expect_dense_assignment_scales_beyond_bruteforce();
    return 0;
}
