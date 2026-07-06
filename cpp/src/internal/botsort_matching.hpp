#pragma once

#include "botsort/types.hpp"

namespace botsort::internal {

float iou_cost(const Detection& a, const Detection& b);
float fuse_score(float iou_cost, float det_score);
bool classes_compatible(int track_class_id, int det_class_id);

}  // namespace botsort::internal

#include <utility>
#include <vector>

namespace botsort::internal {

struct AssignmentResult {
    std::vector<std::pair<int, int>> matches;
    std::vector<int> unmatched_rows;
    std::vector<int> unmatched_cols;
};

AssignmentResult linear_assignment(const std::vector<std::vector<float>>& cost_matrix, float thresh);

}  // namespace botsort::internal
