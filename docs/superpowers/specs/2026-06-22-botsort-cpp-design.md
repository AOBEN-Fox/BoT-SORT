# BoT-SORT C++ 改造设计

## 背景

当前仓库保留的是 Python 版 BoT-SORT 实现，核心逻辑集中在 `tracker/bot_sort.py`、`tracker/kalman_filter.py`、`tracker/matching.py`、`tracker/gmc.py` 和 `tracker/basetrack.py`。后续目标不是在目标项目中嵌入 Python 运行时，而是将其核心算法迁移为可嵌入的 C++ 实现，服务于 `/mnt/work/ai-video-analysis/ssv` 中的 `ssvtrack` 跟踪增强工作。

`/mnt/work/ai-video-analysis/ssv/docs/specs/2026-06-17-T2-BoT-SORT跟踪增强预研-spec.md` 已经明确约束了迁移边界：

- 保留 BoT-SORT 的 8 维 Kalman、三轨迹池状态机和两阶段关联。
- 本阶段不接入 ReID，但需要预留后续扩展空间。
- 本阶段保留 GMC，仅支持 `none` 和 `sparse-opt-flow`。
- 输出仍以 detection 级字段为主，兼容 `track_id`、`track_state` 和 `occluded` 契约。
- 多类别输入和 `class_id` 匹配约束需要从第一版保留。

本设计面向当前仓库的改造方案，目标是在仓库内先形成一个可验证的 `C++ library + CLI/demo` 原型，其接口和行为尽量贴近后续 `ssvtrack` 集成方式。

## 目标

本阶段设计目标如下：

1. 在当前仓库内提供一个可编译、可测试的 `BoT-SORT Lite` C++ core。
2. 对外提供接近 `ssvtrack` 的帧级调用接口，而不是通用 Python 绑定或离线评测脚本。
3. 第一版保留多类别输入和 `class_id` 约束。
4. 第一版保留 `none` 和 `sparse-opt-flow` GMC。
5. 输出保持 detection 级跟踪结果，不输出无框轨迹事件。
6. 为后续迁移到 `ssv` 保留清晰的模块边界和最小胶水层。

## 一致性约束

本阶段对“一致性”的定义不是“完整复刻全部原仓库能力”，而是对已纳入范围的 BoT-SORT 子机制保持严格对齐。

约束如下：

- 凡纳入本阶段范围的 BoT-SORT 子机制，原则上按原始 Python 实现的状态定义、处理顺序和语义严格对齐，不做算法性改写。
- 严格对齐的范围包括：
  - 8 维状态建模 `cx, cy, w, h, vx, vy, vw, vh`
  - `New / Tracked / Lost / Removed` 生命周期语义
  - 检测高低分分组
  - `tracked + lost` 预测
  - GMC 在 Kalman 预测之后、数据关联之前介入
  - 第一阶段高分关联
  - 第二阶段低分关联
  - `unconfirmed` 轨迹处理
  - 新轨迹初始化
  - `Lost` 超时清理与 duplicate removal
- 未纳入本阶段的机制，如 ReID 和其相关融合路径，不做一致性承诺，只明确为裁剪范围。
- “原理和流程严格一致”不等同于“逐帧数值结果严格一致”；数值实现可能因 Python 与 C++ 依赖差异出现轻微偏差，需通过后续对齐测试验证。

## 非目标

本阶段不包含以下内容：

- Python 绑定或 Python extension。
- ReID、FastReID、embedding 距离或外观融合。
- 完整的 MOTChallenge 指标对齐或离线评测工具链。
- 轨迹级事件输出，如显式 `LOST` / `DEAD` 轨迹列表。
- ORB、SIFT、ECC 或文件驱动的 GMC。
- 脱离 `ssv` 场景的通用 SDK 化封装。
- 直接修改 `/mnt/work/ai-video-analysis/ssv` 代码。

## 方案选择

本次设计在三种可能路线中选择“贴近 `ssvtrack` 的业务化 core”：

1. `ssv-shaped core`
   面向后续嵌入 `ssvtrack`，对外以帧级 detections 和可选 BGR frame 为输入，直接返回 detection 级跟踪结果。
2. `generic tracker engine`
   抽象成通用 MOT 引擎，再额外做 `ssv` 适配层。
3. `thin engine + ssv adapter`
   保留小型通用 core，同时在仓库内做一层 `ssv` 风格适配。

最终选择以方案 1 为主，并在内部实现上借鉴方案 3 的模块拆分方式。理由如下：

- 后续迁移目标明确，优先减少从本仓库迁往 `ssv` 时的接口重构。
- 当前首要价值是验证“C++ 核心能否替代 Python 实现”，不是沉淀一个通用 MOT SDK。
- 通过内部模块拆分，仍可避免算法实现重新耦合到单个大文件中。

## 总体架构

整体产物定义为 `BoTSORT Lite C++ Core`，包含一个主 tracker 对象和一个 CLI/demo 驱动层。

### 对外接口

建议主接口暴露为两个重载：

```cpp
UpdateResult update(const FrameDetections& detections);
UpdateResult update(const FrameDetections& detections, const FrameImageView& frame_bgr);
```

语义如下：

- `update(detections)` 用于 GMC 关闭或无视频帧输入场景。
- `update(detections, frame_bgr)` 用于 GMC 开启场景。
- 外部只需按帧喂入 detections 和可选 BGR 图像，不需要接触内部轨迹池。

### 输入输出契约

输入 detection 至少包含：

- `x1, y1, x2, y2`
- `score`
- `class_id`
- `class_name` 可选

输出 detection 级结果包含：

- `track_id`
- `track_state`
- `occluded`

其中：

- 新创建轨迹对应 detection 标记为 `NEW`。
- 匹配已有 `Tracked` 或重激活 `Lost` 轨迹对应 detection 标记为 `MATCHED`。
- `Lost` 和 `Removed` 轨迹仅保存在 tracker 内部，不直接输出。

### 内部结构

Tracker 内部保留 Python 版 BoT-SORT 的核心结构：

- 8 维 Kalman 状态。
- `tracked / lost / removed` 三个轨迹池。
- 高低分两阶段关联。
- GMC 先估计再作用到预测轨迹。
- 多类别约束。

本阶段不保留：

- ReID 模块。
- 轨迹级无框事件对外输出。

## 模块划分

建议 C++ 部分拆成 5 个核心模块和 2 个入口层。

### `botsort_types`

定义稳定的数据结构：

- `Detection`
- `FrameDetections`
- `TrackState`
- `TrackerConfig`
- `UpdateResult`
- `DebugStats`
- `Affine2x3`
- `FrameImageView`

职责是隔离算法层和 CLI/demo，并为后续迁移到 `ssv` 提供可复用类型边界。

### `botsort_track`

对应 Python 的 `STrack`。

负责：

- 单条轨迹状态与生命周期。
- bbox 格式转换。
- `activate`
- `predict`
- `update`
- `reactivate`
- `mark_lost`
- `mark_removed`

不负责全局匹配和轨迹池管理。

### `botsort_kalman`

对应 Python 的 `KalmanFilter`。

负责：

- `initiate`
- `predict`
- `multi_predict`
- `project`
- `update`
- 可选 `gating_distance`

此模块应尽量保持数学纯净，仅面向固定维度向量和矩阵，不依赖业务对象。

### `botsort_matching`

对应 Python 的 `matching.py`，但第一版进行裁剪，仅保留：

- IoU cost
- score fuse
- Hungarian 或 LAP assignment
- duplicate removal
- class compatibility mask

类别不兼容的 detection 和 track 在 cost matrix 阶段直接标记为不可匹配，而不是在匹配后再过滤。

### `botsort_gmc`

对应 Python 的 `gmc.py`，第一版仅保留：

- `none`
- `sparse-opt-flow`

负责：

- 接收当前 BGR frame。
- 管理前一帧灰度图和关键点。
- 估计当前帧相对前一帧的 `2x3` affine。
- 失败时返回 identity。

它是独立的帧间运动估计器，不与 tracker 轨迹状态直接耦合。

### `botsort_tracker`

对应 Python 的 `BoTSORT.update()` 主流程，负责全局编排：

- 检测过滤与高低分分组
- 轨迹池准备
- Kalman `multi_predict`
- GMC 仿射估计与轨迹补偿
- 第一阶段高分匹配
- 第二阶段低分匹配
- unconfirmed 处理
- 新轨迹初始化
- lost / removed 清理
- 当前帧 detection 级输出生成

### `demo/cli`

CLI 仅负责样例输入解析、调用 tracker、打印或导出结果，不包含算法逻辑。

## 建议目录结构

建议新增如下目录结构：

```text
cpp/
  include/botsort/
    config.hpp
    tracker.hpp
    types.hpp
  src/
    botsort_gmc.cpp
    botsort_kalman.cpp
    botsort_matching.cpp
    botsort_track.cpp
    botsort_tracker.cpp
    types.cpp
  demo/
    botsort_cli.cpp
  tests/
    ...
```

如果构建系统需要补充 `CMakeLists.txt` 或对应构建描述文件，应围绕该结构扩展，而不是把算法实现散落回 Python 项目目录。

## 单帧数据流

### 输入过滤

每帧首先执行输入过滤：

- 丢弃 `score < track_low_thresh` 的检测。
- 其余检测按 `track_high_thresh` 分为 high / low 两组。
- 非法 bbox，如 `x2 <= x1` 或 `y2 <= y1`，直接过滤。

### 轨迹池准备

每帧准备三个逻辑池：

- `tracked_pool`：已确认且当前活跃轨迹
- `unconfirmed_pool`：尚未确认的短生命周期轨迹
- `lost_pool`：短期丢失、允许重激活轨迹

第一阶段匹配池由 `tracked_pool + lost_pool` 组成。

### 运动预测

在第一阶段关联前：

- 对匹配池执行 `multi_predict()`。
- 对非 `Tracked` 状态轨迹沿用 Python 版语义，在预测前将速度项清零，避免长期丢失后轨迹发散。

### GMC

若配置为 `none`，直接使用 identity affine。

若配置为 `sparse-opt-flow` 且调用方提供当前帧 BGR 图像，则：

1. 基于上一帧和当前帧估计 `2x3` affine。
2. 将该 affine 应用到 `strack_pool` 和 `unconfirmed_pool` 的 mean/covariance。

若 GMC 估计失败或关键点不足，则当前帧降级为 identity，不中断跟踪主流程。

若配置启用了 GMC，但调用的是 `update(detections)` 无图像接口，也使用 identity，并在调试统计中记录降级。

### 第一阶段关联

第一阶段使用 high detections 与 `tracked + lost` 做关联：

- 基础 cost 为 `1 - IoU`
- 默认启用 score fuse
- 当轨迹和检测的 `class_id` 都大于等于 0 且不相等时，该配对标记为不可匹配

匹配结果处理：

- `Tracked` 命中轨迹执行 `update`
- `Lost` 命中轨迹执行 `reactivate(new_id=false)`

### 第二阶段关联

第一阶段未匹配且状态仍为 `Tracked` 的轨迹，与 low detections 再做一次 IoU 关联。

这一阶段仍保留类别约束。匹配成功则 `update`，否则 `mark_lost`。

### Unconfirmed 处理

`unconfirmed` 轨迹仅与第一阶段剩余的 high detections 匹配：

- 匹配成功则确认并 `update`
- 未匹配则 `mark_removed`

### 新轨迹初始化

剩余 high detections 中，满足 `score >= new_track_thresh` 的检测初始化为新轨迹。

当前帧对应 detection 输出：

- `track_id >= 1`
- `track_state = NEW`

### 轨迹池清理与去重

每帧结束时：

- `frame_id - end_frame > max_time_lost` 的 `lost` 轨迹转为 `removed`
- 合并 `activated`、`refound`、`lost`、`removed` 集合
- 进行 duplicate removal，高重叠时保留生命周期更长的轨迹

### 输出写回

只对当前帧成功匹配或新建的 detection 写入最终跟踪字段：

- `track_id`
- `track_state`
- `occluded = score < track_thresh`

`Lost` / `Removed` 轨迹不单独输出。未参与建轨或匹配的保留 detection 是否返回，由接口实现决定；建议 `UpdateResult` 返回过滤后且已写 tracking 字段的 detection 列表，以贴近后续 `ssvtrack` 的使用方式。

## 配置设计

建议提供统一的 `TrackerConfig`：

- `track_low_thresh`
- `track_high_thresh`
- `new_track_thresh`
- `match_thresh`
- `track_buffer`
- `frame_rate`
- `track_thresh`
- `gmc_method`
- `gmc_downscale`
- `enable_score_fuse`
- `enable_class_constraint`

其中：

- `max_time_lost = frame_rate / 30 * track_buffer`
- `track_thresh` 仅用于 `occluded` 语义，不直接参与数据关联

### 建议默认值

建议默认值与 `ssv` 预研 spec 保持一致：

- `track_low_thresh = 0.1`
- `track_high_thresh = 0.6`
- `new_track_thresh = 0.7`
- `match_thresh = 0.8`
- `track_buffer = 30`
- `frame_rate = 30`
- `track_thresh = 0.5`
- `gmc_method = sparse_opt_flow`
- `gmc_downscale = 2`
- `enable_score_fuse = true`
- `enable_class_constraint = true`

## 多类别与类别约束

第一版必须保留多类别输入。

匹配规则定义如下：

- 当 track 和 detection 的 `class_id` 都大于等于 0 且不相等时，禁止匹配。
- `class_id == -1` 视为未知类别，可与任意类别候选继续参与匹配。

这样既满足 `ssv` 侧对类别约束的契约要求，也允许未来接入不完整检测流时保持兼容性。

## 降级与错误处理

### 构造期硬错误

以下情况视为启动配置错误，应直接阻止构造成功：

- 阈值不在 `[0, 1]`
- `frame_rate <= 0`
- `track_buffer < 0`
- 未知 `gmc_method`

### 运行期软错误

以下情况不应中断 tracking 主流程：

- GMC 初始化失败
- GMC 单帧估计失败
- 启用 GMC 但本帧无图像输入
- 某帧无 detections
- 某帧关键点不足

这些情况统一降级为 identity warp 或空输出，并在调试统计中记录。

### 调试统计

建议 `UpdateResult` 附带轻量 `DebugStats`：

- `frame_id`
- `input_count`
- `filtered_count`
- `high_count`
- `low_count`
- `matched_first_stage`
- `matched_second_stage`
- `new_tracks`
- `lost_tracks`
- `removed_tracks`
- `gmc_applied`
- `gmc_fallback_identity`

便于后续与 Python 行为比对，以及迁移到 `ssv` 时做灰度观察。

## 测试策略

测试分为三层。

### 数学与基础行为测试

覆盖：

- `botsort_kalman`
  - `initiate/predict/update` 数值稳定性
  - `multi_predict` 与逐条 `predict` 的一致性
- `botsort_matching`
  - IoU cost
  - score fuse
  - class constraint
  - duplicate removal
- `botsort_gmc`
  - 首帧 identity
  - 点不足时 identity
  - 简单平移场景下估计近似正确

### 状态机与流程测试

覆盖：

- 新检测创建轨迹，输出 `NEW`
- 连续帧稳定匹配，输出 `MATCHED`
- 短时消失进入 `Lost`
- `Lost` 在缓冲期内被重激活且保留原 ID
- 超时 `Lost` 转 `Removed`
- second association 用 low-score 检测救回轨迹
- `unconfirmed` 未再次命中时被移除
- 多类别不兼容时不匹配
- `class_id = -1` 走兼容路径

### 接口级测试

覆盖：

- `update(detections)` 路径
- `update(detections, frame_bgr)` 路径
- GMC 开启但无 frame 时的 identity 降级
- 空 detection、非法 bbox、全低分输入
- 输出字段契约：
  - `track_id`
  - `track_state`
  - `occluded`

## CLI/demo 范围

第一版 CLI/demo 只承担验证和回归职责，不做完整视频应用。

建议支持：

- 输入逐帧 detections 的 JSON 或 CSV
- 可选输入逐帧图像目录，用于 GMC
- 每帧打印或导出 detection 级结果
- 输出调试统计
- 支持命令行覆盖配置参数

这样既满足当前仓库内验证需要，也方便为后续 `ssv` 联调准备样例数据。

## 首阶段交付范围

第一阶段交付应严格限定为：

1. 一个可编译的 C++ tracker library
2. 一个可运行的 CLI/demo
3. 基础单元测试和流程测试
4. 多类别约束支持
5. `none / sparse-opt-flow` GMC
6. detection 级输出契约
7. 接近 `ssvtrack` 的帧级接口

第一阶段不交付：

- Python 绑定
- ReID
- 轨迹级事件输出
- 完整 MOTChallenge 评测链路
- 直接 `ssv` 集成代码

## 实施后续

在用户确认本设计后，下一步应单独生成实现计划，细化为可执行任务序列，包括：

- 构建系统接入
- 类型与接口定义
- Kalman / matching / GMC / tracker 的逐步实现
- CLI/demo 接入
- 单元测试与流程测试
- 与 Python 行为差异的最小化验证

该计划应作为独立文档生成，不与本设计文档混写。
