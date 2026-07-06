# C++ BoT-SORT Lite 说明

## 目标定位

`cpp/` 子目录提供一套面向工程集成的 C++ BoT-SORT 跟踪核心，目标是作为后续迁移到 `ssv` 的基础实现。

这套实现的优先级是：

- 核心跟踪流程正确
- 代码结构可维护、可移植
- 接口清晰，便于嵌入上层系统
- 具备基础测试与回归能力

它不是对 Python 运行时环境的直接搬运，也不是当前阶段追求逐浮点完全等价的复刻版本。

## 当前实现范围

当前 C++ 版本已经包含以下能力：

- 8 维 Kalman 状态：
  - `mean = [cx, cy, w, h, vx, vy, vw, vh]`
- Kalman 的 `initiate`、`predict`、`update`、`multi_predict`
- ByteTrack / BoT-SORT 风格的高低分两阶段关联
- 轨迹池状态管理：
  - `tracked`
  - `lost`
  - `unconfirmed`
  - `removed`
- `unconfirmed` 轨迹的匹配与移除逻辑
- `lost` 轨迹的重激活，保留原 `track_id`
- `tracked` / `lost` 尾部去重
- `sparse-opt-flow` GMC
- 可嵌入上层系统的公开 C++ 接口
- 基础单元测试与行为回归测试

## 与原算法的对齐原则

在已纳入本阶段范围的机制上，当前实现尽量与原 Python BoT-SORT 的处理顺序和状态语义保持一致。核心流程为：

1. 按阈值将检测拆分为高分框和低分框
2. 对 `tracked` / `lost` 轨迹做 Kalman 预测
3. 对预测状态应用 GMC
4. 用高分框做第一阶段关联
5. 用低分框对未匹配 `tracked` 轨迹做第二阶段关联
6. 用剩余高分框处理 `unconfirmed` 轨迹
7. 用剩余高分框创建新轨迹
8. 对超时 `lost` 轨迹做老化与移除
9. 在 `tracked` / `lost` 之间执行尾部去重

这里的目标是“流程级一致、原理级一致”，而不是把 Python 依赖栈完整搬入 C++。

## 明确不在当前范围内的内容

当前版本仍然是 `BoT-SORT Lite`，以下内容没有纳入：

- ReID / 外观特征
- FastReID 集成
- Python `lapjv` 依赖直接复用
- 跨摄像头跟踪
- 无框 `lost` / `removed` 事件输出
- 与 Python 逐帧逐浮点完全对拍证明

这些限制是当前阶段的有意裁剪，目的是优先满足工程落地和后续迁移需求。

## 匹配器说明

`src/botsort_matching.cpp` 当前使用的是多项式时间的 Hungarian 风格最小代价分配实现。

采用该实现的原因：

- Python 原项目依赖 `lap`
- C++ 版本需要保持较强自包含性，方便迁移到 `ssv`
- 工程集成不能继续保留之前指数复杂度的暴力搜索实现

当前匹配语义保持为：

- 高于阈值的代价视为不可匹配
- 显式保留 unmatched 行和列
- 使用全局最优匹配，而不是贪心局部最优

## 对外接口

主要公开头文件为：

- `include/botsort/tracker.hpp`
- `include/botsort/config.hpp`
- `include/botsort/types.hpp`

`BoTSortTracker` 提供两个入口：

- `update(detections)`
- `update(detections, frame_bgr)`

当启用 GMC 且上层可提供当前 BGR 帧时，应优先使用第二个接口。

## 工程实现说明

### 头文件边界

公开头通过 PIMPL 隐藏内部实现细节，避免上层工程依赖 `src/internal` 下的私有实现头文件。

### GMC 使用前提

当 `gmc_method == sparse-opt-flow` 时，调用方应提供连续、尺寸稳定的 BGR 帧。若帧不可用，跟踪器仍可工作，但 GMC 将退化为单位变换语义。

### 复杂度预期

- Kalman 本身开销较小
- 当前 assignment 已是多项式时间实现，可用于实际多目标场景
- GMC 开销与图像尺寸、纹理质量、运动状态有关

后续集成到 `ssv` 时，仍需要在目标流上做真实性能测量。

## 测试说明

当前测试覆盖以下内容：

- 配置校验
- Kalman 状态演化
- 匹配行为语义
- GMC 运动补偿
- 轨迹生命周期与状态切换

本地验证命令：

```bash
cmake -S cpp -B cpp/build
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```

如需复跑轻量性能基线，可执行：

```bash
cmake --build cpp/build --target botsort_bench
./cpp/build/botsort_bench
```

如需运行仓内 demo，可执行：

```bash
cmake --build cpp/build --target botsort_cli
./cpp/build/botsort_cli cpp/demo/sample_frames.json
./cpp/build/botsort_cli cpp/demo/ssv_contract_frames.json
./cpp/build/botsort_cli cpp/demo/gmc_real_frames.json
```

`botsort_cli` 兼容两种输入格式：

- 旧格式：顶层直接是按帧排列的 detection 数组
- 新格式：顶层是对象，包含 `config` 和 `frames`；每帧可选带 `image` 字段，用于 GMC 路径演练

### 新增 demo 说明

- `demo/sample_frames.json`：最小 smoke case，用于验证基础建轨与连续匹配
- `demo/ssv_contract_frames.json`：`ssv` 契约型样例，覆盖低分二阶段关联、空帧、`lost` 后重激活、类别约束导致的新建轨迹
- `demo/gmc_real_frames.json`：真实图片驱动的 GMC 样例，使用两张小尺寸 `ppm` 图片验证 `update(detections, frame_bgr)` 路径

当前 CLI 输出字段为：

- `frame`
- `det`
- `track_id`
- `state`
- `occluded`
- `class_id`

对外 C++ API 中，`UpdateResult::detections` 还会保留 `input_index`，用于把跟踪结果稳定回写到原始输入 detection。

说明：

- `gmc_real_frames.json` 中的 `image` 路径按输入 JSON 所在目录解析，便于后续迁移到外部工程时复用相对路径样例
- `ssv_contract_frames.json` 主要验证工程接入语义，不代表 `ssv` 内部数据结构已经在本仓库被完整模拟

## `ssv` 接入视角补充说明

### 输入契约建议

建议上层传入的单帧检测至少包含：

- `x1, y1, x2, y2`
- `score`
- `class_id`

其中：

- 坐标应处于同一图像坐标系
- `score` 应与检测模型输出保持一致，不要在进入 tracker 前做二次重标定
- 若 `class_id < 0`，当前实现会按“未知类别”处理，不阻断匹配

### 输出契约建议

当前 tracker 返回的是检测级结果，不返回独立的轨迹事件流。上层应消费：

- `input_index`
- `track_id`
- `track_state`
- `occluded`

推荐映射方式：

- 新轨迹写 `NEW`
- 已匹配或重激活轨迹写 `MATCHED`
- 无框的 `lost` / `removed` 状态只保存在 tracker 内部，不直接输出到 detection 列表

### 实例模型建议

建议在 `ssv` 中采用“一路视频流一个 tracker 实例”的模型。

不建议：

- 多路流共享同一个 `BoTSortTracker`
- 在不同分辨率或不同相机之间复用同一实例
- 在 tracker 生命周期中混用不同图像尺寸的数据流

原因是当前内部状态天然绑定单路时序、单路 GMC 历史和单路轨迹池。

### 线程模型建议

当前实现更适合作为单线程时序更新组件使用。

建议：

- 同一实例的 `update()` 调用按帧顺序串行执行
- 不要对同一实例并发调用 `update()`
- 若系统上层是多线程/异步流水线，应在进入 tracker 前保证帧序一致性

### 帧格式要求

当使用 `update(detections, frame_bgr)` 时，当前 GMC 路径默认要求：

- 输入为 BGR 三通道
- 同一路流连续帧尺寸一致
- `stride` 合法且与 `width` / 像素格式匹配

若上层不是 BGR：

- 可以在上层做一次明确格式转换后再传入
- 或在禁用 GMC 的情况下直接使用 `update(detections)`
- 当 GMC 已启用但某一帧没有可用图像时，当前实现会退化为单位变换并重置 GMC 历史；后续恢复图像输入时，会按新的第一帧重新初始化，而不会跨帧复用更早的光流参考

### 参数接入建议

后续迁到 `ssv` 时，建议至少暴露以下参数：

- `track_low_thresh`
- `track_high_thresh`
- `new_track_thresh`
- `match_thresh`
- `track_buffer`
- `frame_rate`
- `gmc_method`
- `gmc_downscale`
- `enable_score_fuse`
- `enable_class_constraint`

其中：

- 默认值应优先保持当前 C++ 基线行为稳定
- 不建议在没有场景数据支撑时过早扩展更多实验性参数

### 集成后的重点验证项

进入 `ssv` 后，建议优先验证：

- 检测框坐标是否和输入帧严格对齐
- 实际 `frame_rate` 与 tracker 配置是否一致
- 丢帧、空帧、无检测帧下的生命周期是否符合预期
- 移动相机场景下 GMC 是否确实带来收益
- 多目标密集场景下单帧耗时是否满足链路预算

## `ssv` 接入伪代码示意

### 单帧调用伪代码

```cpp
BoTSortTracker tracker(cfg);

for each frame:
    FrameDetections dets = convert_from_ssv_detection_store(...);

    if (gmc_enabled && have_bgr_frame) {
        FrameImageView view = make_bgr_view(mapped_frame);
        UpdateResult result = tracker.update(dets, view);
        write_tracking_fields_back(result.detections);
    } else {
        UpdateResult result = tracker.update(dets);
        write_tracking_fields_back(result.detections);
    }
```

### 推荐调用时序

建议在 `ssv` 中保持以下时序：

1. 上游检测模块产出当前帧检测列表
2. `ssvtrack` 从检测结果中整理出 tracker 输入结构
3. 若启用 GMC，则在当前帧 map 出 BGR 像素并构造 `FrameImageView`
4. 调用 `BoTSortTracker::update(...)`
5. 将返回结果中的 `track_id`、`track_state`、`occluded` 回写到上层检测结构
6. 后续 `ssvpub` / `ssvoverlay` 继续按既有字段契约透传和消费

### 接入实现边界建议

建议在 `ssv` 中按以下职责切分：

- `botsort` C++ core：
  - 只负责跟踪状态、匹配、GMC、输出检测级跟踪字段
- `ssvtrack` glue 层：
  - 属性解析
  - 帧 map / unmap
  - 检测结构转换
  - tracker 生命周期管理
  - 检测结果回写

这样可以避免把 GStreamer 细节耦合进跟踪核心，便于后续单测和独立演进。

### 常见接入错误

以下问题在接入时应重点避免：

- 同一 tracker 实例跨多路流复用
- 输入框坐标和实际帧尺寸不一致
- GMC 开启但传入的不是连续 BGR 帧
- 乱序帧直接喂给同一 tracker 实例
- 上层在 tracker 前对 score 做不透明重写，导致阈值语义失真

## 面向 `ssv` 的迁移建议

推荐把该子目录视为“跟踪核心库”，而不是完整应用。

集成时建议：

1. 把 GStreamer glue、帧映射、元数据回写留在上层
2. 由上层把检测列表和可选 BGR 帧传给 `BoTSortTracker`
3. 把返回的检测级跟踪字段映射回 `ssv` 的字段契约

迁移前建议确认：

- 目标帧格式与拷贝成本
- tracker 的实例生命周期
- 多路流是否一流一实例
- 真实工作负载下的目标数量上限

## 轻量性能基线

基于当前 `cpp/build/libbotsort.a` 做过一轮轻量性能检查，测试目标是判断工程接入量级是否可接受，而不是形成正式 benchmark 结论。

测试方式概述：

- 单机本地运行
- 240 帧合成序列
- 分别测试 10 / 30 / 50 个目标
- 分别测试 GMC 关闭和 GMC 开启
- 统计 `tracker.update()` 平均单帧耗时

测得结果：

- 10 目标，GMC 关闭：约 `0.260 ms/frame`，约 `3845 FPS`
- 30 目标，GMC 关闭：约 `3.186 ms/frame`，约 `314 FPS`
- 50 目标，GMC 关闭：约 `13.064 ms/frame`，约 `76.5 FPS`
- 10 目标，GMC 开启：约 `5.165 ms/frame`，约 `193.6 FPS`
- 30 目标，GMC 开启：约 `8.374 ms/frame`，约 `119.4 FPS`
- 50 目标，GMC 开启：约 `18.054 ms/frame`，约 `55.4 FPS`

解释建议：

- 当前 tracker 主流程本身开销较低
- 开启 GMC 后，主要额外成本来自图像运动补偿
- 在 50 目标量级下，当前实现仍处于可用于单路实时链路的区间

注意：

- 以上结果基于本仓库当前实现和合成输入，不等同于 `ssv` 实际链路最终表现
- 真正集成到 `ssv` 后，仍需结合真实分辨率、真实检测密度、真实帧格式和上层拷贝成本重新测量

## 当前状态结论

当前 `cpp/` 子目录适合作为后续 `ssv` 集成的工程基线。

建议对外表述为：

`基于原始算法主流程实现的 C++ BoT-SORT Lite`

不建议表述为：

`与 Python 完整等价的全量 BoT-SORT 实现`
