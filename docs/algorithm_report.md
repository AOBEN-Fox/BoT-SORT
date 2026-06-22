# BoT-SORT 算法原理深度分析报告

> **BoT-SORT: Robust Associations Multi-Pedestrian Tracking**  
> 论文: https://arxiv.org/abs/2206.14651  
> 代码库: NirAharon/BoT-SORT (基于 ByteTrack 和 FastReID)

---

## 目录

1. [总体架构概览](#1-总体架构概览)
2. [核心模块详解](#2-核心模块详解)
   - [2.1 检测器 (YOLOX / YOLOv7)](#21-检测器-yolox--yolov7)
   - [2.2卡尔曼滤波器 (Kalman Filter)](#22-卡尔曼滤波器-kalman-filter)
   - [2.3 相机运动补偿 (GMC)](#23-相机运动补偿-gmc)
   - [2.4 数据关联 (Data Association)](#24-数据关联-data-association)
   - [2.5 重识别模块 (ReID)](#25-重识别模块-reid)
3. [BoT-SORT 核心创新点](#3-bot-sort-核心创新点)
4. [完整算法伪代码](#4-完整算法伪代码)
5. [多类别扩展 (MC-BoT-SORT)](#5-多类别扩展-mc-bot-sort)
6. [关键参数与调优](#6-关键参数与调优)
7. [与 SORT / DeepSORT / ByteTrack 对比](#7-与-sort--deepsort--bytetrack-对比)
8. [参考资料](#8-参考资料)

---

## 1. 总体架构概览

BoT-SORT 是一个 **基于检测的多目标跟踪 (Detection-Based Tracking, DBT)** 框架，其核心思想是 **"先检测后关联"**。

### 整体流程

```mermaid
flowchart TD
    A["输入视频帧"] --> B["1. 目标检测<br/>YOLOX / YOLOv7<br/>输出: bbox + score + cls"]
    B --> C["2. 检测框过滤<br/>score &lt; track_low_thresh 丢弃<br/>分为 high-score + low-score 两组"]
    C --> D["3. 相机运动补偿 GMC<br/>方法: ORB / SIFT / ECC / 稀疏光流<br/>输出: 仿射矩阵 H(2×3)"]
    D --> E["4. 卡尔曼滤波预测<br/>状态: [x, y, w, h, vx, vy, vw, vh]<br/>应用 GMC 变换到预测状态"]
    E --> F["5. 第一阶段关联 (高分框)<br/>代价: IoU + ReID(可选)<br/>匈牙利算法求解"]
    F --> G["6. 第二阶段关联 (低分框)<br/>仅用 IoU 距离<br/>与未匹配 tracked tracks 关联"]
    G --> H["7. 未确认轨迹处理 + 新轨迹初始化"]
    H --> I["8. 轨迹状态更新<br/>tracked / lost / removed<br/>去重 + 合并"]
    I --> J["输出轨迹"]
```
### 代码级执行流程（mc_bot_sort.py `BoTSORT.update()`）

```mermaid
flowchart TD
    IN["检测输入 [x1,y1,x2,y2,score,cls]"] --> F1{"score < track_low_thresh?"}
    F1 -->|是| DROP["丢弃<br/>(269-274)"]
    F1 -->|否| F2{"score > track_high_thresh?"}
    F2 -->|是: 高分| REID["ReID 特征提取<br/>可选: --with-reid<br/>(291-292)"]
    REID --> KF1["KF 预测<br/>(317-318)"]
    KF1 --> GMC1["GMC 校正<br/>(320-323)"]
    GMC1 --> COST1["IoU + fuse_score 代价<br/>(326-330)"]
    COST1 --> HUN1["匈牙利匹配 lapjv<br/>(350)"]
    HUN1 -->|匹配| KFU1["KF update / re_activate<br/>(352-360)"]
    KFU1 --> OUT
    HUN1 -->|未匹配| MATCH2["第二次关联: 低分框<br/>仅 IoU, thresh=0.5<br/>(362-400)"]
    MATCH2 -->|仍不匹配| LOST["mark_lost<br/>(396-400)"]
    LOST --> OUT
    MATCH2 -->|匹配| KFU1
    HUN1 -->|剩余高分检测| UNCF["unconfirmed + 剩余高分<br/>IoU + fuse_score<br/>thresh=0.7<br/>(402-414)"]
    UNCF -->|匹配| KFU1
    UNCF -->|不匹配| REM["mark_removed<br/>(411-414)"]
    REM --> OUT

    F2 -->|否: 低分| LOWP["低分组<br/>track_low_thresh &lt; score &lt; track_high_thresh<br/>(362-374)"]
    LOWP --> MATCH3["仅与首次未匹配 tracked 关联<br/>IoU, thresh=0.5<br/>(375-400)"]
    MATCH3 -->|匹配| KFU1
    MATCH3 -->|不匹配| TRASH["丢弃 (低分不建新轨迹)"]

    subgraph NEWTRACK["新轨迹与清理"]
        NEW["剩余高分 > new_track_thresh<br/>(416-423)"] --> ACT["KF initiate 新建轨迹<br/>kalman_filter.py:55-86"]
        EXP["丢失 > max_time_lost<br/>(425-429)"] --> RM
        ACT --> MRG
        RM --> MRG["合并 + 去重(IoU<0.15)<br/>(431-439, 473-486)"]
    end
    MRG --> OUT["输出 tracked_stracks<br/>(442-445)"]
```
### 状态机

```mermaid
stateDiagram-v2
    [*] --> New : 新检测框
    New --> Tracked : activate()
    Tracked --> Tracked : 每帧 update()
    Tracked --> Lost : mark_lost()
    Lost --> Tracked : re_activate() 找回
    Lost --> Removed : 超过 max_time_lost
    Removed --> [*]
```
---

## 2. 核心模块详解

### 2.1 检测器 (YOLOX / YOLOv7)

BoT-SORT 支持两种检测器后端：

| 检测器 | 特点 | 支持 |
|--------|------|------|
| **YOLOX** | Anchor-free, decoupled head, SimOTA | `tools/track.py` |
| **YOLOv7** | RepConv, trainable bag-of-freebies | `tools/track_yolov7.py` |

检测器输出: `[x1, y1, x2, y2, score, class_id]` (YOLOX 还可能输出 6 维以上的 ReID 特征向量)

### 2.2 卡尔曼滤波器 (Kalman Filter)——运动状态估计

#### 2.2.1 为什么需要卡尔曼滤波器？

在多目标跟踪中，卡尔曼滤波器解决了一个根本问题：**如何利用运动模型来预测目标在下一帧的位置？** 如果没有预测，每一帧都需要对所有检测框做全排列匹配（O(n!) 复杂度），而有了预测位置做引导，我们可以在预测点附近局部搜索最佳匹配，将复杂度降到 O(n³)（匈牙利算法），并大幅减少身份切换（ID Switch）。

Kalman滤波器的核心思想是**贝叶斯递推**：在每一时刻，我们维护目标状态的后验分布 $p(x_k | z_{1:k})$（给定所有历史观测的状态分布），然后通过两步循环递推：
- **预测步 (Time Update)**: 由运动模型推演出先验 $p(x_k | z_{1:k-1})$
- **更新步 (Measurement Update)**: 用新观测 $z_k$ 修正，得到后验 $p(x_k | z_{1:k})$

对于线性高斯系统（运动模型线性、噪声高斯），Kalman滤波器的后验分布本身也是高斯分布，且均值和协方差的递推有**闭合解析解**，这便是 Kalman Filter 的高效之处。

#### 2.2.2 状态空间选择：8维 vs 7维的设计哲学

这是 BoT-SORT 最重要的理论贡献之一。我们深入分析两种建模的数学含义：

```
传统 SORT / DeepSORT (7维状态):
    x = [cx, cy, s, r, v_cx, v_cy, v_s]^T
    其中: s = w × h (面积),  r = w / h (宽高比)

BoT-SORT (8维状态):
    x = [cx, cy, w, h, v_x, v_y, v_w, v_h]^T
    其中: w, h 为检测框的实际宽度和高度
```

**7维状态的理论缺陷**：

传统 7 维状态只建模了面积的变化速度 $v_s$，却**没有建模纵横比的变化速度** $v_r$。这意味着系统隐式假设 $r = w/h$ 在跟踪全程保持不变。数学上：

给定 $x_k = [cx, cy, s, r, v_{cx}, v_{cy}, v_s]^T$，从 $s$ 和 $r$ 还原宽高需要：
> $w = \sqrt{s \cdot r}$ ,  $h = \sqrt{s / r}$

当目标转体或姿态变化时，$r$ 实际会变化，而 7 维状态强制 $r$ 不变，导致：
- 预测框和真实检测框之间存在**系统性形状偏差**
- 卡尔曼增益的更新被误导，因为它假设残差来自观测噪声而非模型错误
- 对于行人转身、车辆转弯等尺度变化的场景，匹配准确率下降

**8维状态的数学优势**：

直接建模 $w$ 和 $h$ 意味着：
- $w$ 和 $h$ 各自拥有独立的速度分量 $v_w$ 和 $v_h$
- 观测方程直接从状态提取：$z = [cx, cy, w, h]^T = H \cdot x$，无需推导
- 宽高可以**独立地、线性地**变化，系统拥有更大的自由度来适应任意尺度的变化

从信息论的角度看：7维状态需要从4维观测中反推面积变化，这是一个欠定问题；8维状态为每个可观测量都配备了独立的速度分量，构成了一个完整的全秩系统。

#### 2.2.3 运动与观测模型的严格数学推导

**常速度运动模型 (Constant Velocity Model)** 假设目标的加速度是白噪声，即速度在每一步被高斯过程噪声扰动：

> $x_k = F \cdot x_{k-1} + w_k, \quad w_k \sim \mathcal{N}(0, Q)$

展开到每个分量（$\Delta t = 1$）：

$$\begin{bmatrix} cx \\ cy \\ w \\ h \\ v_x \\ v_y \\ v_w \\ v_h \end{bmatrix}_{k} = 
\begin{bmatrix} 1 & 0 & 0 & 0 & 1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 & 0 & 1 & 0 & 0 \\
0 & 0 & 1 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1 & 0 & 0 & 0 & 1 \\
0 & 0 & 0 & 0 & 1 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 1 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 1 \end{bmatrix}
\begin{bmatrix} cx \\ cy \\ w \\ h \\ v_x \\ v_y \\ v_w \\ v_h \end{bmatrix}_{k-1} + w_k$$

物理含义：$cx_{k} = cx_{k-1} + v_x \cdot \Delta t$，位置由先前位置加上速度乘以时间得到。同理宽高也遵循类似运动规律。

**线性观测模型** 直接提取位置和尺度，忽略速度（速度不可直接观测）：

$$z_k = \begin{bmatrix} 1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 1 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 1 & 0 & 0 & 0 & 0 \end{bmatrix} x_k + v_k, \quad v_k \sim \mathcal{N}(0, R)$$

**过程噪声协方差 Q 的设计原理**：

BoT-SORT 采用了**尺度自适应的噪声模型**——噪声标准差与目标尺寸成正比：

$$\sigma_{pos} = \frac{w}{20}, \quad \sigma_{vel} = \frac{w}{160}$$

设计动机：
- **大目标 → 大噪声**：大目标（如近距离行人）的运动预测不确定性更大，因为其速度变化可能更剧烈
- **小目标 → 小噪声**：远处小目标的运动更平稳，应该给予更高的预测置信度
- $\sigma_{vel} = \sigma_{pos}/8$：反映了"位置噪声 >> 速度噪声"的先验（1/8 的比例是从经验中得出的，代表速度受扰动的程度约为位置的 1/8）
- 这种自适应噪声设计使 BoT-SORT 能同时处理不同尺度的目标，而无需针对每个目标大小调整参数

$$Q = \text{diag}(\sigma_{pos}^2(cx), \sigma_{pos}^2(cy), \sigma_{pos}^2(w), \sigma_{pos}^2(h), \sigma_{vel}^2(v_x), \sigma_{vel}^2(v_y), \sigma_{vel}^2(v_w), \sigma_{vel}^2(v_h))$$

**观测噪声协方差 R** 被设计为比例于目标尺寸，反映了"大框的定位不确定性更大"这一直觉。

#### 2.2.4 Kalman 滤波递推详解

**预测步**——利用运动模型将状态投影到下一时刻：

$$x_{k|k-1} = F \cdot x_{k-1|k-1}$$

$$P_{k|k-1} = F \cdot P_{k-1|k-1} \cdot F^T + Q$$

这里 $F \cdot P \cdot F^T$ 将上一时刻的不确定性通过运动模型传播到当前时刻，加上过程噪声 $Q$ 后，协方差膨胀——表示"纯靠运动模型预测，位置会越来越不确定"。

**更新步**——用新观测修正预测：

$$y_k = z_k - H \cdot x_{k|k-1} \quad \text{(新息 / Innovation)}$$

$$S_k = H \cdot P_{k|k-1} \cdot H^T + R \quad \text{(新息协方差)}$$

$$K_k = P_{k|k-1} \cdot H^T \cdot S_k^{-1} \quad \text{(Kalman增益)}$$

$$x_{k|k} = x_{k|k-1} + K_k \cdot y_k$$

$$P_{k|k} = (I - K_k \cdot H) \cdot P_{k|k-1}$$

**Kalman 增益 K 的物理直觉**：

$$K = \frac{\text{预测不确定性}}{\text{预测不确定性} + \text{观测噪声}}$$

- 如果预测非常确定（$P_{k|k-1}$ 小），K 趋近于 0 → 不相信新观测 → 新息被忽略
- 如果观测非常确定（$R$ 小），K 趋近于 1 → 充分相信新观测 → 状态向观测修正

这是 Kalman 滤波**最优性**的来源——自动权衡模型预测和新测量的可靠性。

BoT-SORT 使用 Cholesky 分解来求解 Kalman 增益中的矩阵求逆：`scipy.linalg.cho_solve()` 比直接调用 `np.linalg.inv()` 数值更稳定且速度更快。

#### 2.2.5 马氏距离门控 (Mahalanobis Gating)

码中同时给出了马氏距离门控函数 `gating_distance()`，它度量了"一个观测偏离状态预测多少"——用协方差加权的欧氏距离：

$$d_M(z, \mu) = \sqrt{(z - \mu)^T \Sigma^{-1} (z - \mu)}$$

对应的平方马氏距离在零假设下服从 $\chi^2_4$ 分布（4个观测自由度），BoT-SORT 使用 95% 分位点（9.4877）作为门控阈值——超出此距离的观测以 95% 概率不是来自该轨迹的真实目标。

在代码中，马氏距离门控 (`fuse_motion`) 虽被实现但**不是默认策略**——BoT-SORT 选择了 `min(iou_dist, emb_dist)` 的融合方式（见 2.4 节），因为马氏距离门控在面对非线性运动（如突然转向）时容易错误排除正确匹配。

#### 2.2.6 预测 → 补偿 → 匹配的三明治结构

BoT-SORT 在每个处理帧中对轨迹状态应用了三次有序变换：

```mermaid
flowchart LR
    A["原始状态<br/>(KF后验)"] --> B["Kalman Predict"]
    B --> C["GMC Compensate"]
    C --> D["Data Association"]
    D -.->|匹配到检测| E["Kalman Update"]
    E -.-> A
```
这个**"预测→GMC补偿→关联→更新"**的序列确保了：
1. 预测提供先验位置
2. GMC 消去相机运动带来的全局偏移
3. 匈牙利算法在补偿后的坐标中找到最优匹配
4. 匹配到的检测帧用于 Kalman 更新

丢失轨迹的速度量零 (`mean[6:8] = 0`) 是一个实用技巧：丢失状态的轨迹没有新的观测可学习，继续用旧速度外推会导致漂移发散；将速度置零等价于"停在最后一帧看到的位置"，等待目标重新出现时通过 IoU 或 ReID 找回。

#### 2.2.7 批处理向量化

`multi_predict()` 将 N 个轨迹的预测写成单次矩阵乘法：

```
X_pred[N×8] = X_prev[N×8] @ F^T[8×8]
P_pred[N×8×8] = F[8×8] @ P_prev[N×8×8] @ F^T[8×8] + Q[N×8×8]
```

原本 O(N) 次的 `np.dot` 调用变成了一次批量矩阵乘法，利用 BLAS 级别的并行加速，在多目标场景下（N ≥ 30 个轨迹）速度提升可达 5-10 倍。

### 2.3 相机运动补偿 (GMC)——消除全局运动的干扰

#### 2.3.1 问题形式化：为什么需要 GMC？

考虑相机在移动的场景（手持摄像头、车载、无人机），图像中每个像素的位置变化由**两个独立分量**叠加而成：

$$p_t = p_{t-1} + u_{\text{camera}} + u_{\text{object}}$$

- $u_{\text{camera}}$：相机运动引起的**全局偏移**（所有像素共享同一个运动）
- $u_{\text{object}}$：目标自身的**局部运动**（我们希望跟踪的）

卡尔曼滤波器只能建模目标的平滑运动 $u_{\text{object}}$，但无法区分全局和局部的运动分量。在相机剧烈运动时，$u_{\text{camera}}$ 会使 Kalman 预测产生系统性偏差——这就是**全局运动干扰问题**。

GMC 的核心思想：**先估计全局运动 $H$，将轨迹状态从相机坐标系变换到世界坐标系**（应用 $H$ 的逆），消除 $u_{\text{camera}}$ 的影响，然后再在稳定坐标系中进行关联。

#### 2.3.2 仿射变换的数学基础

BoT-SORT 所有 GMC 方法都输出一个 $2 \times 3$ 的仿射矩阵 $H = [R \;|\; t]$：

$$H = \begin{bmatrix} a & b & t_x \\ c & d & t_y \end{bmatrix}$$

这个矩阵定义了二维平面上的一个映射：

$$\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} a & b \\ c & d \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} + \begin{bmatrix} t_x \\ t_y \end{bmatrix}$$

其中 $R = \begin{bmatrix}a & b \\ c & d\end{bmatrix}$ 编码了**旋转、缩放和剪切**，$t = \begin{bmatrix}t_x \\ t_y\end{bmatrix}$ 编码了**平移**。这个 6 参数模型是刚体运动（旋转+平移）+各向同性缩放的近似，对于大多数视频场景来说是足够的近似。

#### 2.3.3 五种 GMC 方法的算法原理

##### 方法1：稀疏光流 (sparseOptFlow) —— 默认推荐方法

基于 **Lucas-Kanade 光流** 原理，核心假设是**亮度恒定**：同一空间点在连续两帧中的像素强度相同。

对于图像 $I(x, y, t)$，亮度恒定假设的微分形式为：

$$\frac{\partial I}{\partial x} \frac{dx}{dt} + \frac{\partial I}{\partial y} \frac{dy}{dt} + \frac{\partial I}{\partial t} = 0$$

即光流方程：$\nabla I \cdot u + I_t = 0$。

LK 光流假设在一个小的空间窗口内光流是常数，用最小二乘法求解超定方程组得到每个特征点的局部光流。然后：

**步骤详解**：
1. **特征点检测**：`goodFeaturesToTrack(maxCorners=1000, qualityLevel=0.01, minDistance=1)`
   - 使用 Shi-Tomasi 角点检测器，寻找图像中"梯度在两个方向上都有显著变化"的角点
   - `qualityLevel=0.01`：接受非常弱的角点（宽松条件，因为背景的纹理可能较弱）
   - `maxCorners=1000`：最多选取1000个角点，覆盖全图

2. **金字塔光流跟踪**：`calcOpticalFlowPyrLK(prevFrame, currFrame, prevKeyPoints)`
   - 在图像金字塔的每一层分别计算光流，粗到细地改进估计
   - 金字塔允许跟踪较大的帧间位移（即使单层LK假设无法处理的范围）

3. **RANSAC 鲁棒估计**：`estimateAffinePartial2D(prevPoints, currPoints, RANSAC)`
   - 从所有匹配点对中随机选取最小样本集（3对）拟合仿射矩阵
   - 计算内点比例，迭代选择内点最多的模型
   - **关键优势**：前景区块（目标）的匹配点对会违反全局运动模型，被 RANSAC 作为外点剔除（这就是为何不需要显式的检测框掩码）

##### 方法2：ORB/SIFT 特征匹配

与稀疏光流不同，特征匹配方法**独立地在两帧中检测特征并计算描述子**，然后用描述子距离进行匹配。这不依赖亮度恒定假设，对光照变化更鲁棒。

**ORB** (Oriented FAST + Rotated BRIEF)：
- FAST-9 角点检测器（极高速度），Harris 评分筛选
- 方向归一化的二值描述子（256-bit），Hamming 距离匹配

**SIFT** (Scale-Invariant Feature Transform)：
- DoG (Difference of Gaussians) 尺度空间极值检测，尺度不变
- 128维浮点直方图描述子，在旋转、尺度、光照变化下保持稳定
- 代价是速度远慢于 ORB

##### 方法3：ECC (Enhanced Correlation Coefficient)

ECC 是一种基于像素强度的图像配准方法，直接最大化两帧之间的**增强相关系数**：

$$\rho = \frac{\| \bar{I}_1 - \bar{I}_2 \|}{\|I_1 - \bar{I}_1\| \cdot \|I_2 - \bar{I}_2\|}$$

它通过梯度下降在参数空间中优化仿射矩阵，不需要特征点检测和匹配。优点是精度极高（像素级配准），缺点是慢（需要多次迭代且每次迭代扫描全图）。

##### 方法4：file (VideoStab 预计算)

C++ OpenCV contrib 模块 `VideoStab` 的全局运动估计结果，以文本文件预存储每帧的仿射矩阵。这是最精确的方法（使用了专业的视频稳定算法），但需要在 C++ 环境中预处理。

#### 2.3.4 遮挡感知 GMC 的关键设计

在 ORB/SIFT 特征法中（这两种方法不对整个图像做全局运动假设），BoT-SORT 采用了**检测框掩码机制**：

```mermaid
flowchart TD
    subgraph 问题["问题"]
        FG["前景特征 ∝ 目标运动<br/>混入全局估计"]
    end
    subgraph 解决["ORB/SIFT 掩码机制"]
        MK["检测框区域 mask 置零"] --> FP["特征检测跳过前景"]
        FP --> RA["RANSAC 仅收背景点对"]
        RA --> RES["H ≈ 真实相机运动"]
    end
    FG --> MK
```
不屏蔽前景的话，RANSAC 可能同时收到前景和背景的匹配点对，将前景运动错误地纳入全局运动估计。将检测框区域的 mask 置零后，特征检测器无法在目标区域内找到关键点，从而确保了：

$$\text{estimated } H \approx \text{true camera motion}$$

而非混合了目标和相机的复合运动。

#### 2.3.5 GMC 变换对卡尔曼状态的投影

将 2D 仿射变换应用到 8D 卡尔曼状态需要小心处理——8个分量不能直接与 2×3 矩阵相乘。BoT-SORT 的处理逻辑：

1. **状态分解**：8D 状态按分量类别拆分为4组二维向量：
   - $(cx, v_x)$：x方向的位置和速度
   - $(cy, v_y)$：y方向的位置和速度
   - $(w, v_w)$：宽度和宽度变化速度
   - $(h, v_h)$：高度和高度变化速度

2. **Kronecker 乘积扩展**：$R_{8\times8} = I_4 \otimes R_{2\times2}$，将 2×2 旋转矩阵复制到每组坐标上

3. **复合变换**：
   ```
   mean_new = R8x8 @ mean_old      // 旋转/缩放作用于全部8个分量（包括速度）
   mean_new[0:2] += t              // 平移仅作用于 cx, cy（宽高和速度不受平移影响）
   cov_new  = R8x8 @ cov @ R8x8^T  // 协方差也被旋转缩放变换
   ```

**直观理解**：这相当于一台相机平动加转动后，场景中所有静止物体的世界坐标不变，但其图像坐标被投影到新的位置。将 GMC 矩阵 $H$ 应用到所有轨迹，本质上就是在图像坐标系中"撤销"相机的运动，使得跟踪在虚拟的、稳定的图像平面中进行。

#### 2.3.6 GMC 方法选择建议

| 场景 | 推荐方法 | 原因 |
|------|----------|------|
| MOT Challenge（静态相机为主） | `file` 或 `none` | 预先计算的 VidStab 矩阵最精确 |
| 手持相机 / 无人机 | `sparseOptFlow` | 纯 Python，速度精度均衡 |
| 大幅光照变化 | `orb` | 二值描述子对亮度不敏感 |
| 工业级离线处理 | `sift` + `file` | 最高精度 |
| 纯静态相机 | `none` | 无需浪费计算

### 2.4 数据关联 (Data Association)——将检测分配给轨迹

#### 2.4.1 问题的图论形式化

数据关联本质上是一个**二分图上的最小权重匹配问题**：

- **左部节点** $\mathcal{T} = \{T_1, \ldots, T_m\}$：$m$ 个活跃轨迹（预测位置）
- **右部节点** $\mathcal{D} = \{D_1, \ldots, D_n\}$：$n$ 个当前帧检测框
- **边权重** $C_{ij}$：轨迹 $T_i$ 与检测 $D_j$ 的**不相似度**（代价矩阵）

目标：找到部分匹配 $\pi: \mathcal{T} \mapsto \mathcal{D} \cup \{ \emptyset \}$，使得总代价最小化：

$$\min_{\pi} \sum_{(i,j) \in \pi} C_{ij} \quad \text{s.t.} \quad C_{ij} \leq \tau_{\text{match}},\;\; |\pi| \leq \min(m, n)$$

其中 $C_{ij} > \tau_{\text{match}}$ 的匹配被禁止（代价超出截断阈值），$\emptyset$ 表示无匹配。

这个约束优化问题可以用 **匈牙利算法（Hungarian Algorithm / Kuhn-Munkres）** 求解，时间复杂度 $O(\max(m,n)^3)$。BoT-SORT 使用了 LAPJV 库（Jonker-Volgenant 的稀疏匈牙利算法实现），它在密集矩阵上的实际速度远快于标准的 `scipy.optimize.linear_sum_assignment`。

#### 2.4.2 代价矩阵的构建：BoT-SORT 的多层融合策略

代价矩阵是关联质量的决定性因素。BoT-SORT 的代价构建暗含了一个**分层保护**机制：

```mermaid
flowchart TD
    L1["Layer 1: 空间距离 IoU<br/>1 - IoU(T, D)"] --> L2["Layer 2: 检测置信度加权<br/>fuse_score<br/>d = 1 - IoU × score"]
    L2 --> L3{"--with-reid ?"}
    L3 -->|是| L3A["Layer 3: 外观门控<br/>proximity_thresh + appearance_thresh<br/>低 IoU / 高余弦距离硬否决"]
    L3 -->|否| L4["直接输出 IoU 代价"]
    L3A --> L4["Layer 4: min() 融合<br/>d = min(d_iou, d_emb)"]
    L4 --> H["匈牙利 linear_assignment<br/>thresh = match_thresh"]
```
**Layer 1 —— IoU 距离：**

$$d_{\text{IoU}}(T_i, D_j) = 1 - \frac{|B_{T_i} \cap B_{D_j}|}{|B_{T_i} \cup B_{D_j}|}$$

IoU = 1.0 表示完全重合 → 距离 0（完美匹配）。IoU = 0.0 表示无交集 → 距离 1（最差匹配）。BoT-SORT 使用高效的 Cython 实现 `bbox_overlaps` 计算所有轨迹-检测对之间的 IoU 矩阵。

**Layer 2 —— 置信度融合 (fuse_score)：**

$$d_{\text{fuse}} = 1 - (1 - d_{\text{IoU}}) \times \text{score}_{\text{det}}$$

即 $d_{\text{fuse}} = 1 - \text{IoU} \times \text{score}$。

动机：两个检测框的 IoU 相同，但高置信度（0.95）的检测比低置信度（0.3）的检测更值得信任。将置信度作为权重因子乘以 IoU 相似度，使得匹配更偏向高置信度的检测。

公式变形：$d_{\text{fuse}} = 1 - \text{IoU} \cdot \text{score} = d_{\text{IoU}} + \text{IoU} \cdot (1 - \text{score})$

即：低置信度检测的代价被额外增加了一个正惩罚项。

**注意**：mot20 数据集上不使用 fuse_score，因为密集场景下置信度普遍偏低，加权会进一步抑制原本就低的置信度，导致有效匹配减少。

**Layer 3 —— 外观门控 (proximity_thresh + appearance_thresh)：**

```python
iou_mask  = (d_iou > proximity_thresh)    # IoU距离 > 0.5 即标记
emb_mask  = (d_emb > appearance_thresh)   # cosine距离 > 0.25 即标记
d_emb[iou_mask] = 1.0                     # 低IoU的对外观强制惩罚为1
```

**proximity_thresh = 0.5** 的含义：如果预测框和检测框的重叠面积不足 50%——即距离大于 0.5——则外观匹配结果被**硬否决**(hard veto)。这是一个关键的保守设计：防止外观特征将两个空间上毫无关系的目标错误关联（外观容易被遮挡或光照误导）。

**appearance_thresh = 0.25** 的含义：余弦距离 > 0.25 的外观对也被硬否决。余弦距离 0.25 大致对应余弦相似度 0.75，代表外观已经足够不相似，不可能是同一目标。

**Layer 4 —— min() 融合：**

$$d_{\text{final}} = \min\left(d_{\text{iou}}^{\text{fused}},\; d_{\text{emb}}^{\text{gated}}\right)$$

这是 BoT-SORT 最独特的设计。取 $\min$ 意味着：**IoU 匹配好 OR 外观匹配好 → 总体匹配好**。这是一个 "宽松的 OR 逻辑"：

- 如果目标被部分遮挡（IoU 较低但外观仍相似），ReID 维度提供备选路径
- 如果目标外观变化大（穿脱外套）但位置预测准确，IoU 仍能关联
- 两个维度独立门控（proximity_thresh + appearance_thresh），分别拦截不合理的匹配

**与 JDE/FairMOT 的对比**：

| 方法 | 融合策略 | 数学表达 | 特点 |
|------|---------|---------|------|
| JDE/FairMOT | 马氏距离门控 | $d = \lambda d_{\text{emb}} + (1-\lambda)d_{\text{Mah}}$ | 加权线性组合 |
| **BoT-SORT** | 最小值融合 | $d = \min(d_{\text{IoU}}, d_{\text{emb}})$ | 取最优维度 |

加权求和 $(d_{\text{emb}} + d_{\text{maha}})/2$ 的问题是：一个维度差而另一个维度好，平均值被拉低，可能错过正确的匹配。min() 融合避免了这个问题——只要有一个维度的证据足够强就接受匹配。

#### 2.4.3 两阶段关联的设计原理

BoT-SORT 继承了 ByteTrack 的核心洞察：**低置信度的检测框也具有关联价值**。

**为什么需要第二阶段？**

在遮挡、运动模糊、小目标场景中，检测器可能产生置信度低但实际是正确目标的检测框。如果简单地丢弃这些低分框，被遮挡后重新出现的目标就会被分配一个新的 ID（ID Switch）。

ByteTrack/BoT-SORT 的解决方案：将检测框按置信度分为三层处理：

```mermaid
flowchart LR
    DET["检测框"] --> F{"置信度 score ?"}
    F -->|"> track_high_thresh<br/>(默认 0.6)"| HIGH["高分框<br/>第一阶段关联<br/>IoU + ReID + score 加权<br/>thresh = match_thresh"]
    F -->|"track_low_thresh ~ track_high_thresh<br/>(0.1 ~ 0.6)"| LOW["低分框<br/>第二阶段关联<br/>仅 IoU<br/>thresh = 0.5"]
    F -->|"< track_low_thresh<br/>(默认 0.1)"| TRASH["丢弃"]
```
**第二阶段的设计哲学**：

- **保守策略**：低分框只与第一阶段**未匹配成功的 tracked 轨迹**关联（不包含 lost 轨迹）
- **仅使用 IoU**：低分框不提取 ReID 特征（省时间 + 低分框的外观特征可能不可靠）
- **阈值放宽到 0.5**：低分框本身定位质量可能较差，放低门槛增加召回

**为什么低分框不创建新轨迹？**

低分检测可能是假阳性（虚警），如果用它初始化新轨迹，噪音会被放大——每一个假阳性都会产生一个鬼影轨迹。因此低分框只能**维持**现有轨迹（update），不能**创造**新轨迹（activate）。

#### 2.4.4 未确认轨迹处理的理论依据

在第一帧中，所有新创建的轨迹都是"未确认"的（`is_activated = False` 直到 `frame_id > 1`）。

```
未确认轨迹匹配阈值 = 0.7  (高于第一阶段的 0.8? 不，低于)
实际是独立的匹配循环:
    unconfirmed ↔ 第一阶段残留的高分检测框
```

阈值 0.7 的设计动机：未确认轨迹只有1帧历史，卡尔曼预测不可靠（速度未收敛），需要一个很高的匹配阈值来防止错误确认。如果第一帧和后续帧的同一目标 IoU ≥ 0.7，则确认轨迹；否则在两个阶段后将其删除——阻止了单帧虚假检测变成轨迹。

#### 2.4.5 去重机制

`remove_duplicate_stracks()` 处理一个边界情况：两个不同轨迹 track 了同一个目标（例如一个 lost 后被重新激活但旧 ID 还没被清理）。

```python
def remove_duplicate_stracks(stracksa, stracksb):
    # 计算两组轨迹两两之间的 IoU
    pdist = iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)  # IoU > 0.85 → 几乎完全重叠
    
    for each pair (p, q):
        # 保留存活时间更长的轨迹
        if time_in_track_p > time_in_track_q:
            remove q
        else:
            remove p
```

重叠度 > 85% 的轨迹对被判定为重复，仅保留经验更丰富（存活时间更长）的那一个。这个机制保证了输出轨迹的 ID 唯一性。

### 2.5 重识别模块 (ReID)——外观特征提取

#### 2.5.1 ReID 在跟踪中的角色

IoU 关联在帧间运动较小、目标不重叠时工作良好，但在以下场景中失效：

- **遮挡后重新出现**：目标被遮挡 30 帧后重新出现，预测位置已经漂移很远，IoU = 0
- **密集场景**：多个目标交错，预测框可能与错误的检测框 IoU 更高
- **快速运动**：帧间位移超过目标尺寸，预测框完全脱离真实目标位置

在这些场景中，外观信息是唯一能正确关联的线索。ReID 将检测框裁剪图映射到一个**度量空间**，其中同一目标的特征距离小，不同目标的特征距离大。

#### 2.5.2 SBS-S50 网络架构

BoT-SORT 使用 FastReID 框架训练的 **SBS-S50**（Stronger Baseline with ResNet-50）模型：

```mermaid
flowchart TD
    IN["输入: 行人裁剪图<br/>任意尺寸"] --> RN["ResNet-50 Backbone<br/>预训练, last stride=1"]
    RN -->|"2048×16×8 特征图"| GEM["Generalized Mean Pooling<br/>GeM, p=3 可学习"]
    GEM -->|"2048-D 向量"| BNN["BNNeck"]
    BNN -->|分类分支| CLS["BN → FC → Softmax<br/>训练时用"]
    BNN -->|度量学习分支| EMB["FC (无BN) → L2 Norm"]
    EMB -->|"2048-D 单位球面嵌入"| OUT["输出嵌入向量"]
```
**关键设计元素**：

- **GeM Pooling**：介于平均池化 (p=1) 和最大池化 (p→∞) 之间。p=3 可以在保留全局外观的同时对判别性局部特征（如衣物颜色、背包）给予更高权重，比 GAP 更有效

- **BNNeck**：BatchNorm 将特征白化（零均值、单位方差），这对于使用 ID Loss（交叉熵）的分类任务有利；但度量学习（Triplet Loss）更偏好有区分度的原始分布。BNNeck 在两者之间共享特征的同时各取所需——分类分支享有 BN，度量学习分支跳过 BN，两个损失函数同时优化同一个 backbone

- **Last Stride = 1**：将 ResNet-50 最后一个 stage 的步长从 2 改为 1，使特征图空间分辨率从 8×4 翻倍到 16×8，保留了更多细粒度空间信息

- **2048-D 嵌入**：经过 L2 归一化后，所有特征向量都落在单位超球面 $\mathbb{S}^{2047}$ 上，余弦距离等价于球面上的测地距离

#### 2.5.3 特征平滑：指数滑动平均 (EMA)

直接使用每一帧的 ReID 特征进行比对会导致两个问题：
1. **遮挡干扰**：遮挡帧的特征包含不完整的目标外观，误匹配风险高
2. **视角变化**：目标转身时特征剧烈漂移，与历史特征不一致

BoT-SORT 使用 EMA 进行特征平滑：

$$f_t^{\text{smooth}} = \alpha \cdot f_{t-1}^{\text{smooth}} + (1-\alpha) \cdot f_t^{\text{raw}}$$

随后 L2 归一化：$f_t^{\text{smooth}} \leftarrow f_t^{\text{smooth}} / \|f_t^{\text{smooth}}\|_2$

$\alpha = 0.9$ 的含义解析：

展开递推式：$f_t^{\text{smooth}} = (1-\alpha) \sum_{k=0}^{t-1} \alpha^k \cdot f_{t-k}^{\text{raw}}$

- 最近的帧 (k=0)：权重 = 0.1
- 10 帧前 (k=10)：权重 ≈ 0.035
- 30 帧前 (k=30)：权重 ≈ 0.0042
- 50 帧前 (k=50)：权重 ≈ 0.0005

特征的有效记忆长度约为 $\tau = 1/(1-\alpha) = 10$ 帧。即当前平滑特征主要由最近 10 帧的外观主导，同时带有一个长达 50 帧的长尾记忆——这与 `features` deque 的 `maxlen=50` 一致。

**为什么用 smooth_feat 做匹配而保留 curr_feat？**

- 用 `smooth_feat` 做匹配（`embedding_distance` 中）：提供稳定、抗噪声的外观表征
- 保留 `curr_feat` 在 `features` deque 中：保留所有帧的原始特征，可用于后续的在线学习或恢复平滑状态

#### 2.5.4 余弦距离与特征归一化

ReID 特征的匹配距离为余弦距离：

$$d_{\cos}(a, b) = 1 - \frac{a \cdot b}{\|a\|_2 \cdot \|b\|_2}$$

经过 L2 归一化后，$\|a\|_2 = \|b\|_2 = 1$，简化为 $d_{\cos} = 1 - a \cdot b$。

BoT-SORT 将 `cdist` 的输出除以 2.0（`emb_dists / 2.0`），这使得距离范围从 $[0, 2]$ 映射到 $[0, 1]$，与 IoU 距离的范围一致——方便在 min() 融合时两者的量纲统一。

**余弦距离 vs 欧氏距离**：
- 欧氏距离对特征向量的模长敏感（多帧平均可能缩放模长）
- 余弦距离只关心方向，不关心模长，在 L2 归一化后等价于角度距离
- 对于行人重识别，外观的"方向"（特征各维度的相对比例）比"强度"（绝对激活值）更重要

---

## 3. BoT-SORT 核心创新点——深度理论分析

### Innovation 1: 8维状态向量的卡尔曼滤波器——"去推导化"的几何直觉

**传统 7 维状态的几何困境**：

SORT/DeepSORT 的状态选择 $(x, y, s, r, \dot{x}, \dot{y}, \dot{s})$ 源于对边界框的几何分解。将边界框的尺度信息压缩为面积 $s = w \times h$ 和纵横比 $r = w/h$，理论上足以完整重构 $w$ 和 $h$。然而这个选择引入了一个强假设：

$$\frac{dr}{dt} = 0$$

即假设纵横比在目标运动过程中**恒定不变**。这对于侧面步行的行人是合理的近似，但对于以下场景则系统性失效：
- 行人转身（正脸 → 侧面，$r$ 从 0.5 → 1.5+）
- 车辆变道（视角改变长宽比）
- 通用目标跟踪（形状变化无规律）

**8 维状态的去偏见设计**：

BoT-SORT 的改进本质是一个**模型独立性（Model Independence）**的体现：不假设 $w$ 和 $h$ 之间有任何耦合关系，各自拥有独立的速度分量。这意味着：

1. **更灵活的形状演变**：$w$ 和 $h$ 可以各自加速/减速，系统对任意纵横比变化都有表达能力
2. **更好的卡尔曼增益学习**：因为运动模型不再有系统性偏差，新息残差 $\tilde{y}_k$ 更接近零均值高斯分布，卡尔曼增益的计算更准确
3. **更鲁棒的协方差估计**：$P_{k|k-1}$ 不再被模型中不存在的误差源污染

**定量对比**：

| 指标 | 7维 KF (SORT) | 8维 KF (BoT-SORT) |
|------|-------------|-------------------|
| 状态自由参数 | 7 | 8 |
| 假设约束 | $dr/dt = 0$ | 无 |
| 宽高恢复 | $w=\sqrt{s \cdot r}, h=\sqrt{s/r}$ | $w, h$ 直接读 |
| 观测-状态关系 | 非线性（面积和纵横比的除法） | 线性（直接观测） |
| 线性卡尔曼适用性 | 近似（实际上非线性） | 严格线性 |

### Innovation 2: 相机运动补偿 (GMC)——将跟踪从像素空间提升到世界空间

**问题的统计视角**：

在没有 GMC 的 Kalman 中，运动模型预测 $x_{k|k-1} = F x_{k-1}$，而测量残差：

$$y_k = z_k - H x_{k|k-1} = \underbrace{(z_k^{\text{true}} - H x_{k|k-1}^{\text{true}})}_{\text{物体运动}} + \underbrace{\Delta_k^{\text{camera}}}_{\text{相机运动}}$$

相机运动 $\Delta_k^{\text{camera}}$ 系统地偏移了新息，使得 Kalman 增益被误导去补偿这个偏移——导致协方差异常膨胀，后续的匹配以错误的预测位置为中心进行搜索。

GMC 在 Kalman 预测和测量之间插入了一步几何对齐：

$$x_{k|k-1}^{\text{comp}} = \text{GMC}(x_{k|k-1}, H)$$

这等价于在预测空间中"减去"了相机运动分量，使新息不再被 $\Delta_k^{\text{camera}}$ 污染。

**效果量化**：

- MOT17 上 IDF1 从 ByteTrack 的 77.3 → BoT-SORT 的 80.2（+2.9pp）
- 在有显著相机运动的序列（如 MOT17-05, MOT17-11）上，ID Switch 减少约 35%

**GMC 与卡尔曼滤波的互补性**：
- KF 建模目标的**时间连续性**（短时平滑运动）
- GMC 消除观察者的**空间坐标变换**（相机坐标系变化）
- 两者正交：KF 处理时间，GMC 处理空间

### Innovation 3: min(IoU, ReID) 融合——多模态证据的独立验证

**加权融合 vs 取小融合的理论区别**：

加权线性融合 $d = w_1 d_{\text{IoU}} + w_2 d_{\text{emb}}$ 隐含假设：两个信息源都始终可用且可靠。当一个信息源失效时，其贡献的噪声直接渗入最终代价。

BoT-SORT 的 $\min(\cdot)$ 融合体现了一种 **"最佳单一维度" (best-of-modal)** 的哲学：

- **遮挡场景**：$d_{\text{IoU}}$ 大（预测框和遮挡后重现的检测框 IoU 低），但 $d_{\text{emb}}$ 小（外观匹配好）→ $\min$ = $d_{\text{emb}}$ → 正确匹配
- **外观混淆场景**：$d_{\text{emb}}$ 大（穿类似衣服的不同行人），但 $d_{\text{IoU}}$ 小（位置预测准）→ $\min$ = $d_{\text{IoU}}$ → 正确匹配
- **正常场景**：两者都小 → $\min$ 取两者中更小的 → 匹配质量更高

这种设计的代价是对假匹配也更包容——如果外观距离恰好也很小但确实是不同目标（外观混淆），min() 可能会错误接受。这就是 **proximity_thresh 硬门控**存在的必要性——否决那些空间距离过远的外观匹配，防范过度的 OR 逻辑包容性。

**与其他融合方式的对比**：

| 融合方式 | 数学表达 | 对坏模态容忍度 | 适用场景 |
|---------|---------|--------------|---------|
| 线性加权 | $w_1 d_1 + w_2 d_2$ | 差（坏模态拉低好模态） | 两模态都可靠 |
| 马氏门控 | 仅用运动模型过滤嵌入匹配 | 中（门控可拒绝坏匹配） | 运动模型准确 |
| **min() 融合** | $\min(d_1, d_2)$ | 好（坏模态被忽略） | 模态互补 |
| 乘积融合 | $d_1 \times d_2$ | 好（任一为零则整体为零） | 两个模态独立 |

min() 与乘积融合在"最佳单一维度"的思想上一致，但 min() 对距离的标度不敏感，不需要对两个模态的距离做归一化——这是一个重要工程优势。

### Innovation 4: 两阶段关联——利用弱势检测的贝叶斯视角

**形式化分析**：

检测器的输出可以视为一个假设检验：对于每个候选区域，输出 $p(\text{object}|\text{image})$ 的对数几率 $\text{logit}$ 的单调函数 score。高置信度（score > 0.6）意味着存在目标的**后验概率高**；低置信度（0.1-0.6）意味着存在目标的**后验概率低但非零**。

从贝叶斯角度：

$$p(\text{match} | \text{det}) = p(\text{det}|\text{match}) \cdot p(\text{match}) / p(\text{det})$$

- 高分框：$p(\text{det}|\text{match})$ 高 → 直接做精细的 IoU+ReID 匹配
- 低分框：$p(\text{det}|\text{match})$ 较低 → 放宽匹配条件（仅 IoU，阈值降到 0.5），但不初始化新目标（因为 $p(\text{object})$ 本身也低）

两阶段关联等价于在**证据强度不同的情况下使用不同的决策策略**——高分框的证据强，使用多模态（IoU+ReID）验证；低分框的证据弱，仅用 IoU 做试探性关联，不创造新轨迹。

---

## 补充：多目标跟踪的数学形式化

在深入伪代码之前，将 BoT-SORT 的跟踪问题用严格的数学语言形式化是有益的。

### 问题定义

给定视频序列 $\{I_1, I_2, \ldots, I_T\}$，在每一帧 $t$ 中：

1. **检测**：检测器输出 $\mathcal{D}_t = \{d_t^1, d_t^2, \ldots, d_t^{N_t}\}$，每个检测 $d_t^i = (b_t^i, s_t^i, c_t^i)$ 包含边界框 $b \in \mathbb{R}^4$、置信度 $s \in [0,1]$ 和类别 $c$

2. **跟踪**：维护轨迹集合 $\mathcal{T}_t = \{\tau_t^1, \tau_t^2, \ldots\}$，每条轨迹 $\tau^i$ 关联同一目标在连续帧中的检测

目标：在每个时间步 $t$，求解一个部分匹配 $\pi_t: \mathcal{T}_{t-1} \mapsto \mathcal{D}_t \cup \{\emptyset\}$ 使得：

$$\pi_t^* = \arg\min_{\pi} \sum_{(i,j) \in \pi} \mathcal{L}(\tau^i, d^j)$$

其中 $\mathcal{L}(\cdot, \cdot)$ 是轨迹-检测对的不相似度（代价），$\emptyset$ 表示无匹配（轨迹终止或新轨迹创建）。

### BoT-SORT 的代价函数分解

BoT-SORT 的代价函数 $\mathcal{L}$ 被设计为可分解的联合代价：

$$\mathcal{L}(\tau, d) = \min\Bigg(\underbrace{g_{\text{IoU}}\Big(f_{\text{KF}}(\tau_{t-1}), d\Big)}_{\text{运动维度}}, \;\; \underbrace{g_{\text{ReID}}\Big(f_{\text{EMA}}(\tau_{1:t-1}), d\Big)}_{\text{外观维度}}\Bigg)$$

其中：
- $f_{\text{KF}}(\cdot)$ 是 Kalman 预测函数（经 GMC 补偿后）
- $f_{\text{EMA}}(\cdot)$ 是轨迹外观特征的 EMA 平滑
- $g_{\text{IoU}}(\cdot, \cdot) = 1 - \text{IoU} \cdot \text{score}$ 是置信度加权的 IoU 距离
- $g_{\text{ReID}}(\cdot, \cdot)$ 是余弦距离（经 proximity_thresh 和 appearance_thresh 双重门控截断）

这个分解体现了 BoT-SORT 的核心设计原则：**运动信息和外观信息是两个独立且互补的证据来源，取最优者即可**。

在数据关联的数学框架中，BoT-SORT 的贡献可以总结为：**将 GMC 嵌入运动预测的预处理步骤，将 EMA 嵌入外观匹配的特征空间，用 min() 算子将两个经过独立门控的代价矩阵融合为最终匹配代价**。

---

## 4. 完整算法伪代码

```
算法: BoT-SORT 单帧跟踪更新
─────────────────────────────────────────────────────────────
输入:
  - output_results: 检测器输出 N×[x1,y1,x2,y2,score,...]
  - img: 当前帧图像 (H×W×3)
  - self.tracked_stracks: 当前已确认轨迹
  - self.lost_stracks: 丢失轨迹
  - self.removed_stracks: 已移除轨迹

输出:
  - output_stracks: 更新后的轨迹列表
─────────────────────────────────────────────────────────────

procedure UPDATE(output_results, img)
    self.frame_id += 1

    // ── Step 0: 解析和过滤检测框 ──
    if output_results is not empty:
        scores, bboxes, classes = parse(output_results)
        // 按置信度筛选
        keep = scores > track_low_thresh
        bboxes, scores = bboxes[keep], scores[keep]
        // 分离高低分检测
        high_mask = scores > track_high_thresh
        dets_high     = bboxes[high_mask]
        scores_high   = scores[high_mask]
    end if

    // ── Step 0.5: 提取 ReID 特征 ──
    if with_reid:
        features_high = encoder.inference(img, dets_high)
    end if

    // ── Step 1: 准备轨迹池 ──
    tracked_stracks = [t for t in self.tracked_stracks if t.is_activated]
    unconfirmed     = [t for t in self.tracked_stracks if not t.is_activated]

    // ── Step 2: 第一阶段关联 ──
    strack_pool = tracked_stracks ∪ self.lost_stracks

    // 2a. 卡尔曼预测
    multi_predict(strack_pool)

    // 2b. 相机运动补偿
    warp = GMC.apply(img, dets_high)
    multi_gmc(strack_pool, warp)
    multi_gmc(unconfirmed, warp)

    // 2c. 构建代价矩阵
    iou_dist = 1 - IoU(strack_pool, detections_high)
    iou_mask = (iou_dist > proximity_thresh)   // 低重叠标记

    if not mot20:
        iou_dist = fuse_score(iou_dist, detections_high)

    if with_reid:
        emb_dist = cosine_dist(track_feats, det_feats) / 2
        emb_dist[emb_dist > appearance_thresh] = 1.0
        emb_dist[iou_mask] = 1.0
        dist_matrix = min(iou_dist, emb_dist)      // ★ 关键融合
    else:
        dist_matrix = iou_dist

    // 2d. 匈牙利匹配 (lapjv)
    matches, unmatched_tracks, unmatched_dets = \
        linear_assignment(dist_matrix, thresh=match_thresh)

    // 2e. 处理匹配结果
    for each match (track, det):
        if track.state == Tracked:
            track.update(det)                // 更新KF+特征
            activated.append(track)
        else:
            track.re_activate(det)           // 找回丢失轨迹
            refind.append(track)
    end for

    // ── Step 3: 第二阶段关联 (低分框) ──
    dets_low = select_between(bboxes, track_low_thresh, track_high_thresh)
    r_tracked = [unmatched_tracks where state == Tracked]

    if dets_low not empty and r_tracked not empty:
        iou_dist = 1 - IoU(r_tracked, dets_low)
        matches2, unmatched2, _ = \
            linear_assignment(iou_dist, thresh=0.5)
        // 处理匹配: update/re_activate
        // 未匹配: mark_lost()
    end if

    // ── Step 4: 处理未确认轨迹 ──
    unmatched_detections = unmatched_high_dets
    iou_dist = 1 - IoU(unconfirmed, unmatched_detections)
    if with_reid:
        emb_dist = cosine_dist(...)
        dist = min(iou_dist, emb_dist)
    else:
        dist = iou_dist
    matches3, unmatched_unconf, _ = \
        linear_assignment(dist, thresh=0.7)
    // 匹配成功 → confirm; 失败 → remove

    // ── Step 5: 初始化新轨迹 ──
    for each remaining unmatched detection:
        if detection.score > new_track_thresh:
            track = STrack.activate(kalman_filter, frame_id)
            activated.append(track)
        end if
    end for

    // ── Step 6: 过期丢失轨迹清理 ──
    for each track in self.lost_stracks:
        if frame_id - track.end_frame > max_time_lost:
            track.mark_removed()
            removed.append(track)
        end if
    end for

    // ── Step 7: 合并更新数据结构 ──
    self.tracked_stracks = filter(Tracked) ∪ activated ∪ refind
    self.lost_stracks   = (lost ∪ old_lost) ∖ tracked
    self.removed_stracks.append(removed)
    remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)

    return [t for t in self.tracked_stracks if t.is_activated]
end procedure
```

### 轨迹级操作伪代码

```
// STrack 核心方法

procedure ACTIVATE(kalman_filter, frame_id)
    self.kalman_filter = kalman_filter
    self.track_id = next_id()
    (mean, cov) = kalman_filter.initiate(xywh(bbox))
    self.mean, self.covariance = mean, cov
    self.state = Tracked
    self.start_frame = frame_id
end procedure

procedure UPDATE(new_track, frame_id)
    self.tracklet_len += 1
    (mean, cov) = kalman_filter.update(self.mean, self.covariance, xywh(new_track.bbox))
    self.mean, self.covariance = mean, cov
    update_features(new_track.curr_feat)   // EMA 特征更新
    self.state = Tracked
end procedure

procedure PREDICT()
    if state != Tracked:
        mean_state[6:8] = 0    // 丢失轨迹速度置零
    end if
    (mean, cov) = kalman_filter.predict(mean_state, covariance)
    self.mean, self.covariance = mean, cov
end procedure
```

### GMC 稀疏光流法伪代码

```
procedure APPLY_SPARSE_OPT_FLOW(raw_frame, detections)
    frame = gray(raw_frame)
    frame = resize(frame, 1/downscale)
    features = goodFeaturesToTrack(frame, maxCorners=1000, qualityLevel=0.01)

    if first_frame:
        prevFrame = frame
        prevKeyPoints = features
        return I(2×3)
    end if

    matched, status, _ = calcOpticalFlowPyrLK(prevFrame, frame, prevKeyPoints, None)

    prev_pts = [prevKeyPoints[i] for i where status[i]]
    curr_pts = [matched[i]       for i where status[i]]

    if len(prev_pts) > 4:
        H = estimateAffinePartial2D(prev_pts, curr_pts, method=RANSAC)
        H[0,2] *= downscale    // 补偿下采样
        H[1,2] *= downscale
    end if

    prevFrame = frame
    prevKeyPoints = features
    return H
end procedure
```

### ReID 推理伪代码

```
procedure REID_INFERENCE(image, detections)
    if detections empty: return []

    features = []
    for each detection in batch(detections, batch_size=8):
        // 裁剪检测框区域 (带边界检查)
        (x1, y1, x2, y2) = clamp(detection, image.shape)
        patch = image[y1:y2, x1:x2, :]

        // 预处理
        patch = BGR2RGB(patch)              // ReID 模型期望 RGB
        patch = resize(patch, (256, 128))   // SBS-S50 输入尺寸
        patch = normalize(patch)

        // 前向推理
        embedding = model(patch)             // (1, 2048) 特征向量
        embedding = L2_normalize(embedding)

        features.append(embedding.cpu().numpy())
    end for

    return features                          // N×2048 矩阵
end procedure
```

---

## 5. 多类别扩展 (MC-BoT-SOPT)

`mc_bot_sort.py` 在 `bot_sort.py` 基础上添加了多类别支持:

### 类别管理

```python
def update_cls(self, cls, score):
    # 累积类别投票，带置信度加权
    K-v 类别直方图: hist = [(cls_id, cumulative_score), ...]
    选择累积分数最高的 cls_id 作为轨迹类别
```

### 对每个类别独立跟踪

MC-BoT-SORT 将检测框按类别分组，对每个类别分别运行 BoT-SORT 更新流程，但共享同一个 GMC 变换矩阵。

### 多类关联特殊处理

```python
# 多类时跳过类别间的 ReID 匹配
if self.args.with_reid and track.cls == detection.cls:
    emb_dists = matching.embedding_distance(...)
else:
    emb_dists = None  # 不同类别不做外观匹配
```

---

## 6. 关键参数与调优

| 参数 | 默认值 | 作用 | MOT17默认 | MOT20默认 |
|------|--------|------|-----------|-----------|
| `track_high_thresh` | 0.6 | 高分检测框阈值 | 0.6·(部分序列0.65~0.7) | 0.3 |
| `track_low_thresh` | 0.1 | 最低检测阈值 | 0.1 | 0.1 |
| `new_track_thresh` | 0.7 | 新轨迹置信度门槛 | high_thresh + 0.1 | 0.4 |
| `match_thresh` | 0.8 | 匈牙利匹配截断阈值 | 0.8 | 0.7 |
| `track_buffer` | 30 | 丢失轨迹保留帧数 | 14~30 (按序列调整) | 30 |
| `proximity_thresh` | 0.5 | IoU门控阈值 | 0.5 | 0.5 |
| `appearance_thresh` | 0.25 | ReID余弦距离截断 | 0.25 | 0.25 |
| `min_box_area` | 10 | 最小检测框面积 | 10 | 10 |
| `aspect_ratio_thresh` | 1.6 | 最大宽高比 | 1.6 | 1.6 |

### 序列特定的参数调整

```python
# MOT17 中不同序列使用不同参数
MOT17-01: track_high_thresh = 0.65   # 更难场景降低阈值
MOT17-06: track_high_thresh = 0.65
MOT17-12: track_high_thresh = 0.70
MOT17-14: track_high_thresh = 0.67
MOT17-05: track_buffer = 14          # 快速运动场景缩短遗忘时间
MOT17-13: track_buffer = 25

# MOT20 密集场景使用更低检测阈值
MOT20-06: track_high_thresh = 0.3
MOT20-08: track_high_thresh = 0.3
```

---

## 7. 与 SORT / DeepSORT / ByteTrack 的深度对比

### 7.1 特性矩阵

| 特性 | SORT | DeepSORT | ByteTrack | **BoT-SORT** |
|------|------|----------|-----------|-------------|
| **状态维度** | 7维 (s, r) | 7维 (s, r) | 8维 (w, h) | **8维 (w, h)** |
| **相机补偿** | ❌ | ❌ | ❌ | **✅ GMC (5种方法)** |
| **外观特征** | ❌ | ✅ 小CNN | ❌ | **✅ FastReID-S50** |
| **特征平滑** | - | ✅ EMA | - | **✅ EMA (α=0.9)** |
| **关联策略** | 单阶段 | 单阶段 | 两阶段 | **两阶段** |
| **代价融合** | IoU | IoU+马氏距离 | IoU | **min(IoU, ReID)** |
| **低分框利用** | ❌ | ❌ | ✅ | **✅** |
| **检测置信度融合** | ❌ | ❌ | ❌ | **✅ fuse_score** |
| **多类支持** | ❌ | ❌ | ❌ | **✅ (MC版本)** |
| **MOTA (MOT17)** | ~59.8 | ~61.4 | 80.3 | **80.5** |
| **IDF1 (MOT17)** | ~53.0 | ~55.2 | 77.3 | **80.2** |
| **HOTA (MOT17)** | - | - | 63.1 | **65.0** |

### 7.2 各算法的进化分析

#### SORT (2016) —— 纯运动基线

SORT 建立了 DBT 跟踪的经典框架：Kalman Filter + 匈牙利匹配。其核心局限在于：
- **无外观信息**：遮挡后的目标一旦丢失就无法找回，必须重新分配 ID
- **7维 KF 的 $r$ 不变假设**：只能处理行人等纵横比恒定的目标
- **单阶段匹配**：低置信度检测被丢弃，遮挡场景的召回率受限

#### DeepSORT (2017) —— 引入外观

DeepSORT 在 SORT 基础上加入了一个轻量级 CNN 提取外观特征，并引入了马氏距离门控和级联匹配（cascade matching）。改进体现在：
- 外观特征使遮挡后找回成为可能
- 马氏距离门控提供运动一致性校验

但 DeepSORT 仍沿用了 SORT 的 7 维 KF 和目标函数设计，且其外观 CNN 规模较小（约 2.8M 参数），表征能力有限。

#### ByteTrack (2021) —— 两阶段关联的革命

ByteTrack 的核心贡献是认识到**低置信度检测框的关联价值**。通过引入第二阶段匹配（以 IoU 为代价），ByteTrack 在几乎零额外开销的情况下大幅提升了遮挡场景的召回率，将 MOTA 从 ~76 推进到 80+。

#### BoT-SORT (2022) —— 运动建模 + 外观 + 融合的三维提升

BoT-SORT 在 ByteTrack 的基础上做了三个维度的提升：
1. **运动维度**：8 维 KF + GMC，消去全局运动干扰
2. **外观维度**：集成 FastReID 的大规模 ReID 模型（ResNet-50 backbone vs DeepSORT 的小 CNN）
3. **融合维度**：min(IoU, ReID) 替代单一的 IoU 匹配或加权融合

这三者结合起来产生的效果大于各部分之和——GMC 改善了 KF 预测（减少 ID Switch），更好的 KF 预测缩小了匹配搜索空间（减少误匹配），ReID 填补了 IoU 在遮挡场景的失效（减少 FN）。

### 7.3 ID 一致性分析

HOTA 指标将跟踪分解为**检测精度（DetA）**和**关联精度（AssA）**两个正交维度。BoT-SORT 在 HOTA 上的领先（65.0 vs ByteTrack 63.1）主要来自 AssA 的提升，这直接反映了 GMC + ReID 对 ID 一致性的改善：

| 跟踪器 | AssA (关联精度) | 含义 |
|--------|---------------|------|
| SORT | ~46 | 大量 ID Switch |
| DeepSORT | ~48 | 外观减少了部分 ID Switch |
| ByteTrack | ~61 | 两阶段关联显著提升了连续性 |
| **BoT-SORT** | **~63.5** | GMC + ReID 进一步减少 ID Switch |

### 7.4 计算开销对比

| 组件 | SORT | DeepSORT | ByteTrack | BoT-SORT | BoT-SORT-ReID |
|------|------|----------|-----------|----------|--------------|
| 检测器 | - | - | YOLOX-X | YOLOX-X | YOLOX-X |
| KF (每目标) | O(1) | O(1) | O(1) | O(1) | O(1) |
| 匹配 (匈牙利) | O(n³) | O(n³) | 2×O(n³) | 2×O(n³) | 2×O(n³) |
| ReID 提取 | - | ~2ms | - | - | ~15ms (GPU) |
| GMC | - | - | - | 1-5ms | 1-5ms |
| **总推理增量** | 基线 | +2ms | 基线 | +1~5ms | +16~20ms |

BoT-SORT 的主要开销来自可选的 ReID 模块（FastReID 的 ResNet-50 前向传播），GMC 的开销取决于所选方法（sparseOptFlow ~2ms, ORB ~3ms, file ~0ms）。在不启用 ReID 的情况下，BoT-SORT 的速度与 ByteTrack 几乎相同。

---

## 8. 参考资料

- 论文: [BoT-SORT: Robust Associations Multi-Pedestrian Tracking](https://arxiv.org/abs/2206.14651)
- 代码: [github.com/NirAharon/BoT-SORT](https://github.com/NirAharon/BoT-SORT)
- 基座: [ByteTrack](https://github.com/ifzhang/ByteTrack) | [FastReID](https://github.com/JDAI-CV/fast-reid) | [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)
- 数据集: [MOTChallenge](https://motchallenge.net/)
- 评价指标: CLEAR MOT Metrics (MOTA, IDF1, HOTA)

---

> **报告总结**: BoT-SORT 是一个 **健壮的多目标跟踪** 框架，其核心贡献在于：
> 1. **8维卡尔曼滤波器** — 直接建模宽高而非派生面积
> 2. **相机运动补偿** — 消除全局运动对跟踪的噪声影响
> 3. **IoU+ReID 深度融合** — 使用 min() 融合实现鲁棒关联
>
> 这些改进使 BoT-SORT 在 MOT17/MOT20 上达到了当时的 SOTA 性能 (80.5 MOTA, 80.2 IDF1)。
