---
title: "LLaVA-OneVision-2.5：用视频码流实现高帧率感知与双工响应"
date: "2026-12-23"
paperDate: "2026-12-21"
category: papers
summary: "LLaVA-OneVision-2.5 用 Adaptive Peak-Canvas 从密集视频中提取时空证据，以每秒两个 canvas 的预算处理最高 30 fps 的码流。Fork-and-commit 让同一模型在生成完整回答时持续观察新画面，配合统一离线与在线训练。实验显示时序定位与视觉 token 效率显著提升，同时揭示了响应时机、细粒度感知和实际运行延迟的限制。"
tags: ["Vision & Spatial Understanding"]
keywords: ["LLaVA-OneVision-2.5", "OV2.5", "OneVision-Encoder", "Qwen3.5", "Adaptive Peak-Canvas", "APC", "Codec-Native Tokenization", "Streaming Video Understanding", "Full-Frame-Rate", "Fork-and-Commit", "Duplex Inference", "Segment-Balanced Focal Loss", "SBFL", "UniVIA", "Temporal Grounding", "Computer Use"]
draft: false
featured: false
paper: https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/blob/44bf2b0a63affa31f5967458d441f65b6e5f7cb5/paper/LLaVA-OneVision-2.5_Towards_Codec-Native_Full-Frame-Rate_Streaming_Intelligence.pdf
cover: /blog/assets/llava-onevision-2-5/overview.webp
---

**作者：** LLaVA-OneVision-2.5 Team  
**单位：** Glint Lab、MVP Lab

## 1. Motivation：世界在变化，模型怎样持续看见它？

如果机器人需要在物体即将滑落时提醒操作员，或 computer-use agent 需要观察点击后短暂出现的状态变化，那么每秒抽取一两张图像可能会遗漏关键瞬间。提高视频采样帧率可以减少遗漏，但每张完整图像都要经过视觉编码，视觉 token 数量随帧率和视频时长线性增长。

在线交互还有另一个问题。模型开始生成一段较长的回答后，摄像头仍在采集新画面。如果推理框架将感知和文本解码串行执行，等待生成结束才处理新帧，几秒钟的回答就可能造成几秒钟的感知积压。及时发现下一次事件的能力也会受影响。

LLaVA-OneVision-2.5（OV2.5）将这两个问题放进同一个 4B / 9B 多模态模型中研究。它需要在有限视觉 token 预算下保留高时间分辨率的证据，同时让模型持续观察、判断是否应当响应，并在合适的时刻生成完整答案。

[![Adaptive Peak-Canvas 根据时间段的码流变化分配预算，再为每个空间位置选择峰值帧并打包](/blog/assets/llava-onevision-2-5/overview.webp)](/blog/assets/llava-onevision-2-5/overview.webp)

*图 1. APC 的时段分配、空间选块与 P-canvas 打包。图中的七个 canvas 覆盖三个锚帧及四个变化窗口。图源：原论文 Figure 2。*

## 2. Insight：把视觉预算分配给变化，同时保住空间覆盖

### 2.1 视频压缩过程已经提供了变化信号

视频编码器会利用相邻帧的相关性，通过运动向量描述区域位移，并用残差补充预测误差。某个局部区域消耗了较多编码比特，通常意味着那里存在难以预测的变化。VLM 可以利用这种信息筛选需要详细观察的区域，省去额外计算光流的开销。

LLaVA-OneVision-2 已经使用完整 RGB 锚帧（I-canvas）和由多个时刻局部图像块组成的 P-canvas。OV2.5 报告分析的 Readiness 策略有两个缺点。基于片段整体码流的阈值会使最终 canvas 数量难以控制，组内全局 Top-$K$ 又容易反复选择同一高变化区域。例如背景树叶一直摇动，可能占据多份预算，角落里短暂出现的手势却被漏掉。

Adaptive Peak-Canvas（APC）先决定一个时间段应获得多少 P-canvas，再限制每个空间位置在一个窗口中只选一次。默认设置将一次完整的空间覆盖分配给多个可能不同的时刻。码流比特开销仍然只是视觉变化的代理信号，保留下来的细节能否支撑任务取决于该变化与问题之间的关系。

### 2.2 感知与回答可以共用权重，并拥有独立推理状态

流式模型可以持续执行短小的感知步骤，每当它认为已有证据足以回答时，启动一次独立的文本生成。UniVIA 提出的 fork-and-commit 机制正是这种设计。OV2.5 将高帧率的 I/P-canvas 输入接入同一个框架，让持续感知的父流和负责回答的子解码器共享模型参数及触发时刻的上下文缓存。

因此，同一个模型可以从大量离线视频问答中学习完整答案的生成方式，也可以通过带时间戳的流式对话学习什么时候继续观察、什么时候输出。

## 3. Method：Adaptive Peak-Canvas 与 Fork-and-Commit

### 3.1 从码流中提取块级编码开销

模型使用 OneVision-Encoder ViT 和 Qwen3.5 语言模型，视觉 projector 将相邻 $3\times3$ 个 $16\times16$ 像素的 patch 合并为一个视觉 token。设预处理后的帧有 $H_p\times W_p$ 个 patch，则每个 canvas 含有

$$
N_v=Q=\frac{H_p}{3}\frac{W_p}{3}
$$

个视觉 token，每个 token 对应一个 $48\times48$ 像素块。I-canvas 保留一张完整的 RGB 帧，P-canvas 则从多个帧中挑选 RGB 块并打包成同样大小的 canvas。

对候选帧 $t$，APC 从视频解码器中提取运动向量和残差所消耗的比特，将它们对齐并聚合到每个 patch 上。原始比特开销先经过 $\log(1+x)$ 压缩，再按该帧的第 99 百分位归一化、裁剪到 $[0,1]$。最后在每个 $3\times3$ patch 块内取最大值，得到块分数 $b_{t,q}$。

编码开销负责指导选块。真正送入视觉编码器的仍是这些区域的 RGB 像素，以及相应的原始时空坐标。这保留了模型对颜色、纹理和物体外观的直接感知能力。

### 3.2 离线视频：精确控制总预算，自适应分配时间窗口

给定总预算 $C$ 个 canvas 和 $I$ 个锚帧，先沿整个离线视频均匀取得候选帧，再划分成 $I$ 个近似等长的连续片段 $\mathcal T_i$，分别保留每个片段的首帧。剩余 $C-I$ 个 P-canvas 根据片段内的累计编码开销分配：

$$
w_i=\sum_{t\in\mathcal T_i}\sum_{q=1}^{Q}b_{t,q},\qquad
\operatorname{priority}(i)=\frac{w_i}{m_i-m_{\min}+1}.
$$

$m_i$ 是片段当前分配到的 P-window 数，离线设置中 $m_{\min}=0$、$m_{\max}=7$。各片段初始 $m_i=m_{\min}$。在可行的预算范围 $I\leq C\leq8I$ 内，算法反复选择优先级最高且仍未达到上限的片段，将其 $m_i$ 加一，直到满足

$$
C=I+\sum_{i=1}^{I}m_i.
$$

每个片段的非锚帧再被均匀分为 $m_i$ 个连续窗口，每个窗口生成一个 P-canvas。只分配到锚帧的片段用于保留整体场景，高变化片段则拥有更细的观察时间间隔。图 1 中马匹起跳阶段获得三个 P-window，起跳前的平缓阶段只保留锚帧。

### 3.3 空间位置各自选择峰值帧

在一个 P-window $\mathcal W$ 内，将块分数按窗口内的第 1 和第 99 百分位重新归一化为 $s_{t,q}$。对每一个空间位置 $q$，找到它的局部峰值时刻：

$$
t_q^\star=\arg\max_{t\in\mathcal W}s_{t,q},\qquad q=1,\ldots,Q.
$$

默认完整 canvas 设置选取 $K=Q$ 个块，即每个位置选中一个来自自己峰值时刻的 RGB 块。较低预算的 $K<Q$ 设置则用指数衰减累积分数（$\lambda=0.85$）选择种子位置，再扩展至邻近区域和其他高分位置，每个入选块仍取自其峰值帧。

不同位置的块可能来自不同时间，打包后已经形成一幅重新排列的时空拼图。为使模型能判断原始相对位置，APC 按 $(t_q^\star,r_q,c_q)$ 组织块的顺序，ViT 的 3D RoPE 使用原始帧的 patch 坐标，LLM 的 M-RoPE 使用原始 block 空间坐标及按时间顺序重新编号的帧索引。实际秒数通过文本时间戳补充，时间敏感的评测使用视频容器中的 presentation timestamp（PTS）。

这一表示让每个选中区域都有明确的时空来源。完整空间覆盖的约束针对一个窗口内的空间网格，窗口中各时刻的所有像素仍会经过有损选择。例如同一个位置连续发生两次短动作，单一峰值块可能只保留其中一次。

### 3.4 在线视频：每秒两个 canvas，一个响应决策

在线情形采用固定的一秒窗口。在第 $t$ 秒，codec 检查这一秒收到的全部 $F$ 帧，将首帧作为 $I_t$，从剩余 $F-1$ 帧中按峰值选择构建 $P_t$。组装只依赖已经到达的帧，视觉 token 数保持为 $2N_v$ 每秒，与输入帧率 $F$ 无关。

例如一张 $720\times384$ 像素的预处理图像对应 120 个视觉 token。在相同分辨率和合并比例下，完整编码 30 fps 的视频每秒需要 3,600 个视觉 token，APC 的一秒窗口只需要 240 个，相当于十五分之一的视觉 token 预算。随着视频延长，历史 canvas 仍会在上下文中累积。

### 3.5 双工推理：父流观察，子流从因果快照回答

每个时间步，父流将新收到的两个 canvas 预填充（prefill）进语言模型，结合之前的视觉历史、用户问题和已经提交的回答得到上下文 $H_t$，并预测一个控制 token：

$$
d_t\sim p_\theta(d\mid H_t),\qquad d_t\in\{\langle s\rangle,\langle R\rangle\}.
$$

- $\langle s\rangle$：继续观察，等待下一个时间步。
- $\langle R\rangle$：保存快照 $S_t=H_t\oplus\langle R\rangle$，从中分叉子解码器。父、子流共享模型权重，子流继承快照对应的 KV cache 与循环状态。

子流基于快照自回归生成完整的答案 $a_j\sim p_\theta(a\mid S_t,a_{<j})$。父流在这期间继续处理新到达的视觉输入。子流完成后，整段回答作为文本记忆 $M$，按完成顺序插入父流下一步视觉 canvas 之前。

[![父流继续处理后续视频，子流从触发时刻的快照生成回答，完成后提交文本记忆](/blog/assets/llava-onevision-2-5/duplex.webp)](/blog/assets/llava-onevision-2-5/duplex.webp)

*图 2. 在马匹越过障碍物时触发回答，同时让父流继续观察落地过程。图源：原论文 Figure 4。*

快照具有明确的时间边界。父流在回答过程中看到的新事实可以用于新决策和后续回答，当前子流的输出依然基于触发时刻的证据。在快速变化的交互中，回答是否需要随着新画面进行修正，属于这种设计尚需解决的问题。

### 3.6 统一训练：让训练序列和实际快照一致

离线样本采用 QVA（Question–Video–Answer）顺序，将问题放在视频 canvas 之前，然后用交叉熵监督完整答案。流式训练需再现子流真正可以看到的历史。对于第 $k$ 次响应的触发时刻 $\tau_k$，构造一条以该触发时刻为界的训练样本：

$$
X_k=\big[\underbrace{\ldots,I_{\tau_k},P_{\tau_k},\langle R\rangle}_{S_{\tau_k}},\ A_k\big].
$$

之前触发的响应只在原时刻保留 $\langle R\rangle$ 标记，答案经过模拟生成延迟后才作为已完成记忆插入。到 $\tau_k$ 仍未完成的回答不会进入快照。这样，目标答案 $A_k$ 的前缀与推理时的子流上下文相匹配。

[![离线 QVA 序列与按响应时刻截断的在线训练序列](/blog/assets/llava-onevision-2-5/training.webp)](/blog/assets/llava-onevision-2-5/training.webp)

*图 3. 离线问答与在线交互共享同一模型，流式样本的控制状态和完整答案分别受到监督。图源：原论文 Figure 3。*

大多数时间步只需要沉默。为了避免模型过于偏向这一高频状态，训练沿用 UniVIA 的 Segment-Balanced Focal Loss（SBFL）。第 $k$ 个样本仅监督当前问题到本次触发之间的有效控制区间 $\mathcal W_k$。如果同一问题已经有过一次响应，则从前一次响应后的下一时间步开始，减少对历史控制 token 的重复监督。多个问题的监督区间发生重叠时，各自保留共享时间步的真实控制标签，包括其他问题触发的响应。

令目标 token 的预测概率为 $p_i$，答案 token 保持标准交叉熵权重 1。在同时含有两类控制状态的有效区间内，若类别 $c$ 出现 $n_c$ 次，其权重为：

$$
\alpha_c=\frac{|\mathcal W_k|}{2n_c},\qquad
\ell_i=-\alpha_{y_i}(1-p_i)^2\log p_i.
$$

仅有单类时令 $\alpha_c=1$。逆频率权重使沉默与回答获得平衡监督，focal 项进一步减小容易预测的状态的损失贡献。视频 canvas、用户问题、已提交的记忆和有效区间以前的控制 token 均只作输入上下文。

### 3.7 五阶段训练与流式数据

| 阶段 | 训练重点 |
| --- | --- |
| Stage 0 | 冻结视觉编码器和 LLM，用 558K 图文对预热 projector |
| Stage 1 | 解冻视觉编码器，保留冻结的 LLM，用 85M 图像描述及短视频进行视觉语言对齐 |
| Stage 2 | 全参数预训练，加入 260M 重新描述的网页图像、定位任务和最长 180 秒的视频片段 |
| Stage 3 | 序列长度扩展到 100K tokens，加入长视频、空间推理、GUI、跟踪及时间定位任务，长视频占样本的 43% |
| Stage 4 | 128K tokens 上下文，统一离线与流式监督，流式交互占训练混合数据的 19% |

从 Stage 1 起，训练始终混合均匀采样帧和 APC 输入。APC 编码样本在 Stage 1–2 约占 20%，Stage 3 为 35%，Stage 4 为 30%。这使模型能够复用普通帧输入和码流 canvas 接口。

团队新构建的 LLaVA-OneVision-2.5-Streaming-Data 包含约 95K 段完整视频，共 12.6K 小时，以及 391.5K 个流式问答对。问题与答案均带时间戳，提供内容及响应时机的监督。最后一阶段还引入流式描述、体育解说等数据，继续保留图像和长视频指令任务。

## 4. Experiments：感知质量、Token 效率与实时性需要分别衡量

### 4.1 离线视频：最显著的收益来自时间定位

论文在通用视频、高帧率运动、长视频和时间定位四类任务上评测。OV2.5 与同规模 Qwen3.5 共用语言模型架构，比较时关闭 thinking mode，并使用相同评测流程。离线 codec 预算依任务从 64 到 1,024 个 canvas，均匀采样基线也搜索帧数与像素预算。每种配置进行一次 greedy decoding，报告模型在所测试配置中的最好结果，部分自由回答任务同时采用规则提取与 LLM judge，取较高的评分。

以下摘录原论文 Table 1（时间定位采用 mIoU，JumpScore 采用 mAP）：

| 基准 | Qwen3.5-9B | OV2.5-9B | Qwen3.5-4B | OV2.5-4B |
| --- | ---: | ---: | ---: | ---: |
| Video-MME（无字幕） | 73.0 | 74.3 | 71.7 | 71.9 |
| MVBench | 67.1 | 77.2 | 64.0 | 75.5 |
| EgoSchema（subset） | 67.4 | 78.2 | 68.2 | 79.8 |
| FPS-Bench | 29.6 | 33.2 | 25.1 | 31.9 |
| VSTAT | 36.4 | 37.8 | 33.2 | 32.6 |
| Moment-Video | 26.0 | 25.7 | 21.0 | 23.7 |
| LongVideoBench（val） | 68.1 | 71.7 | 62.7 | 71.4 |
| ActivityNet（TimeLens） | 51.5 | 61.7 | 53.8 | 61.6 |
| QVHighlights（TimeLens） | 58.6 | 71.3 | 67.5 | 71.3 |
| JumpScore | 27.1 | 86.1 | 33.6 | 85.5 |

9B 模型在 23 项评测中的 22 项优于 Qwen3.5-9B。4B 模型在其中 21 项同时领先 Qwen3.5-4B 和 VideoChat3-4B。Moment-Video 的 9B 结果与 VSTAT 的 4B 结果略有下降，时序细节任务仍有差异。主表的各列包含不同的视觉输入和训练方案，评价的是完整模型的最佳实测能力。

### 4.2 达到相近准确率需要多少视觉 token？

论文进一步对十项任务画出分数与每段视频平均视觉 token 数量的 Pareto 曲线。比较基准是 Qwen3.5-9B 在测试配置中达到的最高分，并寻找达到或超过该分数的最小实测 OV2.5-9B 视觉预算。基线与 OV2.5 的视觉 token 用量比为 **2.3–24.1 倍**，而且十项任务的最高分都有改善。

[![十项视频任务中 codec 输入和均匀采样在不同视觉 token 预算下的性能曲线](/blog/assets/llava-onevision-2-5/token-efficiency.webp)](/blog/assets/llava-onevision-2-5/token-efficiency.webp)

*图 4. 高帧率运动、时间定位及长视频任务的分数与视觉 token 数量的关系，横轴使用对数刻度。图源：原论文 Figure 1。*

QVHighlights 尤其值得关注。OV2.5-9B 平均只使用 1,055 个视觉 token，就得到 60.1 mIoU，而 Qwen3.5-9B 使用 25,404 个 token 才达到其峰值 58.6。Charades 上，将 Qwen3.5-9B 的采样率从 8 fps 提到 24 fps 使 token 用量增加一倍以上，mIoU 仅提升 0.7。OV2.5-9B 用约 3.6K token 便超过这一成绩。

这里的倍数来自两条实测效率曲线，且部分任务在测试的最小 codec 预算处就已达到目标分数。它直接衡量输入语言模型的视觉 token 效率。端到端计算消耗还包含视频解码、视觉编码和生成文本的成本。

### 4.3 实时感知、主动响应与静态空间能力

原论文 Table 2 比较了最高 30 fps 码流输入的 OV2.5 与采用 1–4 fps 采样的在线模型。以下摘录其实时感知及主动交互结果：

| 基准 | MOSS-VL-11B | OV2.5-9B | VideoChat3-4B | OV2.5-4B |
| --- | ---: | ---: | ---: | ---: |
| OVO-Bench（Overall） | 70.2 | 72.0 | 57.5 | 70.2 |
| OVO-Bench（RTVP） | 75.9 | 82.1 | 74.6 | 81.0 |
| OVO-Bench（BT，历史回溯） | 72.6 | 70.9 | 48.9 | 68.8 |
| StreamingBench（RTVU） | 82.9 | 86.0 | 83.0 | 85.3 |
| StreamingBench（SQA） | 50.4 | 65.6 | 48.4 | 54.8 |
| StreamingBench（PO） | 60.0 | 52.4 | 40.0 | 63.6 |
| OmniMMI（PA） | 66.0 | 68.5 | 40.0 | 68.5 |
| ProactiveVideoQA（mean PAUC） | 47.2 | 37.2 | 37.6 | 33.1 |
| StreamArena（Pro） | 11.8 | 30.7 | — | 25.5 |

OV2.5 的实时感知指标 RTVP、RTVU 较强，4B 的 OVO-Bench 总分也与 MOSS-VL-11B 相同。不过后者在历史回溯和 ProactiveVideoQA 上领先，主动输出 PO 甚至是 OV2.5-4B 高于 OV2.5-9B。更丰富的运动证据可以帮助理解当前画面，长程历史利用与精确响应时机仍各有难点。跨模型实验包含不同的帧率与训练数据条件。

同一模型在 15 项单图评测上也保留了较强的空间推理能力。9B 版本的 RefSpatial-Bench 从 Qwen3.5-9B 的 40.0 提高到 61.4，EmbSpatial 从 76.9 提高到 81.6。文本密集的 OCRBench 和 DocVQA 则分别为 83.1 与 93.9，低于基线的 88.3 与 95.9。作者推测 $3\times3$ patch 合并带来的细节压缩可能影响小字号文字识别。

### 4.4 固定模型与预算，APC 本身贡献了什么？

为了分离视觉输入的作用，论文使用相同的 OV2.5 视觉编码器、projector 和 Qwen3.5-4B-Base，分别用 Readiness 或 APC 编码数据。对每段视频匹配锚帧数 $I$ 和总 canvas 数 $C$，从共享的冻结 ViT 预热 checkpoint 出发，随后在相同样本顺序、优化条件和随机种子下全参数训练一轮，共 79,800 个视频问答样本、4,497 个训练步骤。

在 512 段留出的验证视频上，两种训练设置的每个 checkpoint 都使用两种输入方式重评。143 个 checkpoint 中，固定权重时切换到 APC 输入均降低验证困惑度（PPL）。终点结果为：

| 训练策略 | 验证输入 | PPL ↓ |
| --- | --- | ---: |
| Readiness | Readiness | 1.2297 |
| Readiness | APC | 1.2243 |
| APC | APC | 1.2177 |

前两行的差异直接反映输入选块的影响，第三行进一步体现适配该表示的训练收益。

论文另外调查 QVHighlights 中 239 个短事件问题，选取两种策略都没有在事件区间放置 I-anchor 的案例。APC 在其中 182 个（76%）提高事件网格的空间覆盖率，平均覆盖率从 38.3% 提高到 54.9%。事件区间的覆盖效果还取决于选中块来自哪个时刻，因此与每个 P-window 内的全位置覆盖率有所区别。

[![相同的 66 块预算下，Readiness 重复选择树叶区域并遗漏指向的手，APC 捕获手势](/blog/assets/llava-onevision-2-5/spatial-coverage.webp)](/blog/assets/llava-onevision-2-5/spatial-coverage.webp)

*图 5. 同样的块预算下，Readiness 覆盖 26 个不同空间位置，APC 覆盖全部 66 个位置，并保留了关键的指向手势。图源：原论文 Figure 7。*

图中实际事件发生在 59–66 秒，Readiness 预测的 100–102 秒与真值没有重叠，APC 预测 60–66 秒，IoU 为 0.86。用相同帧和分数重放选块过程，全局 Top-$K$ 在连续 13 帧都选择了同一片摇动的树叶。APC 在该位置仅选择峰值帧，从而留下其他位置的观察预算。这比完整模型的跨基准成绩更直接地说明空间约束如何帮助短事件定位。

### 4.5 感知延迟：双工推理缓解回答造成的积压

单独的运行时压力测试在单张 A800-80GB GPU 上进行，串行与 fork-and-commit 使用相同权重、vLLM runtime 及每帧 32 个视觉 token 的输入预算（100K 像素）。串行基线在文本解码期间将新帧排队，省去额外的记忆预填充。报告取三次运行的中位数，将感知延迟超过一帧间隔的帧计为迟到帧。

| 实验条件 | 串行 4B | 双工 4B | 串行 9B | 双工 9B |
| --- | ---: | ---: | ---: | ---: |
| 1 fps，2,048-token 回答，峰值帧延迟 | 16.4 s | 119 ms | 25.2 s | 187 ms |
| 15 fps，128-token 回答，迟到帧 / 次 | 30 | 0 | 47 | 0 |
| 20 fps，128-token 回答，迟到帧 / 次 | 65 | 0 | 98 | 17 |

[![响应长度变化时的峰值帧延迟及不同输入帧率下每次响应造成的迟到帧数量](/blog/assets/llava-onevision-2-5/latency.webp)](/blog/assets/llava-onevision-2-5/latency.webp)

*图 6. 双工和串行推理在相同硬件与输入预算下的延迟对照。左图固定 1 fps，右图固定 128-token 回答。图源：原论文 Figure 8。*

在 1 fps 下，双工推理将 2,048-token 回答期间的峰值帧延迟降低两个数量级以上，文本解码额外开销低于 3%。在较高输入率下，即便子流只需生成 128 个 token，串行执行也出现大量迟到帧。双工的 9B 模型能在 15 fps 时满足全部帧的截止时间，到 20 fps 时仍有 17 帧迟到。

方法中提到的 30 fps 是 codec 可以检查的源视频帧率，基于每秒两个 canvas 的在线表示。上述延迟实验按每帧 32 个视觉 token 供给推理系统，最高测试输入率为 20 fps。实际从事件发生到响应还包含一秒窗口内的等待、控制 token 决策和完整答案的生成时间。187 ms 衡量的是特定条件下的峰值感知延迟。

## 5. Conclusion

OV2.5 把视频理解的两个瓶颈联系起来。APC 从编码开销出发，将视觉预算分配给不同时间段和空间位置，保留选中块的时空坐标。Fork-and-commit 把完整回答的生成放在独立的推理状态中，使父流能够持续更新观察。离线问答与在线响应可以通过同一套序列监督训练，形成共享权重的 4B 和 9B 模型。

目前的实验尤其支持短事件感知、时间定位和长回答期间的感知效率提升。用于持续交互时，仍需衡量每秒一次触发决策的时间粒度、父流不断增长的上下文和并发生成的资源成本。一个正在解码的回答也可能在新事件发生后变得过时。

对 computer-use agent 和具身系统而言，持续感知可以为后续行动提供更及时的视觉证据。能否根据新证据修订尚未完成的判断、在限定内存下保持长历史的一致性，以及将感知与决策的延迟转化为实际任务中的成功率，是下一步值得研究的问题。

## References

- Glint Lab, MVP Lab. [LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/blob/44bf2b0a63affa31f5967458d441f65b6e5f7cb5/paper/LLaVA-OneVision-2.5_Towards_Codec-Native_Full-Frame-Rate_Streaming_Intelligence.pdf). Technical report, 2026-12-21.
- Xiang An et al. [LLaVA-OneVision-2: Towards Next-Generation Perceptual Intelligence](https://arxiv.org/abs/2605.25979v2). arXiv:2605.25979v2, 2026-12-01.
- Weisong Liu et al. [UniVIA: A Unified Video Intelligence Architecture for Offline Understanding and Duplex Streaming Interaction](https://arxiv.org/abs/2612.24193v2). arXiv:2612.24193v2, 2026-12-17.
