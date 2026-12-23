---
title: "Robot-Use Agents (RUA)：Learning to Use Robots with General Large Vision-Language Models"
date: "2026-12-23"
paperDate: "2026-12-21"
category: papers
summary: "Robot-Use Agent 让通用视觉语言模型直接参与机器人的定位、动作决策、执行与纠错。以 Fast-RUA 和 Native-RUA 为重点，结合 PEAR、CaPtain、Phycoder、TurboRUA、PEAR-Go、Datum 与 Unified-RUA 等工作，分析动作接口、三维感知、后训练、长程记忆和实时控制之间的关系，以及不同实验协议下的能力边界。"
tags: ["Embodied AI", "Agents & Self-Improvement"]
keywords: ["Robot-Use Agent", "RUA", "Native-RUA", "Fast-RUA", "PEAR", "PEAR-Go", "CaPtain", "Phycoder", "SPARK", "TurboRUA", "Datum", "Unified-RUA", "FlashRUA", "LiveRUA", "Robot-Use Reinforcement Learning", "Code as Policy", "Harness", "3D Grounding", "LIBERO", "RoboDojo", "RoboTwin", "RoboLab", "Sim-to-Real"]
draft: false
featured: false
cover: /blog/assets/robot-use-agents/native-overview.webp
---

## 1. Motivation：模型会推理，怎样让它真正学会使用机器人？

假设指令是“把红色积木叠在蓝色积木上”。如果蓝块被手臂挡住，模型需要记住它原来的位置。如果红块抓偏了，模型需要根据最新观察判断夹爪是否为空，再调整抓取位置。当人移动蓝块时，还要重新测量目标的位置。完成一次操作同时需要语义理解、精确空间定位、运动执行以及根据反馈修正决策的能力。

视觉语言动作模型（VLA）通常直接从图像、语言和机器人状态预测一段动作。世界动作模型（WAM）进一步利用未来视觉状态的预测帮助学习动作。这两类模型擅长连续运动，任务分解、主动重新观察和长程纠错的质量则取决于具体模型所学到的能力。另一种路线从通用视觉语言模型（VLM）的推理与工具使用能力出发，将它接入机器人，训练它在每轮物理反馈后自己决定下一步操作。

这种 **Robot-Use Agent（RUA）** 的交互方式与 Computer-Use Agent（CUA）相似。CUA 观察屏幕，再决定点击或输入。RUA 观察相机图像、末端位姿和夹爪状态，再决定运动命令或编写机器人代码。底层控制器负责将命令变成电机运动，执行结果回到模型，形成闭环。

[![VLA 与 WAM、模块化机器人 Agent 和 Native-RUA 的决策与执行接口](/blog/assets/robot-use-agents/paradigms.webp)](/blog/assets/robot-use-agents/paradigms.webp)

*图 1. Native-RUA 论文比较了动作策略、工具编排与直接生成三维子目标代码三种系统。图源：[Native-RUA Figure 1（裁剪）](https://arxiv.org/pdf/2612.28879v1#page=4)，Wang et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。*

GPT-6 Astra 等前沿模型已经展示了从图像出发完成机器人任务的能力，PEAR [1] 进一步证明开放权重模型可以通过仿真强化学习获得这种能力。接下来的难题是怎样在有限算力、精确几何和持续变化的物理世界中训练、部署同样具有通用推理能力的 Agent。Fast-RUA [2] 着重解决每轮推理太慢和训练成本过高的问题，Native-RUA [3] 则将问题推进到三维定位、可变长度子目标和跨轮状态记忆如何共同工作。

## 2. Insight：真正需要学习的能力与机器人接口密切相关

### 2.1 每轮可以输出一个动作、一段代码，也可以是一条轨迹

设任务指令为 $g$，第 $k$ 轮观察为 $o_k$，历史与可用的记忆为 $m_k$。将 RUA 的交互抽象为

$$
(z_k,a_k)\sim\pi_\theta(\cdot\mid g,o_k,m_k),
\qquad (o_{k+1},r_k)=\operatorname{Exec}(a_k),
$$

其中 $z_k$ 是可选的推理，$a_k$ 是可执行输出，$r_k$ 是执行结果（例如末端是否到达、夹爪是否持物）。下一轮依据新的观察和记忆继续决策。不同工作的主要区别之一就是 $a_k$ 的表示和执行反馈的时机。

| 路线 | 一次模型输出 | 空间定位与控制 |
| --- | --- | --- |
| PEAR、TurboRUA、PEAR-Go、Datum | 文本形式的末端运动命令 | VLM 根据 RGB 和机器人状态估计目标，控制器执行位姿命令 |
| Phycoder | 一段含多个航点的运动命令 | VLM 直接预测基座坐标系中的运动段，接收物理执行结果 |
| CaPtain、Fast-RUA | 调用感知、测量和运动工具的 Python | VLM 组织工具调用，借助外部感知和几何计算获得目标位置 |
| Native-RUA | 对象相对的、可中断的 Python 子目标 | VLM 自己定位二维语义关键点，标定几何求得三维锚点，执行器反馈接触事件 |
| Unified-RUA | 并行解码的连续轨迹块及可选文本推理 | VLM 直接生成连续运动，按需调用工具或更新计划 |

这里的 harness 指连接模型与环境的执行接口，包括相机和状态读取、坐标转换、逆运动学（IK）、动作执行及回执等。工具增强路线还可以在 harness 中包含分割、目标测量或抓取模块。Tool-free RUA 仍然需要基本机器人控制接口，它将识别、空间判断和动作选择交给模型本身。Native-RUA 所说的 native 强调语义定位和操作决策进入同一个 VLM 的权重，同时保留确定性的相机几何和控制原语。

### 2.2 语义定位、几何计算与动作生成可以有各自的职责

例如从两张图像中找到同一个杯沿，需要模型理解杯子及其可抓取部位。从这些像素求三维位置，已知相机参数时可以用投影几何完成。再确定夹爪如何从杯沿上方接近、怎样转向、预留多大间隙，需要建模操作相关的知识。

Fast-RUA 将其中耗时的三维测量交给工具，Native-RUA 进一步让 VLM 学习关键点与物体相对运动的联系。相对坐标具有一个实用优势。当物体整体移动时，只要准确重新定位，原来学到的局部抓取方式就有机会继续使用。在更换相机和机器人初始姿态时，几何接口也能减少模型重新估计坐标的负担。

另一侧的工具自由路线尝试让模型自己从视觉反馈算出运动。它更容易在复杂的语言目标和感知结果之间直接修正判断，但对坐标约定、初始机器人姿态和视觉尺度的适应能力提出了更高要求。

### 2.3 真实的物理反馈决定什么时候需要再次推理

接近物体的大部分自由空间运动可以由控制器连续完成。接触、抓取、滑落、放下物体、目标发生移动等事件则可能改变后续计划。如果每移动几厘米都让 VLM 生成数千 token，机器人会频繁停顿。如果一次生成了过长的程序，发现抓空时可能已经继续执行了错误的搬运动作。

对于串行的 RUA，可以近似将任务的耗时写成每轮观察处理、模型生成、工具执行和物理运动的累计时间

$$
T_{\mathrm{episode}}\approx\sum_{k=1}^K
(t_{\mathrm{prefill},k}+t_{\mathrm{decode},k}
+t_{\mathrm{tool},k}+t_{\mathrm{motion},k}).
$$

减少 token、减少决策轮数、在运动过程中提前推理、让执行器独立处理异常，都会影响最终耗时。Fast-RUA 主要缩短每轮生成时间，Native-RUA 同时改变每轮命令的粒度，而 Unified-RUA、FlashRUA 和 LiveRUA 继续探索连续运动与异步反馈。

## 3. Method：从纯仿真 RL，到工具、数据和执行接口的共同设计

### 3.1 PEAR：直接用任务成败训练模型使用机器人

PEAR [1] 从 Qwen3.8-27B 出发，每次输入相机图像、机器人状态、指令和完整交互历史。模型推理后产生 JSON 格式的末端状态增量，长度用厘米，角度用弧度。每次运动执行至目标或受阻停下，再观察并决策。在仿真中以任务成功的二元奖励做多轮 GRPO，同一条轨迹的生成 token 共享组内优势。

[![PEAR 对照计算机使用 Agent 和机器人使用 Agent 的观察、推理、动作与执行流程，并累积此前的交互上下文](/blog/assets/robot-use-agents/pear-method.webp)](/blog/assets/robot-use-agents/pear-method.webp)

*图 2. PEAR 将计算机使用 Agent 的交互范式迁移到机器人，模型输出末端运动命令，由逆运动学与控制器执行，并在新一轮读取反馈。图源：[PEAR Figure 2（裁剪）](https://arxiv.org/pdf/2611.18562v2#page=3)，Tang et al.*

对同一任务的同一初始状态采样 $G$ 条轨迹，以 $R_i\in\{0,1\}$ 表示成功或失败，则基本组内优势为

$$
\hat A_i=\frac{R_i-\bar R}{\sigma_R+\epsilon}.
$$

如果从同一初始状态出发的单次成功概率为 $p$，在独立采样的简化假设下，一组同时含成功和失败的概率为

$$
P_{\mathrm{mixed}}=1-p^G-(1-p)^G.
$$

GRPO 需要这种结果有差异的轨迹提供相对奖励信号。PEAR 在训练中每组采样 8 条轨迹，先训练已有少量成功的 LIBERO-Spatial、Object 和 Goal 任务，在第 149 次更新才加入 Long。这个课程充分利用了容易任务的成功信号。随着能力迁移，模型开始能够探索原先几乎从不成功的任务。

PEAR 在 LIBERO 使用最大 256k token 的序列长度并运行在较高推理强度下。由于每一轮都涉及一次完整的文本生成，长程任务中会累积大量推理和图像 token。即使已经获得正确的前几个动作，后期失败仍可能使整段轨迹获得负优势。

### 3.2 Fast-RUA：将重复的三维计算交给工具，学习简洁的机器人决策

Fast-RUA 的基础模型仍然是 Qwen3.8-27B。作者观察前沿模型操作机器人时经常编写用于转换相机坐标、三角测量和射线求交的代码，于是将这些计算整理为通用感知工具，配合低层的运动与夹爪接口。

每个 episode 使用一个持续存在的 Python 会话。模型可以调用 `robot.find` 查找描述或像素位置对应的候选掩码，再调用 `robot.measure` 测量物体中心及尺寸。工具利用深度点云（可用时）、多视角轮廓和标定几何完成测量。每轮可以在同一代码块内计算抓取位姿、检查可达性、控制机械臂和读取结果，之前定义的变量仍可用于后续代码。新的图像和执行反馈进入下一轮上下文。

[![Fast-RUA 在仿真中通过持久 Python 会话收集专家操作，混合机器人示范与视觉问答进行 SFT，再用任务成败反馈做 RL，并部署到真实机器人](/blog/assets/robot-use-agents/fast-rua-method.webp)](/blog/assets/robot-use-agents/fast-rua-method.webp)

*图 3. Fast-RUA 的仿真专家轨迹、简洁代码与 VQA 联合 SFT、在线分组 RL 和真实机器人部署。测量工具与运动接口由共享 Python 会话提供。图源：[Fast-RUA Figure 3（裁剪）](https://arxiv.org/pdf/2612.06021v3#page=4)，Guo et al.*

训练分为两步。

1. **Concise-reasoning SFT。** 在 RoboDojo、LIBERO-PRO、RoboTwin 2.0 和 RoboCasa 中用 GPT-6 Astra 收集通过仿真任务验证的专家轨迹。论文共得到 2,793 条轨迹、306 个任务设置和 33,932 个决策步骤。学生学习非思考模式下的简短计划和可执行代码，每轮通常生成约 100–300 token。为保留通用能力，还用基础模型自身在通用 VQA 任务上启用思考模式生成的回答做共同训练，两种数据各自按目标 token 归一化后等权计算损失。
2. **Online RL。** 在标准 LIBERO 四个任务集合中，学生继续使用相同工具和非思考输出格式自主尝试。每组仍采样 8 条轨迹，使用任务成败奖励，过滤结果一致的组。较高的初始成功率和更短的回答同时提升有效训练样本的比例和生成速度。

这里的 non-thinking mode 允许模型输出简短自然语言计划。简洁轨迹监督教会模型如何组织工具调用，三维感知接口提供决策所需的空间信息，两者共同减少了模型自行编写测量程序和反复试探的成本。

### 3.3 Native-RUA：三维物体锚点、事件驱动执行与递归后训练

Native-RUA 将 Qwen3.5-9B post-train 成可以直接使用多视角 RGB 和机器人状态的模型。它提供坐标网格、像素裁剪、相机标定参数和通用运动原语，语义定位过程由模型自己完成，部署时使用 RGB 图像和本体状态，无需额外深度传感器、训练好的外部分割器或抓取模型。

[![Native-RUA 从相机图像定位二维关键点，生成三维锚定的 Python 代码，经守卫执行获取回执，并交替训练](/blog/assets/robot-use-agents/native-overview.webp)](/blog/assets/robot-use-agents/native-overview.webp)

*图 4. Native-RUA 的推理循环和三阶段训练。图源：[Native-RUA Figure 2（裁剪）](https://arxiv.org/pdf/2612.28879v1#page=7)，Wang et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。*

#### 3.3.1 从二维关键点到可执行的三维子目标

**第一步是把图像中的目标转换为有物理意义的三维锚点。** 假设 VLM 在第 $v$ 个视角中找到了目标像素 $\tilde u_v=[u_v,v_v,1]^\top$，已知相机内参 $K_v$、相机到基座的旋转 $R_v$ 与相机中心 $o_v$，该像素在基座坐标系中的单位射线方向为 $d_v=R_vK_v^{-1}\tilde u_v/\|R_vK_v^{-1}\tilde u_v\|$。由于图像定位存在误差，不同相机的射线可能无法精确相交，于是寻找与所有射线距离平方和最小的点

$$
\hat p=\arg\min_p\sum_{v=1}^{V}\|P_v(p-o_v)\|^2,
\qquad P_v=I-d_vd_v^{\top}.
$$

在几何条件良好时有闭式解

$$
\hat p=\left(\sum_v P_v\right)^{-1}\sum_v P_vo_v.
$$

对于位于已知高度平面上的目标，也可以用单视角射线与平面求交。多视角估计需要通过视差、正深度和重投影误差检查，论文使用 3 px 的各视角重投影误差上限。无法可靠测量时返回诊断，模型可以重新观察或获取新的腕部相机视角。坐标网格和局部放大帮助 VLM 读出目标像素，几何变换由程序精确计算。

**第二步是学习以物体为基准的运动。** 一组航点可以写成

$$
p_j=\hat p+\Delta p_j.
$$

若偏移定义在物体局部坐标系中，再按估计的平面朝向 $\hat\psi$ 应用旋转 $R_z(\hat\psi)$。这样，抓取、抬升和放置的几何轨迹可以随着在线测量的物体锚点迁移，而基座坐标使目标不依赖机械臂当前所处位置。模型仍需学会准确识别目标和选择适当的抓取区域、偏移及夹爪方向。

**第三步是让一次代码调用对应一个有明确反馈边界的子目标。** 例如在抓取阶段，代码可以连续完成悬停、下降、合拢夹爪并检查是否持物。发生意外接触、运动停滞或滑落时，受保护的控制原语会中断剩余代码，返回新图像、机器人状态、可达性和持物等结构化执行回执。模型据此重新决定要执行的子目标。对于按压按钮等预期发生接触的行为，接口也能区分预期接触与异常停止。

**第四步是在跨轮交互中维护物理状态记忆。** 例如抓走红块之后，蓝块仍能作为放置目标，即使腕部相机暂时看不见它。Native-RUA 的 Python 沙箱持久保留三维坐标变量，物理状态发生变化时，归档系统会把旧状态版本的感知记录标为过期。VLM 根据回执和新观察重新测量可能被移动的物体，静止目标仍可通过程序保留的变量继续使用。上下文投影将输入限制在 32k token 内，保留起始图像、近期观察和执行回执，压缩旧轮次并丢弃此前的思考文本。状态标记本身无法判断某个物体是否受到意外扰动，模型仍需要学习何时重新观察。

#### 3.3.2 数值精度、失败恢复与递归改进

除了执行接口，Native-RUA 还有一套三阶段训练方法。

1. **Continual pre-training（CPT）。** 用跨基准的机器人代码与 127k 通用 VQA 数据进行一轮持续预训练，建立二维坐标定位、三维几何和控制代码的基本能力。视觉编码器保持冻结，后续更新视觉投影层和语言模型。
2. **Recovery-aware SFT。** 将原有机器人的成功示范转换成可回放验证的 Python 子目标，并加入多个教师模型在仿真中的在线探索轨迹。LIBERO 一共使用 6,410 条 SFT 轨迹、29,189 个决策步骤。训练时将失败操作保留在上下文中，屏蔽异常轮次作为生成目标的损失，继续学习其后的正确恢复操作。
3. **Recursive improvement。** 在线 RL 探索新解法和恢复行为，之后用新采集的高质量成功轨迹再次 SFT，将已获得的能力巩固到权重中。三个仿真基准共享 CPT 初始化，分别在各自训练集上进行第二、三阶段训练。

SFT 的一个有趣细节是数字 token 的损失。对于目标数字 $d^*$，作者在普通交叉熵之外添加了一个一维 Wasserstein-1 距离

$$
\mathcal L_{\mathrm{num}}=\sum_{d=0}^{9}\tilde p_\theta(d)\,|d-d^*|,
$$

其中 $\tilde p_\theta(d)$ 是模型在十个数字 token 上重新归一化的概率。它鼓励错误预测也靠近目标数字，交叉熵继续提供对精确数值和代码语法的监督。该项作用在单个数字 token 上，完整坐标的数值精度仍需要上述监督与几何检查配合。

Native-RUA 还修改了 RL 的负优势分配。如果模型在第一轮正确测量物体，后续因一次抓取失误而失败，将负优势均匀分给整条轨迹可能破坏已经正确的定位。它对失败轨迹的初始观察和部分已验证的抓前轮次免除负优势，并限制组内负优势相对正优势的总量。在 LIBERO 的部分扰动 rollout 上跳过负梯度，同时使用参考策略与 SFT 锚定约束。在线 RL 和成功轨迹巩固交替进行，LIBERO 的最终版本经历了 14 个递归改进轮次。

### 3.4 CaPtain：用物理状态为每次工具调用分配贡献

CaPtain [4] 从 Qwen3.5-4B 出发，构造包含感知、测量、可达性检查和运动原语的 harness。其感知工具使用 RGB-D、SAM 3 分割与 Molmo2 指点，抓取位置、接近方向、末端姿态和夹爪时机由 Agent 根据测量结果计算。SFT 使用同一套 harness 收集的前沿模型交互轨迹，并屏蔽重复执行失败或陷入恢复循环的轮次的监督损失，同时混入 VQA 数据。

[![CaPtain 的策略模型编写 Python 调用低层感知与运动工具，读取执行回执，并在训练中用读取仿真物理状态的 critic 估计逐请求贡献](/blog/assets/robot-use-agents/captain-method.webp)](/blog/assets/robot-use-agents/captain-method.webp)

*图 5. CaPtain 的低层 API 交互流程与后训练框架。训练期间的 Physics Critic 利用仿真状态为各次操作分配信用，部署时由策略直接使用机器人接口。图源：[CaPtain Figure 2（裁剪）](https://arxiv.org/pdf/2610.40799v3#page=4)，Fan et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。*

在 RL 中，一次机器人任务可能包含几十次感知与动作请求。CaPtain 训练一个能看到仿真特权状态的 Physics Critic，读取物体位姿、抓取状态和目标距离等信息，估计当前状态下最终完成任务的概率。对一次工具请求 $t$，它在相同的请求索引下计算物理状态改变贡献

$$
\delta_t=c_t+V_\phi(s_{t+1},t)-V_\phi(s_t,t),
$$

其中 $c_t$ 是请求成本。固定价值函数的请求索引 $t$，可以减少剩余请求预算变化造成的价值下降对单次动作贡献的干扰。再通过 GAE 把后续的物理进展归因给为其提供信息的观察请求。训练完成后移除 critic，策略在部署时只使用相机、机器人的公开状态和执行工具。

### 3.5 PEAR-Go：原子任务课程与思考额度

PEAR-Go [5] 将已有仿真示范在夹爪开合与子目标结束处分段，提取短而可验证的原子任务和相应的合法起始状态。例如从已抓起物体的状态直接开始训练放置，可以为基础模型提供原本难以探索到的后续状态。示范用来定义任务与初始化状态，模型仍通过 RL 搜索动作。从原子任务逐步恢复完整任务和长程操作，使初期有效探索更容易发生。

[![PEAR-Go 从抓取与放置的示范中提取原子任务，以及沿原轨迹选出的不同起始状态](/blog/assets/robot-use-agents/pear-go-atomic.webp)](/blog/assets/robot-use-agents/pear-go-atomic.webp)

*图 6. PEAR-Go 的原子任务训练把完整抓放示范划分为可独立验证的两个子任务，并从其中间状态启动 RL。图源：[PEAR-Go Figure 1（裁剪）](https://arxiv.org/pdf/2612.29072v1#page=1)，Chen et al.*

训练另引入 Thinking Allowance Reward，给首轮和后续轮次分别约 3.5k 与 1k 思考 token 的额度。记第 $t$ 轮的思考长度为 $\ell_t$、额度为 $b_t$，令 $R_{\mathrm{succ}}$ 为任务成败奖励，则

$$
E=\sum_t\max(0,\ell_t-b_t),\qquad R=\frac{R_{\mathrm{succ}}}{1+E/s}.
$$

其中 $s$ 为折扣强度参数。成功轨迹即使有较长的必要推理，也能获得正奖励，而短推理的成功轨迹得到更高奖励。推理时还使用 Action-aware Context Dropping（ACD）。每次夹爪开合标记子任务边界，删除已完成子任务的旧图像和推理，保留首轮计划、近期观察以及所有动作和机器人状态。

[![PEAR-Go 的 Action-aware Context Dropping 按夹爪事件删除已完成子任务的旧观察与推理，随动作阶段切换缩减上下文](/blog/assets/robot-use-agents/pear-go-context.webp)](/blog/assets/robot-use-agents/pear-go-context.webp)

*图 7. PEAR-Go 在推理过程中按夹爪开合事件保留当前子任务的上下文和首轮计划，减少每轮需要处理的视觉与推理 token。图源：[PEAR-Go Figure 5（裁剪）](https://arxiv.org/pdf/2612.29072v1#page=5)，Chen et al.*

### 3.6 Phycoder：动作块与对齐物理状态的强化学习

Phycoder [6] 继续从 Qwen3.8-27B 直接做二元奖励 RL。每次模型输出由多个 6-DoF 航点组成的运动段，并在实际执行后读取末端位姿变化、夹爪和接触情况。下一轮上下文保留当前 RGB、机器人状态、可选的起始图像和有限的物理执行回执，由此缩短长程交互的历史输入。

[![Phycoder 的物理编码闭环通过当前图像、机器人状态和物理回执生成多航点动作块，并连接 SPARK 强化学习引擎](/blog/assets/robot-use-agents/phycoder-method.webp)](/blog/assets/robot-use-agents/phycoder-method.webp)

*图 8. Phycoder 的动作段生成与物理回执循环，以及 SPARK 中的状态对齐、梯度平衡和异步探索调度。图源：[Phycoder Figure 2（裁剪）](https://arxiv.org/pdf/2612.15470v1#page=4)，Liu et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。*

作者提出 SPARK 用于训练这个模型。在同一初始状态启动的 rollout 组中，首轮动作可以直接比较。后续轨迹已经进入不同的物理状态，此时失败结果可能掩盖先前执行正确的抓取。因此，State-Aligned HDPO 在首轮保留标准组内优势，后续失败轨迹的尾段获得零优势，成功轨迹则根据完成轮数和质量进一步加权。

另一个措施是将推理 token 和动作及记忆 token 的梯度贡献平衡为 50/50，避免几千个思考 token 淹没少数动作 token 的监督。在训练调度中，对稀疏成功任务利用模型自己的成功经验进行同初态的受限重放，并使耗时较长的多阶段 rollout 也能进入更新批次。这使整个训练可以从全部 40 个 LIBERO 任务同时启动。

[![标准多轮 GRPO 与 SPARK 的比较，同初态首轮进行组内对比，物理状态分叉后按轨迹质量分配优势，并平衡推理和动作的梯度](/blog/assets/robot-use-agents/phycoder-spark.webp)](/blog/assets/robot-use-agents/phycoder-spark.webp)

*图 9. SPARK 首轮保留基于共同初态的组内优势，后续重点学习优质成功轨迹，并平衡思考与动作 token 的梯度。图源：[Phycoder Figure 3（裁剪）](https://arxiv.org/pdf/2612.15470v1#page=6)，Liu et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。*

### 3.7 TurboRUA：从教师、专家与学生轨迹蒸馏小模型

TurboRUA [7] 针对 Qwen3.5-4B 难以直接启动在线 RL 的问题，构造了三种互补的 SFT 数据。

1. **Teacher。** 从 27B PEAR 在仿真中完成任务的 rollout 提取推理和动作，保留实时观察与交互记录。
2. **Expert。** 对于教师无法完成的场景，将仿真示范和预训练机器人策略的连续动作离散化，用回放验证，再让语言模型补充每一步的解释。
3. **Student。** 用前两类数据训练中间学生模型，让它在教师失败的场景中探索并采集自己的成功轨迹，缓解专家轨迹和学生交互状态之间的差异。

[![TurboRUA SFT 流程，教师成功轨迹结合经过回放和推理标注的专家示范，中间学生进一步探索教师未解的初态，最终合并三种轨迹](/blog/assets/robot-use-agents/turborua-sft.webp)](/blog/assets/robot-use-agents/turborua-sft.webp)

*图 10. TurboRUA 的三源 SFT 数据构造。教师负责常规任务示范，专家补充困难任务，中间学生探索获得与自身决策分布更加接近的轨迹。图源：[TurboRUA Figure 3（裁剪）](https://arxiv.org/pdf/2612.21840v1#page=5)，Zhang et al.*

最终的 SFT 数据共有 3,288 个轨迹样本，其中教师 2,263、专家 658、学生 367。在线 RL 进一步使用物理过程里程碑提供对任务进度的部分奖励，对重复输出及格式错误施加 token 级惩罚，并鼓励用更少的动作和控制步完成任务。

[![TurboRUA 在线 RL 框架对每组交互轨迹计算过程奖励、退化行为惩罚及效率调整，并作用于生成 token 的优势](/blog/assets/robot-use-agents/turborua-rl.webp)](/blog/assets/robot-use-agents/turborua-rl.webp)

*图 11. TurboRUA 的在线 RL，结合任务进度、重复行为惩罚与动作效率调整不同轨迹及 token 的优势。图源：[TurboRUA Figure 4（裁剪）](https://arxiv.org/pdf/2612.21840v1#page=6)，Zhang et al.*

推理时，基于公开的机器人状态和已执行动作识别抓取、释放、空抓、滑落和转向等事件。超过长度阈值后，完整保留首轮、最近几轮及这些关键事件的观察，中间普通轮次仅保留机器人状态和动作。这提高了小模型对历史操作的利用效率。

### 3.8 Datum：利用仿真状态自动生成推理、动作和恢复示范

Datum [8] 直接使用仿真特权状态和任务脚本来生成 SFT 数据。在 LIBERO 的 2,543 个布局上，作者用六种脚本技能构造示范。例如已知当前夹爪到抓取点的三维偏移，脚本可以确定接近动作，并用模板填入准确的偏移量，构造与动作一致的简短推理。

数据增强分为两个维度。改变坐标方向、原点、字段名和绝对或相对命令等接口描述，让同一个真实运动对应不同文本命令。故意扰动脚本动作，采集抓空、掉落等真实执行失败后的观察和纠正动作，回放确认纠正可以继续完成任务。

[![Datum 从仿真物体与夹爪状态填充推理和动作模板，并通过坐标约定变化和抓取失败恢复生成增强数据](/blog/assets/robot-use-agents/datum-method.webp)](/blog/assets/robot-use-agents/datum-method.webp)

*图 12. Datum 的合成基础示范与两种增强，分别监督同一运动在不同坐标约定下的表达，以及抓空后根据观测重新调整和抓取。图源：[Datum Figure 3（裁剪）](https://arxiv.org/pdf/2612.35146v1#page=5)，Zhang et al.*

这些机器人数据与基础模型自己生成答案的通用 QA 样本共同用于 Qwen3.5-4B 的 SFT，之后可以继续用任务成败奖励进行在线 RL。模型输入仅包含相机和机器人的公开状态，训练所用的物体真值和脚本无需部署。合成示范的作用是让小模型能够从原本成功概率极低的操作开始积累经验。

### 3.9 Unified-RUA：统一语言推理与并行连续轨迹生成

Unified-RUA [9] 基于 RoboBrain2.5-4B，把连续动作预测也放入通用 VLM 的输出接口中。模型冻结原有语言输出头，选出 256 个罕用的独立 token 用于运动表示。文本生成时屏蔽动作 token，生成动作时使用相应子词表，从而减少两种输出之间的干扰。

[![Unified-RUA 用共享 VLM 主干分别生成文本工具调用与连续动作参数，由首个 token 路由快速动作模式、推理模式和通用问答](/blog/assets/robot-use-agents/unified-rua-architecture.webp)](/blog/assets/robot-use-agents/unified-rua-architecture.webp)

*图 13. Unified-RUA 通过统一主干和输出子词表，在文本推理、工具调用与并行轨迹输出之间切换。快速模式可直接解码动作。图源：[Unified-RUA Figure 3（裁剪）](https://arxiv.org/pdf/2612.16356v2#page=4)，Zhan et al.*

每条机械臂通过 25 个并行 query 预测六个运动维度各四个 Legendre 多项式系数以及夹爪控制量。若 $c_{d,m}$ 为第 $d$ 个运动维度上的第 $m$ 个系数，可将轨迹写成

$$
\xi_d(\tau)=\sum_{m=0}^{3}c_{d,m}\,\tilde P_m(\tau),\qquad \tau\in[-1,1].
$$

其中 $\tilde P_m$ 是归一化的 Legendre 多项式。这允许模型在一次并行前向计算中生成 0.4 秒的连续轨迹（20 Hz，共 8 步）。每次决策的首 token 还决定立即生成动作块，或先推理、调用工具、更新子目标，然后复用 KV cache 生成轨迹。离线 SFT 将机器人轨迹与 VQA、通用工具调用放在同一生成接口中训练。

[![Unified-RUA 用 25 个并行 query 得到 24 个连续运动系数和 1 个夹爪控制量，经过 Legendre 多项式重构连续轨迹](/blog/assets/robot-use-agents/unified-rua-trajectory.webp)](/blog/assets/robot-use-agents/unified-rua-trajectory.webp)

*图 14. Unified-RUA 将离散动作子词表上的概率分布转换为连续系数，并利用 Legendre 多项式合成连续轨迹。图源：[Unified-RUA Figure 4（裁剪）](https://arxiv.org/pdf/2612.16356v2#page=4)，Zhan et al.*

### 3.10 FlashRUA：可复用动作队列与快速执行抢占

FlashRUA [10] 研究如何在较长的规划间隔内持续执行动作。它将慢速规划器产出的动作程序参数化成可复用的低层函数，由模型将多个函数及参数组织为有序动作队列。这样，一次慢模型调用可以安排接近、抓取、抬升等多个运动阶段。

队列执行由两层反馈约束。低层本体反馈在每个控制周期检查到位、空抓、滑落和停滞，及时推进至下一个动作或触发停止。轻量视觉 Spotter 在执行过程中检查目标错误、释放失败等无法仅从编码器判断的问题，必要时中断剩余队列并唤醒慢规划器。

[![FlashRUA 的慢规划器将动作原语排成队列，由机器人本体反馈和快速视觉 Spotter 处理推进与中断，并支持本地队列学习](/blog/assets/robot-use-agents/flash-rua-method.webp)](/blog/assets/robot-use-agents/flash-rua-method.webp)

*图 15. FlashRUA 的慢规划器、动作库、可抢占队列与两层执行监测，机器人可以在不重复唤醒慢模型的情况下逐步完成队列。图源：[FlashRUA Figure 1（裁剪）](https://arxiv.org/pdf/2612.13580v4#page=2)，Yao.*

作者还在模拟汉诺塔中用仿真特权状态构造带有空间推理和队列的教师轨迹，对本地 7B 规划器做 SFT。之后用 Preemption-Aware Policy GRPO 进行在线 RL，将任务成功、规划次数和执行步数纳入优化目标。当队列被中途抢占时，区分已经执行的动作、触发中断的动作与后续尚未执行的动作，屏蔽尚未执行部分的训练信号。

### 3.11 LiveRUA：将持续视觉监测和异步中断接到冻结的规划器上

LiveRUA [11] 专门处理机械臂运动期间的外部变化，例如目标被人移动，或接收到“改抓另一个物体”的新指令。它给冻结的 RUA 规划器增加一个以 2 Hz 异步运行的 8B 视觉语言监视器，用近期图像、运动进度、末端位姿和夹爪状态以及人类指令来判断是否继续、答复人类或中断当前动作。

[![LiveRUA 在机器人运动期间持续监测最新图像和语音，发现变化就抢占当前动作，软制动并保留变量后重新规划](/blog/assets/robot-use-agents/live-rua-method.webp)](/blog/assets/robot-use-agents/live-rua-method.webp)

*图 16. LiveRUA 将连续多模态监测、快速停止和保留程序状态的重规划接入冻结的机器人 Agent。图源：[LiveRUA Figure 2（裁剪）](https://arxiv.org/pdf/2612.34811v1#page=4)，Zhu et al.*

监视器基于 JoyAI-VL-Interaction，仅训练语言主干中的 LoRA 参数，约占模型参数总量的 0.99%。其训练数据是从 32 个 LIBERO 任务生成的 1,883 个带有目标移动、指令变更与正常执行等情形的视频片段。运动状态信息帮助监视器区分机械臂自己移动造成的视觉变化与真正需要重新规划的环境扰动。

检测到第一个抢占信号时，20–30 Hz 的控制器清除剩余航点、保持夹爪状态并减速停稳，获取最新图像后交回规划器，同时保留 Python 变量。人的普通询问可以由监视器在运动过程中答复，重新规划只在发生需要中断的事件时触发。

## 4. Experiments：成功率、泛化、训练成本和实时性分别说明什么？

机器人任务成功率（SR）表示评估轨迹中满足任务目标的比例。标准 LIBERO 包含 Spatial、Object、Goal 和 Long 四组总共 40 个单臂任务，LIBERO-PRO 改变目标、物体位置、指令或外观，LIBERO-Plus 进一步改变视角、光照、背景、噪声、机器人初始姿态等条件。RoboDojo 和 RoboTwin 2.0 更侧重双臂任务，RoboLab-120 是另一套含更多任务场景的操作基准。各论文在训练、评估的初始状态、工具和硬件预算上存在差异，因此下文保留各项结果的具体协议。

### 4.1 PEAR：纯仿真 RL 的技能学习与跨本体迁移

PEAR 在标准 LIBERO 的 2,000 个评估 episode 中，将 Qwen3.8-27B 的任务成功率从 1.6% 提升至 74.4%（225 次 RL 更新）。其中最能说明任务课程作用的是 LIBERO-Long。在完成前 148 次 RL 更新、尚未在 Long 上训练时，模型在 Long 上的成功率已从基础模型的 0.4% 提升至 39.0%。纳入 Long 后，最终达到 53.2%。已有技能的迁移为难任务创造了足够的成功轨迹，使稀疏奖励 RL 能够继续进行。

在 LIBERO-PRO 的新目标测试中，熟悉的场景被赋予不同操作指令，PEAR 的成功率达到 57.4%，而示范微调的 $\pi_{0.5}$ 为 0.75%。标准 LIBERO 上后者达到 96.9%。这种差异反映了在当前操作目标变化时，VLM 根据指令和观察重新规划的能力。

| 跨机器人测试 | 基础模型 | 仅 LIBERO RL | 继续 RoboDojo RL 后 |
| --- | ---: | ---: | ---: |
| RoboDojo General Pickup | 10.7% | 39.9% | 71.2% |
| RoboDojo Align Blocks | 13.0% | 17.0% | 78.8% |
| 真实双臂 YAM，两类任务共 30 次 | 0/30 | 7/30 | 18/30 |

真机实验中的最终模型在 LIBERO 后又接受了 115 次 RoboDojo RL 更新，RoboDojo 仿真与真实 YAM 的本体不同。跨本体的真实任务与这两项仿真任务具有对应关系。无需真机训练数据即可获得上述结果，为仿真 RL 迁移到物理机器人的可行性提供了证据。样本规模仍集中于两类真机任务。

PEAR 原论文附录记录两套仿真训练总消耗约 50,000 H100-equivalent GPU-hours，并估计优化后的系统约需 30,000。后续论文在讨论 LIBERO 单独训练的成本时采用约 33,000 H100-equivalent GPU-hours 的估计值。测试时将推理强度从训练所用的 xhigh 降至 low，LIBERO 成功率从 74.4% 降到 21.9%。这说明模型获得的机器人能力仍依赖大量在线推理，直接压缩推理预算会损伤成功率。

### 4.2 Fast-RUA：工具和简洁 SFT 都影响跨场景成功率

**训练效率。** Fast-RUA v3 在 LIBERO 上报告 30 次 RL 更新后训练曲线达到 88.76%，约使用 10 小时、650 GPU-hours。比较的 PEAR 约需两万 GPU-hours 是 Fast-RUA Figure 5 使用的估计口径，约 30 倍的差距专指 RL 阶段。图中的 80.6% 是 PEAR 论文中 GPT-6 Astra 在最大推理强度下的评估参考值，所以 88.76% 应读作训练表现。直接将 harness 装入基础模型，LIBERO 第零次 RL 的成功率已经从 PEAR 报告的约 1.6% 提高到约 20%。

[![Fast-RUA 在 RoboLab-120 的阶段性成功率，以及在同一感知和控制 harness 下与基础模型比较的五类真机任务结果](/blog/assets/robot-use-agents/fast-rua-evidence.webp)](/blog/assets/robot-use-agents/fast-rua-evidence.webp)

*图 17. 上图为未见 RoboLab-120 的后训练阶段结果，下图为真实 Franka 上五类任务各 10 次实验的效果。根据 [Fast-RUA v3 Figure 4 与 Table 2](https://arxiv.org/pdf/2612.06021v3) 的数字绘制。*

在未用于该模型 SFT 和 RL 的 RoboLab-120 上，带 harness 的基础模型成功率为 20.0%，SFT 后变为 42.1%，LIBERO RL 后达到 50.8%。SFT 与 RL 检查点在同样的 120 个任务、每任务 2 个 seeds、默认布局和工具配置下评估。Fast-RUA 还报告跳过 SFT 直接 RL 的变体最终在 RoboLab 达到 45.0%，支持短轨迹监督对学习效率及迁移能力的作用。

**真机测试。** 论文另为 Franka 部署使用了 RoboLab 中与真实 DROID 配置相似的额外仿真 SFT 轨迹。五类未见真机任务中，基础模型使用相同 harness 完成 9/50，Fast-RUA 完成 35/50（70%）。抽屉按颜色收纳从 0% 提升到 50%，试管分类从 30% 提升到 80%。论文还定性展示了约 3.5 分钟完成汉诺塔和白板手写算式答案的过程。

通用能力方面，Fast-RUA 论文 §4.2 说明 VQA 比较使用单独的联合 SFT 检查点，虽然 Table 1 的图表说明写了 SFT+RL。MMMU 从 80.70% 到 80.78%，RealWorldQA 从 84.10% 到 81.83%，ERQA 从 68.50% 到 64.25%。这些数值说明联合训练后保留了相当一部分通用能力，同时物理相关视觉问答仍有下降。

Fast-RUA 的亚秒级结果测量的是提交当前观察到收到完整工具调用的时间，之后还需执行测量和机械臂运动。直接给 RL 增加 CoT 长度惩罚的变体需要更多更新才能收敛，说明短推理 SFT 的收益还来自模型学会了较高效的工具调用方式。依赖测量工具的接口仍会受到深度噪声、遮挡、反光或相机标定偏差的影响。

### 4.3 Native-RUA：三维锚定、事件驱动执行和记忆的作用

| 评测 | Native-RUA-9B 成功率 | 实验协议 |
| --- | ---: | --- |
| RoboDojo | 51.3% | 42 个双臂任务、6,300 episodes（3 seeds），独立训练布局 |
| RoboTwin 2.0 Clean | 70.8% | 50 个任务，5,000 个 held-out episodes |
| RoboTwin 2.0 Randomized | 55.6% | 仅用 clean 场景后训练，再测试 5,000 个随机化 episodes |
| LIBERO | 95.8% | 40 个任务、2,000 episodes |
| LIBERO-PRO | 74.2% | 7,900 episodes，四类变化的等权平均 |
| LIBERO-Plus | 83.3% | 10,030 episodes |

依据论文 Tables 2–4，Native-RUA 在 RoboDojo 上的精密操作成功率为 66.5%，超过 Era0 的 36.1%，但 Memory 项仍低于使用连续视频信息的 Logic-S0.5（56.6% vs. 67.0%）。RoboTwin 2.0 的 clean / randomized 平均为 63.2%，Randomized 相比同样只在 clean 上训练的 $\pi_{0.5}$（46.0%）高 9.6 个百分点。

LIBERO 三个基准的非加权平均为 84.4%，论文所列 PEAR 为 66.2%，$\pi_{0.5}$ 为 78.6%。Native-RUA 只使用标准 LIBERO 资产进行该阶段的训练，并在教师探索和 RL 中使用自行生成的扰动，官方 LIBERO-PRO 和 LIBERO-Plus 评估集保持独立。三种仿真任务的数字来自分别 post-train 的检查点，共用 CPT 和控制接口。

更能说明设计机制的是原论文 §4.4 的配对消融，使用共 996 个计分 episode 的 LIBERO 系列子集（与主结果的全量评估不同）。

| 消融条件 | 结果 | 观察 |
| --- | --- | --- |
| 单视角平面投影，去掉双视角三角测量 | 三基准平均 83.9% → 41.5% | 高度变化等三维因素会破坏平面假设 |
| SFT 采用绝对工作空间坐标 / 采用物体相对坐标 | LIBERO-Long 38.0% / 74.0% | 物体重新定位后，局部操作路径更易复用 |
| 抓取闭合后停止重新观察 | LIBERO-Long 93.0% → 66.0% | 单阶段任务对重新规划的需求更小 |
| 跨轮清除 Python 变量 | LIBERO-Long 93.0% → 32.0% | 遮挡目标的坐标需要跨轮保留 |
| 禁用上下文投影 | LIBERO-Long 93.0% → 70.0% | 过时观察也会干扰后续决策 |
| 从 SFT 使用无优势保护的 episode GRPO / 使用 guarded RL | LIBERO-Long 14.0% / 93.0% | 后期失败的整段负反馈可能伤害有效的定位行为 |

最后一项比较同时涉及早期轮次优势保护与训练锚定等设置。原论文的受控消融中，在线 RL 之前的 SFT 在 LIBERO-Long 为 74.0%，三基准平均为 75.2%，采用 guarded RL 后平均达到 83.9%。它支持设计的整体效果，对单个因素的贡献还需要进一步分离。

[![Native-RUA 在纯 RGB 双臂机器人上完成画猫、覆盖并按记忆顺序揭开方块、双臂为笔盖帽和井字棋的定性展示](/blog/assets/robot-use-agents/native-hardware.webp)](/blog/assets/robot-use-agents/native-hardware.webp)

*图 18. Native-RUA 在天机 Marvin M6 的四项双臂定性演示。图源：[Native-RUA Figure 4（裁剪）](https://arxiv.org/pdf/2612.28879v1#page=17)，Wang et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。*

在真实的 14-DoF 天机 Marvin M6 机器人上，Native-RUA 展示了检测笔尖接触纸面后绘制 28 个笔划、记忆被遮挡的方块颜色顺序、双臂空中对齐并盖上笔帽，以及与人进行井字棋。实验使用经过标定的顶部与左右腕部 RGB 相机，并提供力矩检测等反馈。这些是真实硬件上事件驱动执行的定性证据，论文目前未给出覆盖多任务、多次试验的真机成功率。

Native-RUA Figure 3 在单张 RTX 5090 上使用投机解码和 FP4/FP8 混合量化，获得约 0.75 s/call。在 345 条所有部署配置均成功的 LIBERO episode 中，单流 BF16 推理平均用时 19.9 秒，仿真执行用时 9.6 秒。采用上述加速后，VLM 时间降至 3.1 秒，整个 episode 为 12.9 秒。量化速度与准确率的对比在另一个 1,200-episode 测试上完成，混合 FP4/FP8 的成功率为 92.8%，单流未优化 BF16 为 94.6%。这些结果说明子目标接口与推理系统优化可能共同降低执行时间，量化也有小幅准确率代价。

### 4.4 CaPtain：物理信用分配可以改善长程工具调用

CaPtain 从 Qwen3.5-4B 开始，在彼此隔离的训练与评估初态上进行实验。论文最终模型的 SFT 与 RL 分别使用约 120 和 1,300 H100 GPU-hours。标准 LIBERO 使用 240 个 held-out episodes，其中基础模型的成功率为 0%。

| 评测 | SFT | SFT + RL |
| --- | ---: | ---: |
| LIBERO，任务目标满足（Host） | 55.4% | 73.8% |
| LIBERO，同时要求正确宣告完成（Strict） | 52.1% | 67.5% |
| LIBERO-PRO，三组任务（Host） | 59.5% | 78.5% |
| LIBERO-PRO，四组任务（Host） | 49.2% | 68.6% |
| LIBERO-Plus，700 个采样场景（Host） | 48.6% | 66.1% |

原论文 Table 3 的 RL 消融使用相同 SFT 起点与 128 轮训练预算。完整方法的 Host 成功率为 72.5%，去掉 critic 的逐请求信用后降至 65.4%。同时去掉 critic、提前停止和子目标奖励的 GRPO 变体为 49.6%，低于 SFT 起点的 55.4%。这些实验支持在低层工具调用上引入物理状态作为训练信号，尤其可以防止后续失败过度惩罚之前有用的感知或操作。

RL 后平均每个 episode 的请求次数从 39.1 降至 32.6，错误宣告完成的次数比例从 7.1% 降至 2.1%。推理时模型仍依赖 RGB-D、分割和指点工具获得感知信息，critic 的收益体现为 Agent 更好地使用这套工具和执行反馈。

### 4.5 PEAR-Go：短任务冷启动和推理额度能否同时省训练与推理成本？

PEAR-Go 在训练的第一步，原子任务产生的有效 rollout 比例为 40%，直接搜索完整任务时为 12%。开始训练完整任务时，原子任务训练后的成功率已为 32.5%，并在 15 次更新后达到 63.9%。示范通过改变探索起始状态和奖励反馈的距离，缓解了基础模型很难走到后续操作阶段的问题。

| 评测 | PEAR（同论文复测） | PEAR-Go |
| --- | ---: | ---: |
| LIBERO，2,000 episodes | 73.4% | 76.5% |
| LIBERO-PRO，8,000 episodes | 61.8% | 63.3% |
| LIBERO-Plus，10,030 episodes | 60.7% | 64.8% |
| RoboLab-120，1,200 episodes | 20.4% | 26.8% |

训练消耗约 3,000 B200 GPU-hours，PEAR 的对照估计约为 33,000 H100 GPU-hours，两者的训练硬件不同。在 LIBERO 中，平均单个 episode 的生成 token 从复测 PEAR 的 58.8k 降至 13.0k（减少约 78%）。进一步启用 ACD，PEAR-Go 的平均输入上下文由每轮 18.5k 缩至 10.8k，成功率从 76.5% 小幅下降至 76.2%。短思考与子任务感知的上下文压缩都对计算开销有直接影响。

按单张 B200 实测每个 token 的生成时间估算，PEAR-Go 在 LIBERO 每次动作需要约 6.3 秒，PEAR 约 37.6 秒。该时间只包含生成阶段。PEAR-Go 仍需要可验证的原子任务、合法的中间起始状态，以及基础模型在部分原子任务上的成功探索。论文没有验证这种效率收益能否迁移到实时真机操作。

### 4.6 Phycoder：从零示范 RL 提高训练效率与动作连续性

Phycoder 在与训练初态隔离的 LIBERO 评估上，将基础模型成功率从 8.1% 提高至 75.0%，使用约 3,100 H100-equivalent GPU-hours。相比论文引用的 PEAR（74.4%，约 33,000 H100-equivalent GPU-hours），两者的基础模型相同，动作接口、训练调度和后训练策略有所不同。

| 指标 | PEAR | Phycoder |
| --- | ---: | ---: |
| LIBERO 平均成功率 | 74.4% | 75.0% |
| LIBERO-Long | 53.2% | 47.5% |
| LIBERO-PRO | 62.1% | 62.4% |
| LIBERO-Plus | 62.2% | 72.5% |
| 成功轨迹平均决策轮数 | 19.7 | 2.89 |

论文的轨迹审计发现，79.6% 的失败 LIBERO-Long 轨迹在第一轮已经完成有效抓取。这为 SPARK 对分叉后的失败尾段进行遮蔽提供了动机。生成 token 中推理占 86.6%，动作只占较小的比例，50/50 的梯度平衡增加了动作坐标的训练贡献。短而连贯的运动段也让模型以更少轮次完成成功轨迹。

Phycoder 的决策轮数约为 PEAR 的七分之一，它的端到端耗时仍取决于各轮思考长度与物理运动时间。虽然模型在 LIBERO-Plus 的初态扰动等测试中有明显提升，其 LIBERO-Long 的表现仍低于 PEAR，说明长程组合与恢复能力还有提升空间。现有主要证据来自单臂仿真任务。

### 4.7 TurboRUA：四十亿参数的工具自由 Agent 可以达到什么水平？

TurboRUA 的 SFT 和 RL 分别使用 64 与 280 A100 GPU-hours，模型训练共计 344 A100 GPU-hours，此外需要 PEAR 教师和其他专家策略的数据采集。标准 LIBERO 2,000 个 episode 上的成功率从 SFT 后的 72.3% 提升至 RL 后的 74.7%，与 27B PEAR 的 74.4% 接近。LIBERO-Plus 的 280-episode 子集上，成功率从 66.4% 提升至 68.9%。

论文 Table 2 在相同 LIBERO-Plus 子集上测试工具自由与工具增强的 4B RUA，对比呈现出不同的能力边界。

| 扰动维度 | TurboRUA（RL） | CaPtain-4B | Fast-RUA-4B（SFT） |
| --- | ---: | ---: | ---: |
| 相机视角 | 75.0% | 57.5% | 57.5% |
| 机器人初始姿态 | 37.5% | 70.0% | 70.0% |
| 感知噪声 | 70.0% | 42.5% | 47.5% |

这些差异提示机器人初态变化时，能够计算精确三维目标的工具有助于规划从新姿态出发的运动。而在部分视觉扰动中，模型内部的语义判断与纠错可以减少上游识别错误通过工具调用传播的风险。这个对比也有助于理解 Native-RUA 为什么希望同时保留内部语义感知和外部确定性几何计算。

论文另外在单张 RTX 5090 上使用相同的混合精度设置测试闭环决策时间，TurboRUA-RL 的平均每动作时延为 8.62 秒，PEAR 为 31.02 秒，约提速 3.6 倍。即使模型缩小并优化推理行为，逐动作自回归仍需数秒，论文尚无真机评估和高频反应式控制的验证。

### 4.8 Datum：仿真合成监督能够学到基础技能，RL 可以提升多少？

作者首先对 Qwen3.5-4B 尝试 PEAR 式在线 RL，1,952 次 rollout 仅获得 4 次成功，难以完成有效的策略更新。使用脚本合成示范的 Datum-4B-SFT 在标准 LIBERO 2,000 个 episode 上达到 74.3%，继续进行 40 次 RL 更新后上升至 80.6%。SFT 与 replay 生成共使用 37.5 H100-equivalent GPU-hours，加入 RL 后累计 130.1 H100-equivalent GPU-hours。脚本数据生成另花费约 415 CPU core-hours。相较于 PEAR 的 LIBERO 训练成本估计，这一结果显示有足够覆盖的合成监督可以显著减少冷启动时的探索消耗。

Datum 的标准 LIBERO 主结果使用与 RL 初态池重叠的官方初始状态。论文另外每任务留出 20 个初始状态（共 800），在该严格 held-out 条件下，20 次 RL 更新后成功率从 74.4% 提升至 80.3%，表明收益也能延伸到熟悉任务的未见布局。

**技能缺失实验。** 作者删除 SFT 中所有 5,157 个转动炉灶旋钮的示范样本，再允许两个模型对全部 40 个任务进行 20 次在线 RL 更新。有旋钮示范的模型在单项任务的 held-out 试验中从 8/20 提高到 16/20。缺失该技能示范的模型在 RL 前后都是 0/20，而两者在其余 38 项任务上的 RL 后结果接近。这说明在这次实验预算内，已有技能的可靠执行和新技能冷启动是两个不同的学习问题。

在跨本体的真机 pick-and-place 测试中，从模拟 Franka 直接部署到不同设计的真实机械臂，Datum-SFT 和 SFT+RL 都完成 15/20，基础模型为 0/20。任务若要求自行从多个物体和容器中找出唯一匹配颜色的组合，SFT+RL 只有 4/10 成功。任务相关脚本能够低成本提供基础物理技能，但面对更丰富的物体交互，仍需要扩大技能、指令和错误恢复状态的训练覆盖。

### 4.9 Unified-RUA：按需推理能否兼顾操作准确性与动作块时延？

Unified-RUA-4B 在标准 LIBERO 的 2,000 个仿真 episode 上达到 95.4% 成功率。单张 RTX PRO 6000 的单流测试中，平均每个动作块的生成耗时为 204.2 ms，已包含推理和子目标工具更新。88.3% 的动作块进入快速模式，其生成中位时延约 95.0 ms，低于每块 0.4 秒的连续轨迹时间预算。

在 40 个故意注入过期子目标的仿真试验中，开启按需推理恢复 38/40，关闭推理路由后为 0/40。这说明在存在显式计划状态错误时，模型能利用新图像撤销过期计划，而单纯持续生成动作块难以覆盖这类情况。

另外，实时仿真中的 20 个利用外部传感器读数决定目标的试验，Unified-RUA 在 15 秒端到端预算内完成 85.0%。七个未见桌面场景中的 42 个对话加抓放试验，在相同预算内成功率为 85.7%。论文主要在仿真环境中评估这种语言与动作联合生成接口。其实际部署还需要测量传感器刷新、物理执行、频繁调用工具以及异常干预情况下的时延分布。

### 4.10 FlashRUA：动作队列能否减少慢规划器的唤醒次数？

FlashRUA 在模拟的三盘汉诺塔中将慢规划器唤醒次数由 82 次减到 5 次，报告仿真调度耗时缩短 5.6 倍。单动作规划频繁等待模型，整队列执行又容易让早期误差积累，加入本体反馈和视觉检查后可以同时减少调用次数并在异常时截断计划。

论文 v4 的 LIBERO-PRO 测试使用 80 个任务，每任务一个固定的 held-out 初态，在 220–520 步的控制预算下，使用 Kimi-K3.1 和共享 SAM 3 的单次尝试成功率为 65.0%，同机 Fast-RUA 为 37.5%。去掉外部视觉模型、保留 RGB-D 后，FlashRUA 为 57.5%。最多允许三次尝试时达到 80.0%，这一结果对应更大的重试预算。

本地规划器实验中，RoboBrain2.0-7B 基础模型在 84 个独立随机化汉诺塔布局上为 0%，SFT 后为 64.3%，经过 60 步 PAP-GRPO 后达到 83.3%。这支持对队列级决策专门后训练的作用，也说明较长序列的规划能力本身值得学习。论文的时间结果采用在部分检查点暂停物理仿真的时钟模型，实际物理机器人上的感知刷新、通信与制动延迟仍有待测量。

### 4.11 LiveRUA：运动中目标变化时，快速中断能否带来有效的重规划？

LiveRUA 采用冻结的 Fast-RUA-27B-RL 作为慢规划器，在 40 个 LIBERO-Live 任务的三 seed 仿真测试中，对目标移动和切换三维目标分别达到 54.2% 和 55.8% 的任务成功率。只提供二元停止信号并转发对话的基线分别为 37.5% 和 38.3%。除及时中断外，传递当前执行阶段和新目标的信息有助于原规划器重新生成可行计划。

在三个真实单臂任务各 30 次的中断试验中，LiveRUA 成功触发 90/90 次，0/90 次错误停止。两项涉及持物或倒液的任务共 60 次，在中断减速时均未发生掉落或泼洒。真实中断后的完整静止时间可以分解为

$$
T_{\mathrm{stop}}=T_{\mathrm{poll}}+T_{\mathrm{trigger}}+T_{\mathrm{settle}}.
$$

有时延记录的语音停机和倒咖啡实例分别在 156.8 ms 和 229 ms 触发，之后还需约 200 ms 软制动。如果视觉扰动刚好发生在两次 2 Hz 轮询之间，轮询等待也可能接近 500 ms。90 次的统计指标是中断成功，完整重规划任务成功率需要另行评估。慢速物体漂移的低召回还反映出持续监视的感知能力会限制整个 RUA 的实时反应性能。

## 5. Conclusion

Robot-Use Agent 的研究已经从开放权重模型能否学会直接控制机械臂，发展到如何为模型设计适合物理问题的动作接口和训练信号。PEAR 证明了从仿真任务奖励中获得机器人使用能力的可行性，Fast-RUA 说明三维工具和简短专家决策可以大幅减少后训练与部署时间，Native-RUA 则提供了一个重要的空间和时间分解方式，将二维语义定位、解析三维几何、物体相对运动与接触触发的决策结合起来。

从学习新能力的角度看，Datum 与 TurboRUA 表明 SFT 可以解决稀疏奖励下的技能冷启动，PEAR-Go 通过短子任务降低探索门槛，CaPtain、Phycoder 和 Native-RUA 探索如何更准确地给已执行的操作分配贡献。随着单轮动作输出扩大为多步子目标，执行反馈的时机、物体锚点的有效期以及可持续更新的记忆，也将成为训练对象和系统设计的关键部分。

现有成果最充分覆盖的是桌面抓放、工具使用、准静态操作与装配任务。机器人在动态接触、柔性物体、需要高速力反馈的任务中仍存在挑战。Native-RUA 的已发布实验依赖相机标定和按基准单独后训练。Fast-RUA 的工具接口依赖可用的准确几何测量。Unified-RUA 与异步监视的方向为更连续的控制提供了证据，但真实环境中的长期自主学习和跨本体通用性仍需要更大规模的物理验证。未来评价一个通用 RUA，可以同时观察新目标和新布局下的成功率、失败后恢复、总决策次数、端到端执行耗时，以及在运动过程中响应意外事件的能力。

## References

1. Jiaming Tang et al. [Training Reasoning Models in Simulation to Natively Use Real Robots](https://arxiv.org/abs/2611.18562v2), arXiv:2611.18562v2, 2026-11-20.
2. Yanjiang Guo et al. [Fast-RUA: Post-Training a Real-Time Robot-Use Agent](https://arxiv.org/abs/2612.06021v3), arXiv:2612.06021v3, 2026-12-09.
3. Zidong Wang et al. [Native-RUA: Learning to Use Robots Beyond Action Policies](https://arxiv.org/abs/2612.28879v1), arXiv:2612.28879v1, 2026-12-17.
4. Yijia Fan et al. [CaPtain: Post-Training Open Robot-Use Agents with a Physics Critic](https://arxiv.org/abs/2610.40799v3), arXiv:2610.40799v3, 2026-12-17.
5. Zigeng Chen et al. [PEAR-Go: Learning to Use Robots Efficiently](https://arxiv.org/abs/2612.29072v1), arXiv:2612.29072v1, 2026-12-17.
6. Xvyuan Liu et al. [Phycoder: Physical Coding Model via Efficient Reinforcement Learning for Generalizable and Native Robot-Use](https://arxiv.org/abs/2612.15470v1), arXiv:2612.15470v1, 2026-12-09.
7. Dengming Zhang et al. [Think Faster, Act Better: Scaling Down Tool-Free Robot-Use Agents](https://arxiv.org/abs/2612.21840v1), arXiv:2612.21840v1, 2026-12-14.
8. Chubin Zhang et al. [Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents](https://arxiv.org/abs/2612.35146v1), arXiv:2612.35146v1, 2026-12-21.
9. Dijia Zhan et al. [Unified-RUA: Unifying Multimodal Reasoning and Continuous Trajectory Generation in a Robot-Use Agent](https://arxiv.org/abs/2612.16356v2), arXiv:2612.16356v2, 2026-12-17.
10. Lin Yao. [FlashRUA: Slow-Early, Fast-Late Robot-Use Agents via Amortized Action Queues, Quick Preemption, and Queue-Level RL](https://arxiv.org/abs/2612.13580v4), arXiv:2612.13580v4, 2026-12-14.
11. Yixiang Zhu et al. [LiveRUA: Towards Real-Time, Physically Interactive Robot-Use Agents](https://arxiv.org/abs/2612.34811v1), arXiv:2612.34811v1, 2026-12-21.
