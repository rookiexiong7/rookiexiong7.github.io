---
title: "SIM：让 Agent 换模型、换任务后继续利用优化经验"
date: "2026-11-22"
paperDate: "2026-11-13"
category: papers
summary: "执行框架能带到新环境，但代码往往没有留下为什么修改、预期修复什么，以及实际是否有效。Self-Improvement Memory 将这些证据按问题组织，供提出与筛选 harness 修改的优化器持续读取。论文在跨数据、跨模型和十组配对代码实验中检验收益，并展示了负迁移、一次失败配对及计算成本的边界。"
tags: ["Agents & Self-Improvement"]
keywords: ["Self-Improvement Memory", "SIM", "Continual Recursive Self-Improvement", "CRSI", "Harness Optimization", "Optimizer Memory", "Terminal-Bench", "Cross-Model Transfer"]
draft: false
featured: false
paper: https://arxiv.org/abs/2611.18856v1
cover: /blog/assets/self-improvement-memory/overview.webp
---

**作者：** Xin Yu、Fei Xia、Jiaqi Pan、Youbao Tang、Chengzhi Liu、Adams Yu、Sicong Jiang、Yanfei Chen、Lingzhou Xue、Ting Yu  
**单位：** Google Cloud AI、Google DeepMind、Google Cloud AI Research、The Pennsylvania State University

## 1. Motivation：框架可以继承，修改的理由却容易丢失

一个 Agent 的表现不仅由模型决定，还取决于围绕它组织上下文、工具与执行流程的 harness。自动优化可以反复观察失败、提出代码修改、测试并保留有效版本，逐渐改善任务表现。可是模型更新或任务分布变化之后，原来有效的修改不一定继续适用。

继承代码只回答了“现在怎么运行”，未必回答“为什么加这条检查”。一个完成验证机制可能是为了防止提前结束，也可能包含某个旧环境专用的条件。新优化器若不知道它的目的、预测和实测结果，就可能删除仍然有用的部分，或者重复已经失败的方案。

论文研究 Continual Recursive Self-Improvement（CRSI）：在可兼容的执行接口下，换数据或换任务模型后，从已经演化的 harness 继续优化。Self-Improvement Memory（SIM）保存的是这段**优化过程的经验**，供修改框架的优化器使用；执行任务的 policy model 权重保持冻结。

[![SIM 供候选修改提出者与筛选者读取，选中修改的结果再回写记忆](/blog/assets/self-improvement-memory/overview.webp)](/blog/assets/self-improvement-memory/overview.webp)

*图 1. SIM 位于 harness 优化的外层循环，held-out 评测不进入修改与记忆更新。图源：[原论文 Figure 2](https://arxiv.org/pdf/2611.18856v1#page=4)。*

## 2. Insight：经验的可迁移部分，是问题、方案和证据的关系

### 2.1 保留目的，重新判断实现

“必须检查完成”可以跨任务延续，但怎样检查会变化。例如，执行命令成功不意味着产物正确；找到可行解也不意味着找到最优解。记录一个机制要解决的问题，可以帮助优化器保留要求、修改实现，而不是整段复制或整段推翻。

论文中，Opus 演化的 workspace harness 在 Gemini 上起点只有 68.41，低于 Gemini 使用初始框架的 73.89。源环境的成功因此不能保证更好的目标起点，持续优化需要判断继承机制与新模型如何交互。

### 2.2 预测与实测都要留下

一条修改理由可能很有说服力，却没有修复它声称要修复的任务。SIM 将预测写在评估之前，再保存实际结果，使后续优化能够看到两者是否一致。这样保留的是可检查的尝试历史，而不是只有成功结论的规则集。

这里的 root cause 是优化器提出的诊断假设，不是经严格因果实验确认的根因。保留诊断与证据有助于后续判断，但不会自动保证归因正确。

## 3. Method：在提出、筛选与续接中使用同一份记忆

### 3.1 执行任务与优化框架是两个角色

记任务模型为 $M$、可执行框架为 $H_t$。每轮 evaluator 在 evolve set 上运行任务，返回成绩、轨迹和错误 $F_t$；proposer 利用当前代码与历史 $D_t$ 提出候选集合 $C_t$；selector 先筛选，再对实际执行过的候选进行选择。若没有候选被接受，保留原框架。

加入记忆 $\mathcal M_t$ 后：

$$
C_t=P(H_t,F_t,D_t;\mathcal M_t),\qquad
H_{t+1}=S(H_t,F_t,C_t,F_t^C;\mathcal M_t).
$$

$F_t^C$ 是候选的评测反馈。proposer 和 selector 是基于语言模型的框架工程角色，$M$ 则负责实际完成任务。该方法通过代码与上下文改变系统行为，不更新任务模型权重。

### 3.2 一个问题下面保存多次尝试

每条 SIM 记录按重复出现的 harness 问题组织：

$$
m_i=\left(c_i,[(a_{ij},o_{ij},p_{ij})]_j\right).
$$

$c_i$ 是问题诊断，$a_{ij}$ 保存修改与理由，$o_{ij}$ 保存预测和观察到的任务结果，$p_{ij}$ 保存领域、基准、policy 与轮次。新提案引用已有问题或提出新问题；相同问题上的后续尝试追加到原记录，保留早期历史。

当前实现每轮把**完整 SIM** 放进 proposer 的系统提示，selector 也读取同一份记录，不进行检索或截断。只有最终选中的候选进入 SIM；即使它造成回退或未修复预测任务，也保留实测结果。没有修改被接受时，SIM 不更新。

因此，SIM 并非保存所有失败候选的完整档案，普通代码、日志与 diff 历史仍由 $D_t$ 承担。论文也没有实现“同类修改以后禁止采用”的硬规则；记忆帮助模型判断，决定仍由优化器作出。

### 3.3 换数据和换模型分别控制变量

源优化输出最终框架 $H_S$ 与记忆 $\mathcal M_S$。跨数据 CRSI 固定任务模型、更换基准；跨模型 CRSI 固定基准与划分、更换任务模型。两者都要求源框架仍能通过目标环境的执行接口运行。

| 条件 | 目标优化起点 | 可用源记忆 |
| --- | --- | --- |
| Cold Start | 初始框架 $H_0$ | 无 |
| Harness Transfer | 源演化框架 $H_S$ | 无 SIM |
| Problem-Only Memory | 同一个 $H_S$ | 只有问题诊断 |
| Full SIM | 同一个 $H_S$ | 完整修改、理由、预测、实测与上下文 |

三个继承条件使用相同目标任务、模型、轮数与候选预算；其记忆条件在目标阶段继续保持。无 SIM 条件仍保存普通的目标运行历史，不能解释为每轮完全失忆。完整 SIM 同时包含继承源记忆和继续追加目标记忆，主比较检验的是这一整套流程。

### 3.4 反馈边界与预算

四个领域是代码、文本分类、workspace 和工程设计。主实验的任务模型为 Gemini 3.8 Flash，跨模型来源为 Claude Opus 5.5；主要 proposer 与 selector 也使用 Gemini 3.8 Flash。每个源和目标阶段均有十轮优化，每轮提出五个候选，筛选拒绝的候选不执行。

任务大致一半用于 evolve、一半用于 held-out，划分不分层。每项任务评测五次，所有 rollout 都计入得分。只有 evolve 反馈能用于提案、选择、更新记忆和决定停止；held-out 只评估保留框架。

十轮、五候选相同，并不意味着 token 数、实际执行候选数和总耗时相同。完整记忆增加上下文，而且当前没有检索、截断或长期压缩机制，扩展到更长优化过程的成本尚需评测。

## 4. Experiments：同一起点的续接对照最有解释力

### 4.1 跨数据：完整记录比只保留代码更有效

跨数据实验包括 TB2.1→TB4、三数据集→八数据集文本分类、Harvey LAB→三个 workspace 基准，以及 EngDesign→Frontier-Eng。代码和分类各使用两种初始框架，共六个设置。下表是 held-out 目标成绩，均为各领域自己的百分制口径。

| 设置 | 继承起点 | 仅框架续接 | 仅问题记忆 | Full SIM |
| --- | ---: | ---: | ---: | ---: |
| 代码，AHE | 18.18 | 20.61 | 18.79 | **24.85** |
| 代码，Terminus-2 | 19.39 | 19.39 | 20.61 | **21.82** |
| 分类，NoMemory | 71.40 | 71.00 | 73.40 | **73.60** |
| 分类，FewShotAll | 72.92 | 74.12 | 75.52 | **77.92** |
| Workspace，ReAct | 74.93 | 85.07 | 85.54 | **87.89** |
| 工程，ReAct | 39.13 | 42.61 | 42.61 | **46.96** |

SIM 相对仅框架续接高 2.43–4.35 分，问题记忆却有正有负。FewShotAll 的继承起点低于初始框架的 75.72，只有框架续接的终点也低于 Cold Start 的 75.92；完整 SIM 达到 77.92，展示了负迁移之后修订继承机制的价值。

这些结果主要来自每条件一次完整优化。每任务五次采样可以估计执行表现，不能代替独立优化运行的方差；六个终点领先不等于六个统计显著结论。

### 4.2 跨模型：原框架会退化，记忆帮助重新适配

Opus→Gemini 的四领域实验固定目标基准和划分。四个 Opus 演化框架在 Gemini 上的起点都低于 Gemini 的初始框架；完整 SIM 最终领先仅框架续接 3.60–11.33 分。

Workspace 的差异最大：两种续接都从 68.41 出发，仅框架到 73.42，完整 SIM 到 84.75。该结果支持继承优化证据的作用，但仍是一次运行的描述性比较，不能当成所有模型切换的预期增益。

跨 Gemini 代际的链式实验也没有单调保证：TB2.1 上 CRSI 在 3.5 Flash 和 3.8 Flash 分别比每代重新优化高 3.5 和 1.6 分，到 4 Argon 却低 0.8 分（94.8 对 95.6）。最初一代双方从同一初始框架开始，比较的是当轮 SIM 的作用，并非跨代继承。

### 4.3 十组配对代码实验提供更稳定的证据

作者从 Terminus-2 在 TB2.1 上独立执行十次源优化，再对每个最终框架启动两次 TB4 续接：一组继承并更新 SIM，一组无 SIM。同一对的起点、模型、任务、十轮与候选预算匹配。

[![两种初始框架的目标优化曲线，以及十个独立源运行的 SIM 配对增益](/blog/assets/self-improvement-memory/paired-results.webp)](/blog/assets/self-improvement-memory/paired-results.webp)

*图 2. 下图每个柱对应一次独立源运行形成的续接配对，第八对为负增益；上图为两种代码初始框架的单次过程。图源：[原论文 Figure 5](https://arxiv.org/pdf/2611.18856v1#page=9)。*

共同平均起点是 18.36，终点均值为有 SIM 的 21.70、无 SIM 的 19.33。按未四舍五入数据计算，平均配对优势 **2.36 分**，95% CI 为 [1.05, 3.68]，双侧配对 t 检验 $p=0.003$，signed-rank 检验 $p=0.006$。九对领先，一对下降 0.61 分。

统计分析单位是独立源运行，提供了对不同起始演化结果的稳健性证据；目标侧每个条件仍只续接一次，也没有把代码结论扩展为其他领域的重复验证。

### 4.4 个案揭示记忆怎样影响后续修改

Terminus-2 源框架继承了完成检查。有 SIM 的优化器利用其原始理由与实测结果，保留完成验证并增加目标要求，例如区分可行与最优；无 SIM 的运行收紧检查后两次修复完成死锁，还把源机制误归为本轮新增。这说明记忆能够帮助解释代码的来历。

但个案不构成每个字段独立有效的因果证据。完整记录优于只有问题诊断，并没有分别隔离理由、预测、结果和 provenance 的贡献。论文还记录了选中却未修复目标任务的修改，说明 SIM 能保留错误证据，也可能继续携带不正确的诊断。

## 5. Conclusion

SIM 将优化过程变成下一次优化可使用的材料。它的核心价值是让代码修改的目的、预期与结果一起迁移，使新环境里的优化器能够判断该保留什么、该怎样修订。同一起点对照和十组配对代码实验支持这一设计。

目前的证据限于兼容接口、固定搜索流程与较短优化预算。完整记忆的长期成本、诊断错误的累积、更多模型切换和非代码领域的稳定性仍未解决；一次负配对与最后一代的落后也表明，持续保存经验不能保证持续提高成绩。

## References

- Xin Yu et al. [Self-Improvement Memory Enables Continual Recursive Self-Improvement](https://arxiv.org/abs/2611.18856v1). arXiv:2611.18856v1, 2026-11-13.
