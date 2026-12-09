# AxiomGomoku

**AxiomGomoku 是一个自由五子棋引擎，包含两套 Transformer 训练管线、原生图搜索和全盘算杀证明器。**

AxiomGomoku 把一盘棋交给三个各有所长的组件：

- **主模型**看全局：选择落点，评估胜、和、负，通过 Monte Carlo 图搜索比较后续局面。
- **Killer 模型**攻战术：从冲四、活三一直学到眠三、造二和静手，策略覆盖全盘合法点。
- **C++23 原生算杀器**交出胜证：算出关键应手各怎么赢，实战还能顺着对手真正下的棋继续走。

## 安装与启动

推荐 Linux 或 WSL2、Python 3.12、CMake 和支持 C++23 的编译器。请先安装与 CPU 或 CUDA 环境匹配的 PyTorch。CUDA packed 训练需要兼容的 FlashAttention 2。下面的 conda 环境名可以自行选择。 [PyTorch 安装](https://pytorch.org/get-started/locally/) · [FlashAttention](https://github.com/Dao-AILab/flash-attention)

```bash
git clone https://github.com/codexpaw/AxiomGomoku.git
cd AxiomGomoku

conda create -n axiomgomoku python=3.12
conda activate axiomgomoku
# 按上面的 PyTorch 安装指引选择 CPU 或 CUDA 构建。
python -m pip install -e '.[test]'
python csrc/build.py
python run_train.py --mode all --steps 1000000 --port 8899
```

打开 [本地对弈与训练面板](http://127.0.0.1:8899)。`--mode train` 只训练，`--mode server` 只启动网页，`--mode all` 同时运行。`--exit-after-training` 可让程序完成目标步数并保存后退出。默认监听本机，可用 `--host` 修改监听地址。

```bash
# CPU 调试可以关闭编译和后台评估，并降低搜索预算。
python run_train.py --mode train --device cpu --eager --eval-interval 0 \
  --fast-sims 4 --deep-sims 64 --steps 100

# 单独启动网页并读取指定目录中的权重。
python run_train.py --mode server --port 8899 --checkpoint-dir ./checkpoints
```

默认从项目目录的 `checkpoints/` 恢复，也可用 `--checkpoint-dir` 指定独立的运行目录。Python 命令还可写成 `gomoku-train`。训练和浏览器默认走 Freestyle。原生战术核心支持 5 至 25 路方形棋盘。网页与原生规则入口另外支持 Standard 和 Renju，并提供 Swap2 开局处理。

## 核心解剖：C++23 全盘证明算杀器

**给定一个局面，找出一手能赢的棋，并交代对手每一种有效应手之后怎么赢。** 这就是 `GeniusPastimeSolver` 的工作。假设黑方先冲四，再做双四：白方若不能抢先连五，第一手只能堵；黑方随后造出两个成五点，白堵左，黑就走右，白堵右，黑就走左。棋谱挑一支展示叫主变；把两条应手都接到五连，才是一份胜证。碰到静手做杀也是同一个问题，只是此时对手能在全盘找反击。

```mermaid
flowchart LR
    A["增量棋盘：维护五连窗口和威胁"] --> B["分级搜索：VCF / VCT / 全盘 DFPN"]
    B --> C["数学剪枝：压掉重复或已判明的分支"]
    C --> B
    B --> D["提取胜证：用真实棋盘重建应手"]
    D --> E["实战续杀：按对手实落接证书"]
```

### 1. 增量棋盘与棋型索引

15×15 上共有 **572 个五连窗口**，一个交叉点至多穿过其中 **20 个**。落子与撤子由 `Impl::change()` 更新这些窗口，再由 `classify_delta()` 修正受影响的活三与阻断点。四个方向的线型由 **59,049 项三进制查表**识别，成五点、未封死窗口和双方都用不上的死格随局面增量维护。递归试走一手时，`ScopedMove` 负责撤回；搜索器拿到的是更新后的局部几何，不必每下一个节点就重新扫盘。

### 2. 分级搜索与并行 DFPN

`solve()` 随局面和预算分级推进：先试纯冲四 **VCF**，再试含活三的 **VCT**，还可探查反杀、进入带防守反击的 Hidden 搜索，最后由 **Full DFPN** 处理包括静手在内的全盘合法着法。VCT 内部的冲四和活三在同一棵树里；部分防守节点另用短 VCF 探针，找出可供验证的反击线。实战入口 `solve_play()` 则直接进入全盘搜索流程。需要固定半步数做回归时，用 `solve_bounded()` 走全宽直接递归，或用 `solve_dfpn(..., defense_moves=-1)` 走同一时域内的全宽 DFPN。给 `defense_moves` 传非负数才进入选择性的 Hidden 模式。

DFPN 在进攻回合找**一手**可证胜的棋，在防守回合处理**每一手**能影响结论的应对。证明数 PN 和反证数 DN 是剩余工作的估计，用来指挥下一份算力往哪走：

- **按需展开静手。** 冲四、活三等强迫着先入队；搜索真正需要静手时才按桶展开。若细分静手前后传给子节点的搜索阈值相同，连分类也可以往后推。
- **折叠唯一应手。** 连续必堵的强制链在单个栈帧内推进，一次最多折叠 12 个半步；`DfpnDelta` 增量维护最优、次优和总和，子节点变化时优先局部修补。
- **多核分工和复用。** DRBA v2 按证明方向、分支难度和剩余深度分组统计证胜、证伪与已投入节点。OR 节点倾向把预算分给更有机会先证通的一支；AND 节点的所有有效应手都要处理，调度会考虑剩下最难解决的分支。线程通过租约减少对同一分支的重复工作，并复用棋盘工作区。置换表每组两个 32 字节槽，递归 D4 在适用时合并旋转、镜像等价的盘面；终态命中还要核对规范位图。
- **剪枝也要算账。** `PrunerBandit` 按攻守、深度和空位数分成 12 类局面，记录双三反证、有限时域配对、两类分量判据和三手投影的耗时与命中。某项代价高、收益低时可以暂缓，每累计跳过 16 次就重测一次。

### 3. 五类剪枝与等价归约

#### ① 规则必防与反杀包络

能连五就结束；对手只有一个成五点、自己又不能先赢时，只剩唯一堵点；两个不同的成五点则无法一手全堵。双三和五半步反杀还要多查一层：对方能否先反冲四？被迫堵的那一手，会不会顺便造出新威胁？`tempo_five` 一类判据把杀线和这些反击窗口一起算进逃逸区，区外静手绕不开已验证的反杀。

#### ② 加权势能与连通分量

Erdős–Selfridge 势能把每个尚未被防守方封死的五连窗口按剩余空位加权：**差一子值 16，差两子值 8，差三子值 4**，空窗是 1，成五是 32。攻方落子让相关窗口的权重翻倍；守方落子则把途经该点的攻方窗口清零。全盘势能低于 **32（守方走）或 16（攻方走）**时，可以用势能判据证出攻方无法完成目标。代码还会尝试实际封哪一格最有效，并把互不共用空位的威胁拆成不同分量：攻方进哪一片，守方就在同一片应对；需要守方先下一手的危区则单独分配那一个先手。

`exchange_dead` 把这个判断用到单个候选：假设攻方下在 **m**、守方回在 **b**，计算这两手之后还剩多少势能。若某个窗口同时经过两点，就按它被 **m** 加权后又被 **b** 封死的实际效果扣除。用一攻一防的真实交换，直接证掉一个攻着。

#### ③ 超图配对、割点与短时域求解

把空位看作点，把同一个五连还缺的格子看作一组目标。若能找到互不重叠的对子，使每个目标都包含一整对，那么攻方占其中一点，守方立刻占它的搭档，那个目标就永远填不齐。这就是 `exact_pairing_disproof()` 用的配对封锁。配不完时，先锁住能配的部分。对只碰到一个配对点的残留窗口，按攻方已得到该点计算，再用残差势能判断；两个区域只靠一个咽喉格连接时，还可**先把咽喉白送给攻方**，拆开后的各片都守得住，原局面便也守得住。

短时域有专门的解法：三手时由 `three_goal_verdict()` 和 `rank_three_gains()` 共用位集目标族，分别回答能不能赢、哪些首着仍有机会；四回合可交给 `ShortGoalSearch`，用分量与证词支持集减少应手；四、五回合的候选过滤还用到直线上的相邻配对相位。局部几何能压到小规模时，这些判据比在整盘上逐着递归划算。

#### ④ 双边支配、死格与同构小核

如果 **y** 牵动的可达五连目标，被 **x** 在攻守双方的目标关系里同时覆盖，就有机会只算更强的代表着 **x**。对防守分支，代码可用 `ProofAlias` 记录 **y** 对应哪个代表着，续证时经 `ProofSwap` 变换坐标。死格也留一个代表：这些点不制造可达目标，但落子本身仍然占一手。

更小的残局可以直接抽成位掩码子博弈：`solve_small_kernel()` 在适用时把最多 **16 个活跃格**映射成比特，其余惰性空位用计数表示。`IncidenceKey` 按双方目标的连接方式做规范化，在规范结果一致时让不同坐标的残局共享计算。键同时包含双方目标、剩余时域、行棋方与惰性空位数，哈希只用于定位，命中比较规范化后的目标；单调反证缓存还能复用这样的旧结论：新盘面的攻方目标更难，守方目标更容易，原先守得住的局面仍守得住。

#### ⑤ 证明支持区与兄弟分支复用

一条杀线依赖哪些格？除了实际落子和堵点，还要算上会让防守方抢先反杀的窗口。`verified_vcf_replies()` 沿 VCF 收集并检验这些敏感点。在需要查许多应手的 AND 节点，`certify_sibling_zone()` 还能从已经证通的一个兄弟分支抽出打法，检验**换一颗防守子之后，这套棋还能在哪些地方原样成立**。通过认证的区域可以覆盖同层尚未展开的应手，共享搜索也能复用已认证结果。短 VCF 还有一条单独的复用途径：`VcfLemma` 把杀线存为相对坐标，换一个起点或方向后可在新局面试放，再按当下棋盘检查。

这里的关键是把**分支之间的关系**变成搜索数据：支配关系给出代表着，支持区给出胜证的适用范围，逻辑包含关系则免去重复判据。例如同一范围内，公共封点由加权封点覆盖；分量势能先筛去已经能守的区域，配对只花力气处理剩下的部分。

### 4. 胜证提取与实战续杀

DFPN 找到候选胜局，`extract_dfpn_proof()` 会在实际棋盘上重建 `ProofNode`：进攻走哪儿、各个关键防点如何应对、哪些应手能通过别名共用同一支。结果里的 `path` 是给人看的主变，`proof` 才能回答不同应手。提取时如果旧表项不足以补齐某支，搜索会尝试找回证明；预算内没有拿到可复验的证书，就保持未决。

实战用 `WinningContinuation` 留住这份证书。对手实际下一子，`resume()` 就走到对应分支，必要时变换别名坐标或复验压缩的短杀。**胜证接得上，就直接给出下一手；接不上才交回搜索。** 因此一场对弈里搜出的胜法，可以服务后续多个回合。

| 返回 | 在说什么 |
| --- | --- |
| `TSS_WIN` | 已证胜；非终局可携带胜证。 |
| `TSS_LOSS` / `TSS_DRAW` | 已证败／和；需要双边裁定时用 `solve_play(..., prove_loss=True)`。 |
| `TSS_NONE` | 本次所查范围没有胜证；全宽覆盖深度看 `telemetry.exhaustive_plies`。 |
| `TSS_TIMEOUT` / `TSS_NONE_TIMEOUT` | 搜索未决。 |

### 从哪里读源码

| 代码 | 从这里看什么 |
| --- | --- |
| [`gomoku_tactics.h`](csrc/gomoku_tactics.h) · [`gomoku_tactics.cpp`](csrc/gomoku_tactics.cpp) · [`tactics_pybind.cpp`](csrc/tactics_pybind.cpp) | 公共接口、预算、结果与跨回合续证。 |
| [`tactics_board.cpp`](csrc/tactics_board.cpp) · [`tactics_impl.h`](csrc/tactics_impl.h) | 增量棋盘、棋型索引、战术递归、缓存身份。 |
| [`tactics_dfpn.cpp`](csrc/tactics_dfpn.cpp) · [`dfpn_scheduler.h`](csrc/dfpn_scheduler.h) · [`dfpn_delta.h`](csrc/dfpn_delta.h) | 全盘搜索、并行调度、增量聚合与胜证提取。 |
| [`tactics_pruning.cpp`](csrc/tactics_pruning.cpp) · [`rank_three_cut.h`](csrc/rank_three_cut.h) · [`pairing_cut.h`](csrc/pairing_cut.h) · [`short_goal_search.h`](csrc/short_goal_search.h) · [`incidence_key.h`](csrc/incidence_key.h) | 势能、配对、有界目标求解与残局同构。 |

[证明规则与推导](docs/SEARCH_AND_TRAINING.md) · [独立胜证核验](benchmarks/audit_proofs.py) · [Rapfi 实战续证审计](benchmarks/audit_rapfi_proofs.py)

## 两条强化学习训练线

```mermaid
flowchart TD
    A["主模型自对弈或对战课程"] --> B["根节点战术检查与 MCGS"]
    B --> C["主模型回放：搜索策略、WDL、辅助目标"]
    C --> D["主模型梯度更新"]
    D --> A
    B --> E["按冲四活三、眠三、造二与静手分层取样"]
    E --> F["Killer 深搜与后续对局"]
    S["C++ 算杀器：复验胜证与防守应手"] --> B
    S --> F
    F --> G["Killer 回放：认证结果、软标签、独立策略样本"]
    G --> H["Killer 梯度更新"]
    H --> F
```

### 主模型

1. **采样对局**。课程管理器选择棋盘尺寸和对手来源。开局保留探索，策略先验由网络和启发式混合，网络比例随训练进度按余弦退火。每局使用固定混合比例。可用 `--source auto|self_play|vs_heuristic` 控制采样来源。
2. **搜索并写入回放**。默认快速手走 20 次模拟的 Gumbel 搜索，开局探索阶段与之后约 10% 的手走 1,400 次模拟的 PUCT 深搜。根节点战术检查可直接写入已证结果。快速和深搜都有各自的搜索策略目标，训练按有效策略权重采样。有效深搜 Q 还可参与价值目标。
3. **更新 Transformer**。主网默认 12 层、宽度 256、8 个注意力头。主输入包含双方占用、行棋信息、合法格、局部密度和棋盘有效范围。方向卷积前端沿横、竖和两条斜线提取棋型，随后用 3×3 空间卷积融合交叉威胁。主干使用 Q/K RMS 归一化、SwiGLU，以及交替的可学习二维 RoPE 与无 RoPE 层。
4. **训练多个头**。策略头在合法点上学习搜索分布。胜、和、负（WDL）头从 Transformer 主干 token 经可学习的空间读出得到三分类 logits，以交叉熵拟合价值目标。深搜 Q 可用时，价值标签保留 75% 的实际结果与 25% 的搜索教师分布，和棋概率保留在 WDL 标签中。进入搜索的神经价值为 `P(win) - P(loss)`。另有剩余步数、搜索 Q、未来占用与颜色、终局归属和下一棋型位置等辅助预测。
5. **发布推理权重与评估**。每完成一局主训练对局发放 1 个优化步配额，训练权重与供自对弈使用的推理快照独立。后台 Arena 以相同开局换色，按固定样本的精确配对检验对比挑战者与历史冠军。最新训练权重和正式擂主分别保存。

### Killer 模型和算杀训练

1. **取得战术局面**。主模型对局按强制战术、眠三、造二和静手四层抽取种子，单局优先按 2／1／1／1 分配，用 D4 规范局面排除最近已见的重复样本。Killer 优先从这些中盘种子继续对局，队列为空时可从课程棋盘生成开局。Killer 独立运行，不需要等待主模型的梯度步。
2. **先取确定性证据**。根节点先尝试延续已存胜证，再运行默认约 100 ms 的战术证明。已证首着可直接走棋。未决局面交给 KillerNet 和原生 MCGS，默认深搜预算每手 1,400 次模拟。Killer 自对弈可在根节点混入空间先验并加入探索噪声，避免始终沿网络高先验的几手棋展开。新叶先处理终局和浅层战术，未证叶的战术特征送入网络。可选的 `--proof-guide-evals` 让 KillerNet 给 DFPN 提供先验排序。
3. **产生策略与标签**。KillerNet 默认 8 层、宽度 256、8 个注意力头，沿用方向卷积和 Transformer 主干。输入为 21 张战术特征平面，包括双方威胁、备选着和合法格。未证位置保留全部合法空点，战术建议用于输入和排序。策略目标保留搜索访问分布，即使执行落子时用确定性选择。
4. **区分证明与经验**。结果头输出胜、负、`NONE` 三类；确定和棋是 `NONE` 的认证样本。算杀器或图搜索证实的胜、负、和写入认证标签；自然走完的对局提供软结果。有搜索轨迹但没走到终局的样本进独立策略池，只教模型怎么选点。回放按 D4 规范身份合并，同一盘面已有认证标签时优先保留。为补足少见的确定性和棋，训练还按自然样本配额加入少量可达、双方均无活五窗的局面。
5. **独立配速与晋升**。Killer 每收到一批新局面或新认证证据才获得梯度更新配额。训练器使用策略与结果交叉熵，推理模型定期从训练模型同步。Killer 评估包含战术题和平衡开局的换座对局，以及 Rapfi 防守盲测。晋升依据成对对弈与真实成五结果。

## MCGS 图搜索

- **D4 规范局面与换根**。C++ 把旋转和镜像的等价局面映射到统一坐标，把不同着法顺序到达的同一状态合并到一个 DAG 节点。归并先用哈希定位，再比对规范位图、棋盘尺寸和行棋方。边单独记录父节点对这手棋的访问。新着成为根后复用可达子图，回收不可达节点。
- **按深度重算估值**。批次回传时按逆拓扑顺序刷新受影响祖先。同一个共享子节点的估值变化会传播到多个父节点，父边仍按自己的访问量加权。批处理的在途访问用于分散探索，完成和取消都会清理。
- **深搜与快搜**。主模型深搜使用动态 PUCT、首访估值 FPU 与置信下界等机制，快搜用 Gumbel 和 Sequential Halving。自对弈的根噪声、强制探索和策略目标校正在根层处理。另有原生搜索分片入口，为并行分片提供不同根排序并汇总根统计。图搜索还支持置换早停、批量神经评估与 CPU/GPU 重叠。
- **接入算杀**。主模型 PUCT 与 Gumbel 根共用本地战术检查，尖锐局面才升级为有预算的证明搜索，普通新叶执行终局和即时成五检查。Killer 根先调战术证明，新叶用浅层战术结果或特征参与搜索。已证胜负用精确状态回传，并可复用胜证继续走棋。宣布已证负要求排除尚能改变结论的合法应手。 [图搜索设计参考](https://github.com/lightvector/KataGo/blob/master/docs/GraphSearch.md)

## 性能、恢复与评估

- **GPU**。两个模型的 CUDA 训练默认使用固定批槽的 packed Inductor 前向和 AOTAutograd 反传。FlashAttention 2 Varlen 依据真实棋盘的 token 边界运行。双方在采样启动前预热，CUDA 推理对适合的批次复用 CUDA Graph。`--eager` 可关闭训练编译，`GOMOKU_CUDA_GRAPH=0` 可做普通推理对照。
- **存档**。主模型和 Killer 都有各自的最新权重和冠军权重。默认保留最近五次正式晋升的历史冠军，可用 `--keep-champions` 配置。主回放按尺寸分配连续存储，定期快照由后台写入，退出时完成最终保存。
- **网页与原生接口**。网页可对弈、查看 WDL 和训练指标。`POST /api/analysis` 返回主变和边访问等分析信息。`cmake --preset core` 可构建无需 Python 的战术核心与 Gomocup 程序。ONNX CPU 导出是可选部署路径。 [复现、接口与 ONNX 用法](docs/RELEASING.md)

## 训练评估与外部输入

默认每 2,000 个主训练步冻结一次双模型快照。每完成一局主训练对局发放 1 步配额，约合 2,000 局触发一次评估。两套模型默认每手搜索 **1,200 次模拟**。正式评估对局打到连五或满盘，训练停止时可以取消评估。

| 评估 | 开局与对手 | 统计方式 |
| --- | --- | --- |
| 主模型 Arena | 对历史冠军和 Rapfi 各用 20 个开局，每个开局换色打一对，共各 40 局。 | 冠军晋升使用固定样本的单侧精确配对检验，显著性水平为 0.05。日志也保留旧 SPRT 数值。Rapfi 对局用于记录成绩和推进课程。 |
| **Killer 换座（400 局）** | 已有冠军时，用 **151 道固定战术题 + 49 个随机平衡开局**直接对打。每个局面打两局，候选和冠军分别执黑、执白。 | 固定题与随机开局分别记录赛果，合计 **200 对**进入换座 SPRT。 |
| **Killer 盲测（151 题）** | 候选和现有冠军分别进攻同一批 **151 道固定题**，Rapfi 执白防守。 | 攻方实际连五才算解出。报告解题率，并用单侧 McNemar 检验比较两者各自独立解出的题数。 |

**Rapfi** 由外部 Gomocup 进程运行，用于主模型 Arena 的固定对手、Killer 盲测的防守方，以及启用相应课程模式时的训练对手。安装上游发布中匹配平台的版本，保留引擎附带的配置和网络。评估关闭 Rapfi 的随机探索，保留其每手 500 ms 的棋力配置。 [Rapfi 官方发布](https://github.com/dotb1ue/rapfi/releases) · [Gomocup 协议](https://plastovicka.github.io/protocl2en.htm)

**原始 151 题** 由 Proof Cost Network 仓库中的 77 个 Gomoku 局面，以及从 Qiang Chen 的仓库固定提交中选出的 74 个局面组成。重建脚本检查输入来源与 D4 去重，加载时核对清单与每个 SGF 的 SHA-256。Killer 始终按这些题的原生 **15 路**运行，即使此时主模型 Arena 在其他课程尺寸。 [PCN77](https://github.com/tirongwu-5d/proof-cost-network/tree/1bcbcc88e2dc40663ea5c55213d421754b881a46/problems/Gomoku) · [74 题来源的固定提交](https://github.com/fucusy/gomoku-first-move-always-win/tree/74ea47e6c2e584cce1f6014cda4141a8a70ffbbf)

**随机开局怎么生成。** 首着在中心 3×3，后续黑白交替在已有棋子附近落子。每个开局摆好 6～10 手，每批有 25 个轮到黑方、24 个轮到白方续弈的局面。旋转或镜像后与本轮其他开局或原 151 题相同的盘面会重新抽取。生成器也筛掉提前出现的强制威胁，以及双方活二数量相差过大的盘面。

**300 ms 算杀筛选。** 摆好开局后，按棋谱中实际轮到走棋的一方，给算杀器每个局面 300 ms 的搜索预算。如果算杀器证实当前方必胜或必败，程序就丢掉该开局并重抽。如果在预算内未证出胜负，局面就通过这一步。它可以发现较长的强制胜法，未证出胜负的局面仍可能存在更深的战术。这项预算只用于赛前选局，正式换座对局仍打到终局。每轮的随机种子、49 份棋谱和分组赛果保存在 `checkpoints/arena_latest.json`。

```bash
export GOMOKU_RAPFI_EXE=/absolute/path/to/pbrain-rapfi
python benchmarks/build_tactical_151.py \
  --pcn /path/to/proof-cost-network/problems/Gomoku \
  --additional-source /path/to/pinned-gomoku-first-move-always-win \
  --output build/positions151
```

训练默认读取 `build/positions151`。也可用 `--killer-eval-suite` 或 `GOMOKU_KILLER_EVAL_SUITE` 指定重建好的目录。缺少清单时会记录跳过 Killer 评估。Rapfi 未安装时会跳过与它有关的赛轨。离线 151/500 局面基准另有单独命令，题库与 Rapfi 文件按各自上游获取。 [完整复现步骤](docs/RELEASING.md)

## 测试与复现

```bash
python -m pytest -q tests
cmake --preset asan && cmake --build --preset asan && ctest --preset asan

# NVIDIA CUDA 环境，可检查完整双模型的混合尺寸训练和编译复用。
python tests/check_cuda_packed_compile.py --full-size --batch-size 32

# 用复现文档中的命令准备原始 151 局面后运行。
python benchmarks/audit_mcgs_151.py /path/to/positions151 --output build/mcgs-151.csv
python benchmarks/match_151.py /path/to/positions151 \
  --rapfi "$GOMOKU_RAPFI_EXE" --budget-ms 10 25 100 --output build/rapfi-151
```

151 局面包含 PCN77 和 74 个可追溯局面。结构审计按局面分别运行主 PUCT、主 Gumbel、Killer 原生图搜索，检查合法性、D4、估值范围、在途访问和换根。它用确定性评估器隔离图搜索逻辑。Rapfi 对弈另外检查胜负、假胜申报和胜证断链。可按固定上游提交扩展到 500 个局面。 [跑法与数据来源](docs/RELEASING.md) · [验证记录](docs/VERIFICATION.md)

| 路径 | 内容 |
| --- | --- |
| `csrc/` | 增量棋盘、证明搜索、原生 MCGS、规则和 Gomocup CLI |
| `engine/` · `mcgs/` | Python 棋盘接口、外部引擎适配、图搜索和批推理 |
| `model/` · `training/` | 双模型、特征、优化、两条自对弈管线、回放与后台评估 |
| `server/` · `static/` | 浏览器对弈、搜索分析和训练面板 |
| `tests/` · `benchmarks/` | 测试、题库重建、搜索与对弈基准 |

## 许可证

原创源码可按 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 使用。开源包分发源码、构建脚本和测试，外部引擎、上游题库及训练权重分别获取或生成。 [第三方声明](THIRD_PARTY_NOTICES.md)
