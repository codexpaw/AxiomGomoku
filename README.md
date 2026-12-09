# AxiomGomoku

A Freestyle Gomoku reinforcement-learning system with two Transformer agents, a C++ Monte Carlo graph-search engine, and a proof-producing tactical solver.

AxiomGomoku 在同一套自由五子棋环境里训练两个智能体。**主模型**学习全局落子和局面价值，**Killer 模型**专门学习尖锐局面的进攻、防守与战术结果。两者共享棋盘规则、C++ 图搜索和确定性算杀核心。算杀器提供可以沿棋谱继续执行的胜证，神经网络评估和引导尚未证实的局面。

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

## 两条强化学习训练线

```mermaid
flowchart TD
    A["主模型自对弈或对战课程"] --> B["根节点战术检查与 MCGS"]
    B --> C["主模型回放：搜索策略、WDL、辅助目标"]
    C --> D["主模型梯度更新"]
    D --> A
    B --> E["抽取有战术威胁的种子"]
    E --> F["Killer 深搜与后续对局"]
    S["C++ 算杀器：复验胜证与防守应手"] --> B
    S --> F
    F --> G["Killer 回放：认证标签或软结果分布"]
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

1. **取得战术局面**。主模型对局把活跃威胁局面送入种子队列。Killer 优先从这些中盘种子继续对局，队列为空时可从课程棋盘生成开局。Killer 独立运行，不需要等待主模型的梯度步。
2. **先取确定性证据**。根节点先尝试延续已存胜证，再运行默认约 100 ms 的战术证明。已证首着可直接走棋。未决局面交给 KillerNet 和原生 MCGS，默认每手 1,400 次模拟。新叶先处理终局和浅层战术，未证叶的战术特征送入网络。可选的 `--proof-guide-evals` 让 KillerNet 给 DFPN 提供先验排序。
3. **产生策略与标签**。KillerNet 默认 8 层、宽度 256、8 个注意力头，沿用方向卷积和 Transformer 主干。输入为 21 张战术特征平面，包括双方威胁、备选着和合法格。未证位置保留全部合法空点，战术建议用于输入和排序。策略目标保留搜索访问分布，即使执行落子时用确定性选择。
4. **区分证明与经验**。结果为胜、负、未定三个类别。C++ 算杀或图搜索证实的胜负写入认证标签。普通对局和静局截尾产生可修正的软结果分布，结合对局结果与当时的搜索估计。回放按 D4 规范身份合并，同一局面已有认证标签时保留认证结果。
5. **独立配速与晋升**。Killer 每收到一批新局面或新认证证据才获得梯度更新配额。训练器使用策略与结果交叉熵，推理模型定期从训练模型同步。Killer 评估包含战术题和平衡开局的换座对局，以及 Rapfi 防守盲测。晋升依据成对对弈与真实成五结果。

## 原生算杀器：源码导读

**它不只找一条漂亮的杀棋，还要说清楚：对手换个地方挡，为什么仍然会输。** AxiomGomoku 把这件事拆成五层：棋盘维护威胁，搜索分配算力，剪枝排除不必再算的走法，证明树记录每种关键应手，实战按对手实际落子继续走这份证明。核心是 C++23 的 `GeniusPastimeSolver`。这里介绍的是 Freestyle 战术核心；Standard／Renju 的合法性与胜负判断使用独立规则入口。

```text
当前棋盘 → 增量棋型索引 → 强制线探测 / 全盘证明搜索
                       ↓
         进攻找一手能赢，防守查每一手可能救命的棋
                       ↓
      提取胜证 → 对手实落一子 → 沿对应分支取下一着
```

拿「**先冲四，再双四**」举例。第一手冲四只剩一个成五点，对手如果不能自己先连五，就得堵那个点。算杀器实际把这手防棋摆上去，再检查我方下一手是否真能留下**两个不同的成五点**，也要检查对手有没有反冲四、反成五的机会。若两个成五点都成立，对手堵左边，我方走右边；堵右边，我方走左边。这两个「如果」才是胜证；棋谱里只展示其中一条，是主变，不是整份证明。对付不能强制对手只走一处的静手，检查范围就要扩大，不能因为它不像战术着就忽略它。

### 从入口读到证明树

| 源码 | 负责什么 |
| --- | --- |
| [`gomoku_tactics.h`](csrc/gomoku_tactics.h) · [`gomoku_tactics.cpp`](csrc/gomoku_tactics.cpp) · [`tactics_pybind.cpp`](csrc/tactics_pybind.cpp) | 公开入口、时限与节点预算、结果状态、Python 绑定，以及跨回合续接胜证的 `WinningContinuation`。 |
| [`tactics_board.cpp`](csrc/tactics_board.cpp) · [`tactics_impl.h`](csrc/tactics_impl.h) | `Impl::change()` 落子／撤子时只更新该格穿过的五连窗口、成五端点和相关威胁；`classify_delta()` 增量维护活三和阻断集合。`ScopedMove` 保证临时试走后恢复棋盘。 |
| [`tactics_dfpn.cpp`](csrc/tactics_dfpn.cpp) · [`dfpn_scheduler.h`](csrc/dfpn_scheduler.h) | `attack()` 是直接战术递归；`dfpn_or()`／`dfpn_and()` 用证明数（PN）与反证数（DN）决定优先展开哪条分支。`run_full_dfpn_parallel()` 并行搜索，`extract_dfpn_proof()` 从搜索结果重建胜证。 |
| [`tactics_pruning.cpp`](csrc/tactics_pruning.cpp) · [`rank_three_cut.h`](csrc/rank_three_cut.h) · [`pairing_cut.h`](csrc/pairing_cut.h) · [`short_goal_search.h`](csrc/short_goal_search.h) | 把五连窗口投影为空位目标集合，做配对、势能、连通分量、短步数精确求解和双边支配。投影的容量或适用条件不满足时，其失败不能作为反证。 |

`solve()` 在局面尖锐、预算允许时先试纯冲四 **VCF**，再试含活三的 **VCT**，并可进入覆盖静手的 **Full DFPN**。VCT 的活三与冲四本就在同一棵递归树；只有特定防守节点才会额外调用纯 VCF，作为假想对手不干预的子探针。`solve_play()` 默认直接进全盘 DFPN，不先在根把 VCF 和 VCT 各跑一遍；内部探针有预算，探测不到不是反证。用 `solve_bounded()` 或 `solve_dfpn(..., defense_moves=-1)` 可显式限定搜索深度；非负 `defense_moves` 请求的是选择性的 Hidden 模式。

### 实际用到哪些剪枝

| 剪枝 | 代码如何缩减分支 |
| --- | --- |
| **即时成五、必防与强制链** | 先判直接成五、双成五点、反成五；当唯一挡点被严格确定时，只搜该着。全盘 DFPN 可连续处理多个单分支，不需要为每个强制节点展开完整候选集合。 |
| **可达窗口与短时域目标** | 只把剩余进攻手数内可完成的五连窗口纳入有限时域；对两手用直接战术判据，三手用 `three_goal_verdict()`／`rank_three_gains()`，四、五手仍有各自的候选过滤。`solve_small_kernel()` 在适用的小目标结构上求解。 |
| **公共封点、加权势能与分量** | `potential_no_win()`、`weighted_defense_cut()` 和 `component_potential_analysis()` 检查是否存在能压低剩余目标势能的合法防手，或把互不交叉的目标分量分别判定。二步交换会扣掉攻着与防着共同经过、但被防着封死的窗口。 |
| **配对封锁与残差势能** | `exact_pairing_disproof()`／`component_es_horizon_free()` 寻找不相交的对偶点：进攻占一点，防守占另一点。完整配对消掉覆盖窗口；部分配对重新计算未覆盖窗口的残差势能。进攻方先进入分量和防守方先落子的条件不同，不能把一个防守先手同时分给多个分量。 |
| **双边支配、死格与对称** | `bilateral_dominance_prune()`、`maximal_defenses()` 比较攻守双方的可达目标；只有能建立合法续着对应关系时才用代表着代替其他着。死格仍保留必要的占一手代表，D4 只合并板上旋转／镜像等价的分支。 |
| **双三、五半步反杀与胜证支持区** | `def_double_three_disproof()`、`tempo_five()` 和 `try_support_plan()` 检查防守方能否反先杀，或已有必杀能否覆盖区域外应手。五半步反杀按实际落子核查反冲四与两个终点；临时 VCF／VCT 结果要经 `verified_vcf_replies()` 或 `certified_vct_zone()` 核验后，才可缩减应手。 |

**不是所有提速都在剪枝。** 候选优先级、探针预算、DRBA v2 对并行工作量的分配，以及工作区复用，只改变先查什么或每次查多重。缓存也不是仅凭哈希作判决：递归 D4 的置换表以哈希定位，再比较规范坐标下的棋子位图；可复用胜证还要求搜索范围相容。

### 项目里有辨识度的做法

- **先证局部，再把证书用到别的分支。** 短冲四证据、局部区域证书和代表防手不是只用来排序；在真实棋盘和边界上验证后，可以解释为什么一些分支不用重搜。若验证接不上，回到实际应手。
- **按逻辑包含关系去重，而不只是缓存结果。** 例如同范围下公共封点已被加权封点覆盖；三手精确投影在装得下时共享判定和着法掩码，装不下保留原路径；分量势能先排除已经能防住的分量，再考虑剩余分量的配对。
- **反杀与势能互补。** 有些盘面是对手先一步连五，有些是被迫应手让同线目标消失，还有些要用配对化简后才能看清残差。代码分别检查这些机制，不把它们说成同一条定理，也不把未证等价的剪枝直接互相替代。

VCF、VCT、DFPN、D4 和配对／势能原理并非本项目首创；这里的特色是它们在同一个增量棋盘、调度与证书体系中的组合：一次落子只重算受影响的棋形，多种剪枝共用同一份结构，已证出的打法还能跨分支、跨回合使用。局部归约可以减少搜索，**不代表已经证明最坏情况低于指数复杂度，也不意味着在固定时间内总能解出**。

### 胜证怎样验、怎样续

`ProofNode` 存进攻着 `my_move`、后续防守分支 `responses`、经坐标置换可复用的 `aliases`，以及某些短杀可压缩的默认后续。`TSSResult.path` 只是供展示的一条主变，不能代替完整证明树。DFPN 找到候选胜局后还要成功提取证书；提取不出来时不把它当成已证胜。`WinningContinuation::remember()` 保存胜证，`resume()` 用真实棋盘与对手应手接入对应分支。若压缩证书未显式记录该应手，先在当前棋盘复验支持的短杀；续不上才由上层重搜。

- `TSS_WIN`：已证能赢；非终局的胜证可供复验。
- `TSS_NONE`：不等于输或和。是否完成所问的全宽时域，看 `telemetry.exhaustive_plies`；选择性搜索的未找到不能推成全盘无胜。
- `TSS_TIMEOUT`／`TSS_NONE_TIMEOUT`：预算或证据不够，不能改成胜负标签。
- `solve_play(..., prove_loss=True)`：可明确返回 `TSS_LOSS` 或 `TSS_DRAW`。所有本方合法应手都挡不住对方必胜才判负；己方无必胜且存在不败应手才判和。未证完仍返回超时。

可从 [`benchmarks/audit_proofs.py`](benchmarks/audit_proofs.py) 的 `verify()` 看独立校验证据如何覆盖防守分支，再从 [`benchmarks/audit_rapfi_proofs.py`](benchmarks/audit_rapfi_proofs.py) 看声明后如何按 Rapfi 实际应手走到终局。验证胜证与测试胜证是否断链是两件事，对拍也不代替对所有局面的完备性证明。[证明规则与结构推导](docs/SEARCH_AND_TRAINING.md)

## MCGS 图搜索

- **D4 规范局面与换根**。C++ 把旋转和镜像的等价局面映射到统一坐标，把不同着法顺序到达的同一状态合并到一个 DAG 节点。边单独记录父节点对这手棋的访问。新着成为根后复用可达子图，回收不可达节点。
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
