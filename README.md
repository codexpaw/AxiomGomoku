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

## 原生算杀器（C++23）

`GeniusPastimeSolver` 在自由五子棋局面中搜索指定一方的强制胜法，并以证明树记录攻击着法和对方应手。证明树要求覆盖所有合法防守：显式记录关键分支，其余分支由必防判定、等价归约或已验证的证明复用覆盖。以冲四接双四为例，第一阶段排除防守方抢先成五的可能，再沿唯一有效挡点继续；双四形成后，两种挡点分别对应另一个成五点。主变展示其中一条路径，证明树保留完整的应手依据。静手同样可进入全盘搜索。

```mermaid
flowchart LR
    A["增量棋盘与棋型索引"] --> B["VCF / VCT / 全盘 DFPN"]
    B <--> C["剪枝与等价归约"]
    B --> D["胜证提取"]
    D --> E["跨回合胜证续接"]
```

### 增量棋盘与棋型索引

15×15 棋盘有 572 个连续五格窗口，每个交叉点至多属于 20 个。落子和撤子时，`Impl::change()` 更新穿过该点的窗口，`classify_delta()` 重算受影响的活三及阻断点。四个方向的线型通过含 59,049 项的三进制查找表识别；成五点、未封闭窗口及双方死格均随棋盘增量维护。`ScopedMove` 负责递归试着后的撤销，棋型更新不需要重新遍历全盘。

### 分级搜索与并行 DFPN

`solve()` 根据局面和预算选择搜索阶段，包括只沿冲四推进的 VCF、纳入活三的 VCT、反杀探查、允许部分防守着的 Hidden 搜索，以及纳入静手的全盘 DFPN。VCT 在同一棵搜索树中处理冲四和活三；部分防守节点还会调用短 VCF 探针。实战入口 `solve_play()` 直接进入全盘搜索流程。固定半步数的全宽搜索由 `solve_bounded()` 或 `solve_dfpn(..., defense_moves=-1)` 提供，分别采用直接递归和 DFPN；非负的 `defense_moves` 对应选择性的 Hidden 模式。

进攻方的 OR 节点在任一子节点证胜后即可闭合。防守方的 AND 节点须覆盖所有有效应手，也可由一个反例证伪。证明数（PN）和反证数（DN）用于选择扩展分支和计算递归阈值。

- **静手延迟展开。** 强制着法优先展开，静手按候选桶延迟生成或细分。如果细分不会改变传给子节点的阈值，搜索保留未细分状态。
- **强制链折叠。** 唯一应手可在同一栈帧内连续推进，每段最多 12 个半步。`DfpnDelta` 增量维护最优值、次优值和求和项，减少对子节点的重复遍历。
- **并行调度与置换表。** DRBA v2 按证明方向、分支难度和剩余深度统计证胜、证伪及节点开销，据此调整各线程的分支预算。OR 节点侧重尽早闭合任一分支，AND 节点还考虑未决应手中的瓶颈。工作线程复用棋盘工作区，并用分支租约减少重复搜索。置换表每组含两个 32 字节槽；适用时以 D4 规范坐标复用旋转或镜像局面，终态命中再核对规范棋盘位图。
- **剪枝调度。** `PrunerBandit` 按攻守角色、剩余深度和空位数划分 12 类局面，并记录双三反证、有限时域配对、两类分量判据和三手投影的耗时与命中。低收益判据可暂缓执行，每累计跳过 16 次重新采样。

### 剪枝与等价归约

#### 规则必防与反杀包络

直接成五优先判定。在排除己方立即成五后，对手的单一成五点限定唯一有效挡点；两个不同成五点无法由一次落子同时消除。双三和五半步反杀还会检查守方能否借反冲四夺回先手，以及被迫应手是否改变后续威胁。`tempo_five` 等判据将原杀线及可能改变结论的反击窗口纳入逃逸区，据此排除无法消解反杀的区外静手。

#### 加权势能与连通分量

Erdős–Selfridge 势能为尚未被守方封闭的五连窗口赋权：缺一、二、三子分别为 16、8、4，空窗为 1，成五为 32。攻方落子使相关活窗权重翻倍，守方落子使其经过的攻方窗口权重归零。全盘势能在守方行棋时低于 32，或在攻方行棋时低于 16，即满足证伪条件。分量判据将不共用空位的目标分开处理；局部应对可限定在攻方选中的分量，守方先手则只能分配给一个分量。

`exchange_dead` 将势能判据用于单个攻着：对攻着 `m` 和合法应手 `b` 计算两手后的剩余势能，共同经过两点的窗口按加权后被封闭的状态计入。满足阈值的交换构成排除该攻着的依据。

#### 超图配对、割点与短时域求解

每个活窗尚需占据的空位构成一个超图目标。`exact_pairing_disproof()` 搜索一组互不重叠的空位对，使每个目标至少包含一整对。守方占据攻方所占格的配对点，即可阻止攻方填满相应目标。部分配对则在对攻方有利的假设下缩减未覆盖目标，再计算残差势能。割点归约同样先按对攻方有利的情况赋予其公共连接点；若分解后的目标分量均可防守，原局面也可证伪。

三手投影中的 `three_goal_verdict()` 和 `rank_three_gains()` 共用位集目标族，分别返回判定和可行首着。`ShortGoalSearch` 在适用的四手时域内利用分量与证词支持集缩小应手集合。四、五手的候选过滤还使用直线上空位配对的相位关系。

#### 双边支配、死格与同构小核

双边支配同时比较攻守双方的可达五连目标。满足目标包含关系及续着映射条件时，搜索以代表着替代受支配着。对防守分支，`ProofAlias` 记录代表着，`ProofSwap` 在续证时映射坐标。对双方目标均无贡献的死格保留代表着，以保留落子消耗一个回合的效果。

`solve_small_kernel()` 在适用的短时域内将最多 16 个活跃格映射为位掩码，其余空位用计数表示。`IncidenceKey` 对双方目标的连接结构做规范化，键中包括目标、时域、行棋方和惰性空位信息。缓存命中比较完整的规范目标结构。单调反证缓存还可在新局面对攻方的目标不比旧局面更容易完成，且守方的目标不比原先更难完成时继承已有结论。

#### 证明支持区与分支复用

支持区记录可能改变已证杀线的格点，包括攻击着、阻断点和与反杀相关的窗口。`verified_vcf_replies()` 对 VCF 的关键应手进行核验。`certify_sibling_zone()` 在已证的防守分支上检验其证明能否迁移至其他落点；认证结果可覆盖同层尚未展开的应手，并供共享搜索复用。`VcfLemma` 则以相对坐标保存短 VCF，在其他位置或方向应用时重新验证。

这些机制也减少判据之间的重复：同一范围内，公共封点已被加权封点覆盖；分量势能先排除已经可防守的分量，配对判据再处理剩余分量。支配关系、证明支持区和选择性调度分别处理分支等价、证书适用范围和执行成本。

### 胜证提取与跨回合续接

DFPN 得到候选胜局后，`extract_dfpn_proof()` 在棋盘上复现着法并构造 `ProofNode`。节点记录进攻着、关键防守分支，以及可通过别名复用的应手。`path` 是展示用的主变，`proof` 保存分支证据。置换表不足以重建某个分支时，求解器可继续补证；预算内无法完成提取时，结果保持未决。

`WinningContinuation` 保存当前胜证。`resume()` 按照对手的实际着法定位后续分支，必要时应用坐标映射或重新验证压缩的短杀。续接成功时直接返回下一着，不从头搜，也不按固定主变预先假定对手的选择。只有原有胜证无法续接时才重新求证；重新搜索未决时，不沿用旧的必胜结论。

| 返回值 | 含义 |
| --- | --- |
| `TSS_WIN` | 已证胜；非终局可附带胜证。 |
| `TSS_LOSS` / `TSS_DRAW` | 已证败或已证和；`solve_play(..., prove_loss=True)` 提供双边裁定。 |
| `TSS_NONE` | 所查范围内未证胜；`telemetry.exhaustive_plies` 记录已完成的全宽深度。 |
| `TSS_TIMEOUT` / `TSS_NONE_TIMEOUT` | 搜索未决。 |

### 源码索引

| 文件 | 职责 |
| --- | --- |
| [`gomoku_tactics.h`](csrc/gomoku_tactics.h) · [`gomoku_tactics.cpp`](csrc/gomoku_tactics.cpp) · [`tactics_pybind.cpp`](csrc/tactics_pybind.cpp) | 公共接口、预算、结果与跨回合续证。 |
| [`tactics_board.cpp`](csrc/tactics_board.cpp) · [`tactics_impl.h`](csrc/tactics_impl.h) | 增量棋盘、棋型索引、战术递归和缓存身份校验。 |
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

### 跨轮续训与冻结战术教师

使用同一个检查点目录，每轮沿用同一条命令：

```bash
python run_train.py --mode all --steps 1000000 --port 8899
```

中断后恢复本轮尚未完成的步数、学习率进度和教师版本；只有上一轮完整结束，再次执行命令才会新增一轮。默认在本轮结束后关闭网页服务并释放端口，可用 `--keep-server-after-training` 保留界面。

从第二轮起，主模型使用上一轮结束时可用的 Killer 冠军快照作为冻结教师。首次没有冠军时用最近已训练的 Killer 快照；没有新冠军则复用原教师。同轮内即使产生新冠军也不换权重，下一轮才切换。GPU 环境为 9、15、19 路构建 TensorRT 推理引擎，校验输出和非法着掩码后再缓存；不支持的棋盘尺寸或后端失败时，用同一快照走 PyTorch。实现见 [战术教师](mcgs/tactical_expert.py) 和 [TensorRT 后端](mcgs/tensorrt_expert.py)。

| 搜索位置 | 原生算杀器与网络分工 |
| --- | --- |
| 主模型根节点 | 先尝试续接胜证并检查规则战术；符合条件时启动 100 ms 证明搜索。未决时，冻结教师可提高一个合法候选的先验。 |
| 主模型叶节点 | 保留即时成五和唯一必防等检查；从未决战术叶中按预算选点，批量调用冻结教师，不逐叶运行完整 DFPN。 |
| Killer 自对弈叶节点 | 保留原有短程判断与 21 通道战术编码，用正在训练的 KillerNet 的推理副本评估。它不调用冻结教师，Killer 的训练与晋升机制不因换轮而改变。 |

教师用全局胜势预测、候选策略概率和候选差距作门控，不把任一预测当成逐点胜率或数学证明。它只调一个候选的先验，根节点权重上限为 25%，叶节点为 10%；主模型价值不变，最终落子仍由统一 MCGS 决定。约 20% 的主模型采样对局不使用教师，原生算杀照常运行。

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
