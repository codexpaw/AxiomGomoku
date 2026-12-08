# 发布与复现

## 源码目录与 GitHub

[AxiomGomoku](https://github.com/codexpaw/AxiomGomoku) 的发布源包含根目录配置、许可证、C++ 和 Python 源码、网页资源、CI、文档、测试及基准脚本。维护者可从 Git 检出目录审阅已跟踪文件。运行生成的权重、回放、实验归档、原生二进制与外部题库单独存放。许可证使用随附的 MIT 和 Apache-2.0 文本。

```bash
git status --short
git diff --check
git ls-files
git archive --format=zip --prefix=AxiomGomoku/ HEAD -o AxiomGomoku-src.zip
sha256sum AxiomGomoku-src.zip
```

正式标记版本时可将源码 ZIP 和 SHA-256 放在 GitHub Release。验证结果应记录候选提交、基准来源、线程数和每手预算。GitHub 也会为标签自动生成源码归档。

## Rapfi

训练适配器通过 Gomocup 标准输入输出调用外部进程。使用者从 [Rapfi 官方发布](https://github.com/dotb1ue/rapfi/releases) 安装适合自己系统与 CPU 的引擎，保留它附带的配置与网络，然后给当前项目设置：

```bash
export GOMOKU_RAPFI_EXE="/absolute/path/to/pbrain-rapfi"
```

Rapfi 采用 GPL-3.0。这里随源码发布项目的适配器和上游下载链接。日后如要自行再分发 Rapfi 二进制，按上游许可处理该版本的许可证、声明和对应源代码。模型权重等单独素材也按各自的发布条款处理。 [Rapfi 上游](https://github.com/dotb1ue/rapfi) · [GPLv3 第 6 节](https://gcc.gnu.org/onlinedocs/libstdc%2B%2B/manual/appendix_gpl.html)

## 151 局面测试

1. 从 [Proof Cost Network](https://github.com/tirongwu-5d/proof-cost-network/tree/1bcbcc88e2dc40663ea5c55213d421754b881a46/problems/Gomoku) 取得 `problems/Gomoku` 的 `1.sgf` 至 `77.sgf`。
2. 从 [新增局面来源](https://github.com/fucusy/gomoku-first-move-always-win) 取得提交 `74ea47e6c2e584cce1f6014cda4141a8a70ffbbf` 的 `board2action_from_dir.txt` 与 `manually_added_step_str2move.txt`。两文件放在同一目录，保留上游许可。构建器会核对输入文件的精确哈希。
3. 运行以下命令。复测使用新的输出目录。

```bash
python benchmarks/build_tactical_151.py \
    --pcn /path/to/pcn77 \
    --additional-source /path/to/additional-inputs \
    --output build/positions151

python benchmarks/match_151.py build/positions151 \
    --rapfi "$GOMOKU_RAPFI_EXE" --budget-ms 10 25 100 \
    --seat black --output build/rapfi-first-run
```

训练内的 Killer 后台评估默认读取 `build/positions151`，也可通过 `--killer-eval-suite` 配置。它用同一份清单进行 151 题的换座对局和 Rapfi 防守盲测。 每轮程序另外生成 49 个通过 D8 去重的平衡开局，加入换座对弈。生成开局和随机种子记录在评估结果里。以下协议用于离线算杀引擎对局基准。

对弈协议沿用 DOTS 校准，候选执黑、双方单搜索分片或线程，Rapfi 的协议 `timeout_turn` 比候选高 30 ms。每档从同一批 151 个黑先局面打到成五或满盘，日志保留每手和胜证状态。用于复制实际时间时，应固定引擎二进制、线程数、CPU 和并行任务数。该局面集按战术选择构成，黑方得分适合对照这个测试协议。

## 500 局面对战与 MCGS 结构验证

扩展集保留 151 个原局面的编号和棋谱。新增 349 个局面来自 [lfz084/renju 的固定提交](https://github.com/lfz084/renju/tree/4684063ea750b8ce10a367eb97f79c0c30219c82/puzzle/json)，以 Freestyle 规则对弈。构建器校验 Git 对象、每盘 SGF 哈希与 D4 去重。对弈测试按每档 500 局运行。MCGS 结构验证沿用原 151 局面。

```bash
python benchmarks/build_tactical_500.py build/positions151 build/github-inputs build/positions500 --download
python benchmarks/match_151.py build/positions500 --expected-positions 500 \
    --rapfi "$GOMOKU_RAPFI_EXE" --budget-ms 10 25 100 --output build/rapfi-500
python benchmarks/audit_mcgs_151.py build/positions151 --output build/mcgs-151.csv
```

## ONNX 与规则

训练和网页使用 PyTorch。ONNX 作为可选的 CPU 部署方式，导出主模型的策略和 WDL，每个棋盘尺寸单独导出，batch 维度可变。INT8 是 ONNX Runtime 动态量化的线性算子，浮点模型和量化模型都在导出时与 PyTorch 校验。

```bash
python -m pip install -e '.[onnx]'
gomoku-export-onnx checkpoints/best_model.pt build/gomoku-15.onnx --size 15
gomoku-export-onnx checkpoints/best_model.pt build/gomoku-15-int8.onnx --size 15 --int8

cmake -S . -B build/onnx -DCMAKE_BUILD_TYPE=Release \
    -DGOMOKU_BUILD_PYTHON=OFF -DGOMOKU_ONNX_ROOT=/path/to/onnxruntime-sdk
cmake --build build/onnx --parallel
build/onnx/pbrain-gomoku-tactics --model build/gomoku-15.onnx
```

源代码包提供 Standard、Renju 和 Swap2 的入口与回归测试。训练与战术证明采用 Freestyle。标准和 Renju 的网页入口使用各自规则判断，不调用 Freestyle 必胜证明。ONNX Runtime SDK 由需要原生模型推理的使用者单独安装。
