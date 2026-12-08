# Third-party notices

The original code in this release is offered under MIT OR Apache-2.0. The
source package contains the project's own Gomocup subprocess adapter. Rapfi
itself is an external engine under GPL-3.0, with its own release assets and
upstream notices. Obtain Rapfi and its network files from its upstream
release. [Upstream repository](https://github.com/dotb1ue/rapfi) ·
[Releases](https://github.com/dotb1ue/rapfi/releases)

Benchmark inputs are supplied separately. The original 77 positions are
from the Proof Cost Network paper repository, and the additional 74 were
selected from Qiang Chen's MIT-licensed project at the revision recorded in
the benchmark. Local puzzle banks, prior runs, checkpoints and engine
binaries are outside the source package.
[Proof Cost Network](https://github.com/tirongwu-5d/proof-cost-network) ·
[Additional positions and upstream license](https://github.com/fucusy/gomoku-first-move-always-win)

The 500-position audit uses 349 additional setups from the pinned [lfz084/renju source](https://github.com/lfz084/renju/tree/4684063ea750b8ce10a367eb97f79c0c30219c82/puzzle/json). The upstream puzzle files are downloaded separately.

PyTorch, NumPy, FastAPI, Uvicorn, FlashAttention and optional ONNX Runtime
are installed separately and retain their own licenses. The web dashboard
can load Chart.js from jsDelivr.
