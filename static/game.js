/**
 * Interactive Gomoku Board Renderer & API Connector.
 * Features:
 * - Canvas 2D Board Rendering with Realistic 3D Stone Shading
 * - Real-time AI Heatmap (Policy Probs) & Ownership Territory Overlay
 * - Live Winrate Bar Gauge & Status Updates
 * - Canvas Multi-Task Training Curves Dashboard
 */

document.addEventListener("DOMContentLoaded", () => {
    const canvas = document.getElementById("gomoku-canvas");
    const ctx = canvas.getContext("2d");

    // Game state
    let boardSize = 15;
    let grid = [];
    let currentPlayer = 1; // 1 = Black, -1 = White
    let humanPlayer = 1;
    let lastMove = null;
    let moveHistory = [];
    let isGameOver = false;
    let positionRevision = 0;

    // AI Overlays
    let policyHeatmap = null;
    let ownershipMap = null;
    let futureOwnershipMaps = null;
    let selectedHorizon = 3; // 0=+2, 1=+4, 2=+8, 3=Terminal
    let nextShapeLocHeatmap = null;
    let killerOverlay = null;
    let pvOverlay = null;
    let hoveredCandidate = null;

    let showHeatmap = true;
    let showOwnership = false;
    let showNextLoc = false;

    // Layout constants
    let cellSize = 36;
    let padding = 30;
    let boardLogicalSize = 564;

    // UI Elements
    const winrateBlackEl = document.getElementById("winrate-black");
    const winrateDrawEl = document.getElementById("winrate-draw");
    const winrateWhiteEl = document.getElementById("winrate-white");
    const winrateDrawLabelEl = document.getElementById("winrate-draw-label");
    const winrateBlackLabelEl = document.getElementById("winrate-black-label");
    const winrateWhiteLabelEl = document.getElementById("winrate-white-label");
    const searchEvaluationEl = document.getElementById("search-evaluation-label");
    const statusBannerEl = document.getElementById("game-status-banner");
    const btnDeepAnalyze = document.getElementById("btn-deep-analyze");
    const analysisResultBox = document.getElementById("analysis-result-box");
    const analysisStatusEl = document.getElementById("analysis-status");
    const analysisPvInfoEl = document.getElementById("analysis-pv-info");
    const analysisTopMovesEl = document.getElementById("analysis-top-moves");

    function resizeCanvas() {
        if (boardSize === 19) {
            cellSize = 28;
        } else if (boardSize === 15) {
            cellSize = 36;
        } else if (boardSize === 11) {
            cellSize = 46;
        } else if (boardSize === 9) {
            cellSize = 52;
        } else {
            cellSize = Math.max(20, Math.floor(520 / Math.max(1, boardSize)));
        }
        padding = 30;
        boardLogicalSize = (boardSize - 1) * cellSize + padding * 2;
        syncBoardResolution();
    }

    function syncBoardResolution() {
        const rect = canvas.getBoundingClientRect();
        // Supersample even on 1x screens and preserve logical coordinates.
        const pixelSize = Math.max(1, Math.ceil((rect.width || boardLogicalSize) *
            Math.max(2, window.devicePixelRatio || 1)));
        if (canvas.width !== pixelSize || canvas.height !== pixelSize) {
            canvas.width = pixelSize;
            canvas.height = pixelSize;
        }
        const scale = pixelSize / boardLogicalSize;
        ctx.setTransform(scale, 0, 0, scale, 0, 0);
    }

    function initBoardGrid() {
        grid = Array(boardSize).fill(0).map(() => Array(boardSize).fill(0));
    }

    // =========================================================================
    // Canvas Board Drawing
    // =========================================================================

    function renderBoard() {
        syncBoardResolution();
        ctx.clearRect(0, 0, boardLogicalSize, boardLogicalSize);

        // 1. Draw Grid Lines
        ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--board-line").trim();
        ctx.lineWidth = 1.5;

        for (let i = 0; i < boardSize; i++) {
            const pos = padding + i * cellSize;

            // Horizontal line
            ctx.beginPath();
            ctx.moveTo(padding, pos);
            ctx.lineTo(padding + (boardSize - 1) * cellSize, pos);
            ctx.stroke();

            // Vertical line
            ctx.beginPath();
            ctx.moveTo(pos, padding);
            ctx.lineTo(pos, padding + (boardSize - 1) * cellSize);
            ctx.stroke();
        }

        ctx.save();
        ctx.fillStyle = "#6d583e";
        ctx.font = canvasFont(11,"Consolas, monospace");
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        for (let i=0; i<boardSize; i++) {
            const pos = padding+i*cellSize;
            ctx.fillText(String.fromCharCode(65+i), pos, padding-15);
            ctx.fillText(String(boardSize-i), padding-16, pos);
        }
        ctx.restore();

        // 2. Draw Star Points (星位)
        let starPoints = [];
        if (boardSize === 19) starPoints = [3, 9, 15];
        else if (boardSize === 15) starPoints = [3, 7, 11];
        else if (boardSize === 9) starPoints = [2, 4, 6];
        else if (boardSize >= 9) starPoints = [Math.floor(boardSize / 2)];

        ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--board-line").trim();
        for (let r of starPoints) {
            for (let c of starPoints) {
                const x = padding + c * cellSize;
                const y = padding + r * cellSize;
                ctx.beginPath();
                ctx.arc(x, y, 4, 0, Math.PI * 2);
                ctx.fill();
            }
        }

        // 3. Draw Multi-Horizon Future Ownership Overlay if enabled
        if (showOwnership) {
            const activeOwn = (futureOwnershipMaps && futureOwnershipMaps[selectedHorizon])
                ? futureOwnershipMaps[selectedHorizon]
                : ownershipMap;
            if (activeOwn) {
                for (let r = 0; r < boardSize; r++) {
                    for (let c = 0; c < boardSize; c++) {
                        const ownVal = (activeOwn && activeOwn[r]) ? (activeOwn[r][c] ?? 0) : 0;
                        const cellVal = (grid && grid[r]) ? (grid[r][c] ?? 0) : 0;
                        if (Math.abs(ownVal) > 0.02 && cellVal === 0) {
                            const x = padding + c * cellSize;
                            const y = padding + r * cellSize;
                            const alpha = Math.min(0.75, Math.max(0.18, Math.abs(ownVal) * 0.7));
                            ctx.fillStyle = ownVal > 0
                                ? `rgba(59, 130, 246, ${alpha})`  // Blue for Black territory
                                : `rgba(239, 68, 68, ${alpha})`;  // Red for White territory
                            ctx.beginPath();
                            ctx.arc(x, y, cellSize * 0.35, 0, Math.PI * 2);
                            ctx.fill();
                        }
                    }
                }
            }
        }

        // 3.5 Draw Next Shape Tactical Focus Location Overlay if enabled (Purple Radar & Reticle)
        if (showNextLoc && nextShapeLocHeatmap) {
            let maxLoc = -Infinity;
            let minLoc = Infinity;
            let maxR = -1, maxC = -1;
            for (let r = 0; r < boardSize; r++) {
                for (let c = 0; c < boardSize; c++) {
                    const cellVal = (grid && grid[r]) ? (grid[r][c] ?? 0) : 0;
                    if (cellVal === 0) {
                        const locVal = (nextShapeLocHeatmap && nextShapeLocHeatmap[r]) ? (nextShapeLocHeatmap[r][c] ?? 0) : 0;
                        if (locVal > maxLoc) {
                            maxLoc = locVal;
                            maxR = r; maxC = c;
                        }
                        if (locVal < minLoc) {
                            minLoc = locVal;
                        }
                    }
                }
            }

            const range = maxLoc - minLoc;
            if (range > 0.005) {
                for (let r = 0; r < boardSize; r++) {
                    for (let c = 0; c < boardSize; c++) {
                        const cellVal = (grid && grid[r]) ? (grid[r][c] ?? 0) : 0;
                        if (cellVal === 0) {
                            const locVal = (nextShapeLocHeatmap && nextShapeLocHeatmap[r]) ? (nextShapeLocHeatmap[r][c] ?? 0) : 0;
                            const relIntensity = (locVal - minLoc) / range;
                            if (relIntensity >= 0.70) {
                                const x = padding + c * cellSize;
                                const y = padding + r * cellSize;
                                const alpha = Math.min(0.85, (relIntensity - 0.70) / 0.30 * 0.85 + 0.15);

                                ctx.save();
                                // Glowing tactical purple aura
                                ctx.fillStyle = `rgba(168, 85, 247, ${alpha * 0.40})`;
                                ctx.beginPath();
                                ctx.arc(x, y, cellSize * 0.44, 0, Math.PI * 2);
                                ctx.fill();

                                // Neon border ring
                                ctx.strokeStyle = `rgba(236, 72, 153, ${alpha})`;
                                ctx.lineWidth = 1.8;
                                ctx.setLineDash([3, 3]);
                                ctx.beginPath();
                                ctx.arc(x, y, cellSize * 0.36, 0, Math.PI * 2);
                                ctx.stroke();
                                ctx.restore();
                            }
                        }
                    }
                }

                // Draw tactical target reticle on the highest focal point
                if (maxR >= 0 && maxC >= 0) {
                    const tx = padding + maxC * cellSize;
                    const ty = padding + maxR * cellSize;
                    ctx.save();
                    ctx.strokeStyle = "#f43f5e";
                    ctx.lineWidth = 2.2;
                    const d = cellSize * 0.30;
                    ctx.beginPath();
                    ctx.moveTo(tx - d, ty - d/2); ctx.lineTo(tx - d, ty - d); ctx.lineTo(tx - d/2, ty - d);
                    ctx.moveTo(tx + d/2, ty - d); ctx.lineTo(tx + d, ty - d); ctx.lineTo(tx + d, ty - d/2);
                    ctx.moveTo(tx - d, ty + d/2); ctx.lineTo(tx - d, ty + d); ctx.lineTo(tx - d/2, ty + d);
                    ctx.moveTo(tx + d/2, ty + d); ctx.lineTo(tx + d, ty + d); ctx.lineTo(tx + d, ty + d/2);
                    ctx.stroke();
                    ctx.restore();
                }
            }
        }

        // 4. Draw AI Candidate Move Heatmap if enabled (KataGo-Style Multi-Candidate Visualization)
        if (showHeatmap && policyHeatmap) {
            let maxProb = 0;
            for (let r = 0; r < boardSize; r++) {
                for (let c = 0; c < boardSize; c++) {
                    const cellVal = (grid && grid[r]) ? (grid[r][c] ?? 0) : 0;
                    const prob = (policyHeatmap && policyHeatmap[r]) ? (policyHeatmap[r][c] ?? 0) : 0;
                    if (cellVal === 0 && prob > maxProb) {
                        maxProb = prob;
                    }
                }
            }

            for (let r = 0; r < boardSize; r++) {
                for (let c = 0; c < boardSize; c++) {
                    const prob = (policyHeatmap && policyHeatmap[r]) ? (policyHeatmap[r][c] ?? 0) : 0;
                    const cellVal = (grid && grid[r]) ? (grid[r][c] ?? 0) : 0;
                    if (prob >= 0.015 && cellVal === 0) {
                        const x = padding + c * cellSize;
                        const y = padding + r * cellSize;
                        const isTop = (prob === maxProb && maxProb > 0.05);

                        ctx.save();
                        if (isTop) {
                            ctx.fillStyle = "rgba(34, 197, 94, 0.85)";  // Emerald Green for Top Choice
                            ctx.strokeStyle = "#ffffff";
                            ctx.lineWidth = 2.0;
                        } else if (prob >= 0.15) {
                            ctx.fillStyle = `rgba(234, 88, 12, ${Math.min(0.85, prob * 1.5 + 0.2)})`; // Orange
                            ctx.lineWidth = 0;
                        } else {
                            ctx.fillStyle = `rgba(59, 130, 246, ${Math.min(0.65, prob * 2.0 + 0.15)})`; // Blue
                            ctx.lineWidth = 0;
                        }

                        ctx.beginPath();
                        ctx.arc(x, y, cellSize * 0.38, 0, Math.PI * 2);
                        ctx.fill();
                        if (isTop) ctx.stroke();

                        // Probability text
                        ctx.fillStyle = "#ffffff";
                        ctx.font = canvasFont(isTop?11:10,"sans-serif",true);
                        ctx.textAlign = "center";
                        ctx.textBaseline = "middle";
                        ctx.fillText(`${(prob * 100).toFixed(0)}%`, x, y);
                        ctx.restore();
                    }
                }
            }
        }

        // 4.5 Draw Killer AI Candidate Threat Overlay if active (Crimson Badges & Reticle)
        if (killerOverlay) {
            const best = killerOverlay.best_move;
            const candidates = Array.isArray(killerOverlay.candidates) ? killerOverlay.candidates : [];
            const samePoint = cand => best && cand?.row === best.row && cand?.col === best.col;
            const bestCandidate = candidates.find(samePoint);
            const legalPolicy = Array.isArray(killerOverlay.legal_policy) ? killerOverlay.legal_policy : null;
            const displayedPolicy = legalPolicy ?? candidates.map(cand => cand && { ...cand, is_tactical: true });
            const badges = displayedPolicy.filter(cand => cand && !samePoint(cand));
            if (best) {
                const bestPolicy = legalPolicy?.find(samePoint);
                badges.push({
                    ...best,
                    prob: bestPolicy?.prob ?? (Number.isFinite(best.prob) ? best.prob : bestCandidate?.prob),
                    is_tactical: bestPolicy?.is_tactical ?? Boolean(bestCandidate)
                });
            }
            badges.forEach(cand => {
                const r = cand.row;
                const c = cand.col;
                if (Number.isInteger(r) && Number.isInteger(c) &&
                    r >= 0 && r < boardSize && c >= 0 && c < boardSize && grid?.[r]?.[c] === 0) {
                    const x = padding + c * cellSize;
                    const y = padding + r * cellSize;
                    const isBest = samePoint(cand);
                    const prob = Number.isFinite(cand.prob) ? Math.min(1, Math.max(0, cand.prob)) : 0;

                    // A positive actual policy entry is always visible. Zero
                    // entries carry no marker unless chosen as the best move.
                    if (!isBest && prob <= 0) {
                        return;
                    }

                    ctx.save();
                    if (isBest) {
                        ctx.fillStyle = "rgba(225, 29, 72, 0.90)"; // Crimson for Best Kill Move
                        ctx.strokeStyle = "#ffffff";
                        ctx.lineWidth = 2.2;
                    } else if (!cand.is_tactical) {
                        ctx.fillStyle = "rgba(37, 99, 235, " + Math.min(0.88, 0.46 + 1.6 * prob) + ")";
                        ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
                        ctx.lineWidth = 1.0;
                    } else {
                        ctx.fillStyle = `rgba(244, 63, 94, ${Math.min(0.85, prob * 1.5 + 0.2)})`; // Rose for candidate threats
                        ctx.strokeStyle = "rgba(255, 255, 255, 0.7)";
                        ctx.lineWidth = 1.0;
                    }

                    ctx.beginPath();
                    ctx.arc(x, y, cellSize * 0.38, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.stroke();

                    // Probability text
                    ctx.fillStyle = "#ffffff";
                    ctx.font = canvasFont(isBest?11:10,"sans-serif",true);
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    const pct = prob > 0 && prob < 0.0001 ? "<0.01%"
                        : (prob >= 0.01 ? (prob * 100).toFixed(0) : (prob * 100).toFixed(2)) + "%";
                    const label = cand.is_tactical ? "杀" : "荐";
                    const txt = isBest ? (prob > 0 ? `${label} ${pct}` : label + "点") : `${pct}`;
                    ctx.fillText(txt, x, y);
                    ctx.restore();
                }
            });
        }

        // 4.6 Draw Principal Variation (PV) Ghost Sequence from /api/analysis
        if (pvOverlay && pvOverlay.length > 0) {
            pvOverlay.forEach(step => {
                const r = step.row;
                const c = step.col;
                const cellVal = (grid && grid[r]) ? (grid[r][c] ?? 0) : 0;
                if (cellVal !== 0) return;
                const x = padding + c * cellSize;
                const y = padding + r * cellSize;
                const rad = cellSize * 0.36;
                ctx.save();
                ctx.fillStyle = step.player === 1 ? "rgba(15, 23, 42, 0.78)" : "rgba(248, 250, 252, 0.85)";
                ctx.strokeStyle = "#f59e0b";
                ctx.lineWidth = 2.0;
                ctx.beginPath();
                ctx.arc(x, y, rad, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();

                ctx.fillStyle = step.player === 1 ? "#f8fafc" : "#0f172a";
                ctx.font = canvasFont(11,"sans-serif",true);
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(`${step.ply}`, x, y);
                ctx.restore();
            });
        }

        // 4.7 Draw Hovered Analysis Candidate Focus Ring
        if (hoveredCandidate) {
            const x = padding + hoveredCandidate.col * cellSize;
            const y = padding + hoveredCandidate.row * cellSize;
            ctx.save();
            ctx.strokeStyle = "#facc15";
            ctx.lineWidth = 3.0;
            ctx.beginPath();
            ctx.arc(x, y, cellSize * 0.44, 0, Math.PI * 2);
            ctx.stroke();
            ctx.restore();
        }

        // 5. Draw Stones with Realistic 3D Gradients (STRICTLY ONLY WHEN val === 1 OR val === -1)
        const radius = cellSize * 0.42;
        for (let r = 0; r < boardSize; r++) {
            for (let c = 0; c < boardSize; c++) {
                const val = (grid && grid[r]) ? grid[r][c] : 0;
                if (val === 1 || val === -1) {
                    const x = padding + c * cellSize;
                    const y = padding + r * cellSize;

                    // Stone shadow
                    ctx.save();
                    ctx.beginPath();
                    ctx.arc(x + 2, y + 3, radius, 0, Math.PI * 2);
                    ctx.fillStyle = "rgba(0, 0, 0, 0.4)";
                    ctx.fill();
                    ctx.restore();

                    // Stone 3D Radial Gradient
                    ctx.beginPath();
                    ctx.arc(x, y, radius, 0, Math.PI * 2);
                    const grad = ctx.createRadialGradient(
                        x - radius * 0.3, y - radius * 0.3, radius * 0.1,
                        x, y, radius
                    );

                    if (val === 1) {
                        // Black Stone
                        grad.addColorStop(0, "#4a5568");
                        grad.addColorStop(1, "#0f172a");
                    } else if (val === -1) {
                        // White Stone
                        grad.addColorStop(0, "#ffffff");
                        grad.addColorStop(1, "#cbd5e1");
                    }

                    ctx.fillStyle = grad;
                    ctx.fill();
                }
            }
        }

        // 6. Draw Last Move Marker
        if (lastMove && Array.isArray(lastMove) && lastMove.length === 2) {
            const [lr, lc] = lastMove;
            if (lr >= 0 && lr < boardSize && lc >= 0 && lc < boardSize) {
                const x = padding + lc * cellSize;
                const y = padding + lr * cellSize;

                ctx.strokeStyle = "#ef4444";
                ctx.lineWidth = 2.5;
                ctx.beginPath();
                ctx.arc(x, y, radius * 0.4, 0, Math.PI * 2);
                ctx.stroke();
            }
        }
    }

    // =========================================================================
    // User Interactions & API Calls
    // =========================================================================

    let isSubmitting = false;
    const playSims = document.getElementById("play-simulations");
    const playPrior = document.getElementById("play-policy-prior");
    let playSettingsSupported = false, playRule = "freestyle";
    const teacherPanel = document.getElementById("play-teacher-settings");
    const teacherToggle = document.getElementById("play-teacher-enabled");
    const teacherStatus = document.getElementById("play-teacher-status");
    const teacherInputs = [
        ["root_cap", "root", 100], ["leaf_cap", "leaf", 100],
        ["win_threshold", "win", 100], ["policy_threshold", "policy", 100],
        ["policy_margin", "margin", 100], ["power", "power", 1],
    ].map(([key, id, scale]) => ({
        key, scale, node: document.getElementById("play-teacher-" + id),
        readout: document.getElementById("play-teacher-" + id + "-value"),
    }));
    let teacherState = null;

    function refreshTeacherSettings(enabled) {
        teacherPanel.hidden = !teacherState;
        if (!teacherState) return;
        const available = enabled && teacherState.native_supported && teacherState.checkpoint_present;
        teacherToggle.disabled = !available;
        for (const {node, readout, scale} of teacherInputs) {
            node.disabled = !(available && teacherToggle.checked);
            readout.textContent = node.value + (scale === 100 ? "%" : "");
        }

        const backend = {tensorrt: "TensorRT", tensorrt_rtx: "TensorRT-RTX", pytorch: "PyTorch"}[teacherState.backend];
        const source = teacherState.source ? " · Killer 第 " + teacherState.source.step + " 步" : "";
        const maxIsZero = teacherInputs.slice(0, 2).every(({node}) => Number(node.value) === 0);
        let status;
        if (!teacherState.native_supported) status = "当前原生扩展不支持算杀教师，请重编译后重启";
        else if (!teacherState.checkpoint_present) status = "未找到 Killer 权重，无法开启";
        else if (teacherToggle.checked && maxIsZero) status = "根和叶的加权上限均为 0，本局不注入教师先验";
        else if (backend) status = teacherToggle.checked
            ? (backend + " 已就绪" + (backend === "PyTorch" ? "（同权重回退）" : "") + source)
            : ("软加权已关 · " + backend + " 已加载" + source);
        else if (teacherState.error) status = "教师加载失败，本局继续用主模型和原生证明";
        else if (!teacherState.cuda) status = "当前使用 CPU；开启后用 PyTorch";
        else if (!teacherState.tensorrt_size) status = "此棋盘尺寸不使用 TensorRT，开启后用 PyTorch";
        else if (!teacherState.runtime_present) status = "未检测到 TensorRT 运行时，开启后用 PyTorch";
        else if (teacherState.cached_plan_present) status = "发现 TensorRT 缓存，开启后核对权重与显卡";
        else status = "检测到 TensorRT 运行时，首次开启后构建引擎";
        if (isSubmitting && teacherToggle.checked && !backend && !maxIsZero && enabled === false
            && teacherState.checkpoint_present && !teacherState.error) {
            status += " · 正在处理";
        }
        teacherStatus.textContent = status;
    }

    function refreshPlaySettings() {
        const isMcts=document.getElementById("btn-ai-mcts").classList.contains("active");
        const enabled=playSettingsSupported&&isMcts&&playRule==="freestyle"&&!isSubmitting;
        playSims.disabled=playPrior.disabled=!enabled;
        refreshTeacherSettings(enabled);
        document.getElementById("play-policy-value").textContent=playPrior.value+"%";
        document.getElementById("play-prior-spatial").textContent="空间先验 "+(100-Number(playPrior.value))+"%";
        document.getElementById("play-settings-status").textContent=!playSettingsSupported?"重启服务后启用":!isMcts||playRule!=="freestyle"?"仅自由规则神经网络对弈使用":"下一次 AI 搜索生效";
    }
    function playSearchPayload() {
        if(!playSettingsSupported)return {};
        const n=Number(playSims.value);
        if(!Number.isInteger(n)||n<1||n>100000)throw new Error("模拟次数必须为 1–100000 的整数");
        const payload = {simulations:n, policy_prior:Number(playPrior.value)/100};
        if (teacherState) {
            payload.teacher = {enabled: teacherToggle.checked};
            for (const {key, node, scale} of teacherInputs) payload.teacher[key] = Number(node.value) / scale;
        }
        return payload;
    }
    playPrior.addEventListener("input",refreshPlaySettings);
    teacherToggle.addEventListener("change", refreshPlaySettings);
    for (const {node} of teacherInputs) node.addEventListener("input", refreshPlaySettings);

    playSims.addEventListener("change",()=>{if(!playSims.checkValidity()){playSims.reportValidity();playSims.value=String(Math.max(1,Math.min(100000,Math.round(Number(playSims.value)||1400))));}});
    canvas.addEventListener("click", async (e) => {
        if (isGameOver || currentPlayer !== humanPlayer || isSubmitting) return;

        const rect = canvas.getBoundingClientRect();
        const scaleX = boardLogicalSize / (rect.width || boardLogicalSize);
        const scaleY = boardLogicalSize / (rect.height || boardLogicalSize);
        const mouseX = (e.clientX - rect.left) * scaleX;
        const mouseY = (e.clientY - rect.top) * scaleY;

        const col = Math.round((mouseX - padding) / cellSize);
        const row = Math.round((mouseY - padding) / cellSize);

        const cellVal = (grid && grid[row]) ? grid[row][col] : null;

        if (row >= 0 && row < boardSize && col >= 0 && col < boardSize && cellVal === 0) {
            isSubmitting = true;
            refreshPlaySettings();
            const buttons=[...document.querySelectorAll(".sidebar .opt-btn,#btn-new-game")];buttons.forEach(b=>b.disabled=true);
            statusBannerEl.innerText = "🤖 AI 思考中...";
            try {
                const resp = await fetch("/api/move", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ row, col, ...playSearchPayload() }),
                });
                const data = await resp.json();
                if (!resp.ok) throw new Error(data.detail || "落子失败");
                handleStateUpdate(data);
            } catch (err) {
                console.error("Move error:", err);
                statusBannerEl.innerText = "⚠️ 网络或操作异常";
            } finally {
                isSubmitting = false; buttons.forEach(b=>b.disabled=false); refreshPlaySettings();
            }
        }
    });

    async function resetGame() {
        if(isSubmitting)return;
        isSubmitting=true;
        refreshPlaySettings();
        const buttons=[...document.querySelectorAll(".sidebar .opt-btn,#btn-new-game")];
        buttons.forEach(b=>b.disabled=true);
        positionRevision+=1;
        const humanColor = document.getElementById("btn-color-black").classList.contains("active") ? "black" : "white";
        const aiMode = document.getElementById("btn-ai-heuristic").classList.contains("active") ? "heuristic" : "mcts";
        statusBannerEl.innerText = "🔄 游戏重置中...";

        try {
            const resp = await fetch("/api/reset", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ size: boardSize, human_color: humanColor, ai_mode: aiMode, ...playSearchPayload() }),
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.detail || "重置失败");
            handleStateUpdate(data);
        } catch (err) {
            console.error("Reset error:", err);
            statusBannerEl.textContent=err.message;
            try{const resp=await fetch("/api/state");if(resp.ok)handleStateUpdate(await resp.json());}catch(_){}
        } finally {isSubmitting=false;buttons.forEach(b=>b.disabled=false);refreshPlaySettings();}
    }

    function updateWinrateBar(wdlBlack, fallbackWinrate) {
        let blackPct = 50;
        let drawPct = 0;
        let whitePct = 50;
        if (wdlBlack && typeof wdlBlack.win === "number" && typeof wdlBlack.loss === "number") {
            const rawWin = Math.max(0, wdlBlack.win);
            const rawDraw = Math.max(0, wdlBlack.draw || 0);
            const rawLoss = Math.max(0, wdlBlack.loss);
            const sum = rawWin + rawDraw + rawLoss;
            if (sum > 1e-6) {
                blackPct = rawWin * 100 / sum;
                drawPct = rawDraw * 100 / sum;
                whitePct = rawLoss * 100 / sum;
            }
        } else if (typeof fallbackWinrate === "number") {
            blackPct = 50 * (1 + Math.max(-1, Math.min(1, fallbackWinrate)));
            whitePct = 100 - blackPct;
        }
        winrateBlackEl.style.width = `${blackPct}%`;
        winrateBlackEl.innerText = blackPct >= 10 ? `${blackPct.toFixed(1)}%` : "";
        if (winrateDrawEl) {
            winrateDrawEl.style.display = drawPct > 0 ? "flex" : "none";
            winrateDrawEl.style.width = `${drawPct}%`;
            winrateDrawEl.innerText = drawPct >= 10 ? `${drawPct.toFixed(1)}%` : "";
        }
        if (winrateDrawLabelEl) {
            winrateDrawLabelEl.innerText = `⚖️ 和棋 ${drawPct.toFixed(2)}%`;
        }
        winrateWhiteEl.style.width = `${whitePct}%`;
        winrateWhiteEl.innerText = whitePct >= 10 ? `${whitePct.toFixed(1)}%` : "";
        if (winrateBlackLabelEl) winrateBlackLabelEl.innerText = `⚫ 黑胜 ${blackPct.toFixed(2)}%`;
        if (winrateWhiteLabelEl) winrateWhiteLabelEl.innerText = `⚪ 白胜 ${whitePct.toFixed(2)}%`;
    }

    function updateSearchEvaluation(value, label) {
        if (!searchEvaluationEl) return;
        searchEvaluationEl.hidden = !Number.isFinite(value);
        searchEvaluationEl.innerText = searchEvaluationEl.hidden ? "" : `${label}（黑方 Q）${value >= 0 ? "+" : ""}${value.toFixed(3)}`;
    }

    function handleStateUpdate(data) {
        if (!data || !data.board) return;
        positionRevision += 1;
        const newSize = Number(data.size) || data.board.length;
        boardSize = newSize;
        grid = data.board;
        currentPlayer = data.current_player;
        humanPlayer = data.human_player;
        document.getElementById("btn-color-black").classList.toggle("active", humanPlayer === 1);
        document.getElementById("btn-color-white").classList.toggle("active", humanPlayer === -1);
        if (data.ai_mode) {
            document.getElementById("btn-ai-mcts").classList.toggle("active", data.ai_mode === "mcts");
            document.getElementById("btn-ai-heuristic").classList.toggle("active", data.ai_mode === "heuristic");
        }
        playRule=data.rule||"freestyle";
        playSettingsSupported=Boolean(data.play_search);
        if(playSettingsSupported){
            playSims.value=String(data.play_search.simulations);
            playPrior.value=String(Math.round(data.play_search.policy_prior*100));
        }
        teacherState = data.play_search?.teacher || null;
        if (teacherState) {
            teacherToggle.checked = Boolean(teacherState.enabled);
            for (const {key, node, scale} of teacherInputs) {
                node.value = String(Math.round(teacherState[key] * scale * 10) / 10);
            }
        }
        refreshPlaySettings();
        lastMove = data.last_move;
        moveHistory = Array.isArray(data.move_history) ? data.move_history : [];
        isGameOver = Boolean(data.is_game_over);
        refreshKillerButton();
        document.getElementById("board-size-label").textContent = boardSize+" × "+boardSize;
        document.getElementById("move-count-label").textContent = moveHistory.length+" 手";
        const history = document.getElementById("move-history-list");
        history.replaceChildren();
        if (!moveHistory.length) history.textContent = "尚未落子";
        for (let i=0; i<moveHistory.length; i+=2) {
            const row=document.createElement("div"); row.className="move-pair";
            const num=document.createElement("span"); num.textContent=String(i/2+1).padStart(2,"0");
            row.append(num);
            for(const m of moveHistory.slice(i,i+2)){
                const cell=document.createElement("b");
                cell.textContent=Array.isArray(m)?formatCoord(m[0],m[1]):"—";
                row.append(cell);
            }
            history.append(row);
        }
        history.scrollTop=history.scrollHeight;
        killerOverlay = null;
        pvOverlay = null;
        hoveredCandidate = null;
        if (killerResultBox) killerResultBox.style.display = "none";
        if (analysisResultBox) analysisResultBox.style.display = "none";

        // Process AI analysis payload or reset overlays:
        // Always prioritize the CURRENT board state's real-time candidate policy for the next move
        const rawHeatmap = data.policy_heatmap || (data.ai_move_info && data.ai_move_info.policy_heatmap) || null;
        const rawOwnership = data.ownership || (data.ai_move_info && data.ai_move_info.ownership) || null;
        const rawWdl = data.wdl_black || (data.ai_move_info && data.ai_move_info.wdl_black) || null;
        const rawWinrate = data.winrate ?? 0.0;
        updateSearchEvaluation(data.ai_move_info?.search_value_black, "上手搜索");

        if (rawHeatmap || rawWdl) {
            policyHeatmap = rawHeatmap;
            ownershipMap = rawOwnership;
            updateWinrateBar(rawWdl, rawWinrate);
        } else {
            policyHeatmap = null;
            ownershipMap = null;
            updateWinrateBar(null, 0.0);
        }

        // Multi-Task Head Outputs
        futureOwnershipMaps = data.future_ownership_maps || (data.ai_move_info && data.ai_move_info.future_ownership_maps) || null;
        nextShapeLocHeatmap = data.next_shape_loc_heatmap || (data.ai_move_info && data.ai_move_info.next_shape_loc_heatmap) || null;
        // Update status banner
        const aiName = (data.ai_move_info && data.ai_move_info.ai_type) ||
                       (document.getElementById("btn-ai-mcts").classList.contains("active") ? "🧠 神经网络 MCTS" : "🏆 RAPFI25 引擎 (0.5s)");
        if (isGameOver) {
            if (data.winner === 1) {
                statusBannerEl.innerText = `🎉 游戏结束：黑方获胜！ [${aiName}]`;
            } else if (data.winner === -1) {
                statusBannerEl.innerText = `🎉 游戏结束：白方获胜！ [${aiName}]`;
            } else {
                statusBannerEl.innerText = `🤝 游戏结束：双方平局！ [${aiName}]`;
            }
        } else {
            statusBannerEl.innerText = currentPlayer === humanPlayer ? `👉 轮到您落子 [对手: ${aiName}]` : `🤖 AI 思考中 [${aiName}]...`;
        }

        updateSizeButtons(boardSize);
        resizeCanvas();
        renderBoard();
    }
    function updateSizeButtons(activeSize) {
        [9, 15, 19].forEach(sz => {
            const btn = document.getElementById(`btn-size-${sz}`);
            if (btn) {
                if (sz === activeSize) btn.classList.add("active");
                else btn.classList.remove("active");
            }
        });
    }

    [9, 15, 19].forEach(sz => {
        const btn = document.getElementById(`btn-size-${sz}`);
        if (btn) {
            btn.addEventListener("click", () => {
                if(isSubmitting)return;
                updateSizeButtons(sz);
                boardSize = sz;
                initBoardGrid();
                resizeCanvas();
                resetGame();
            });
        }
    });

    document.getElementById("btn-color-black").addEventListener("click", (e) => {
        if(isSubmitting)return;
        document.getElementById("btn-color-white").classList.remove("active");
        e.target.classList.add("active");
        resetGame();
    });

    document.getElementById("btn-color-white").addEventListener("click", (e) => {
        if(isSubmitting)return;
        document.getElementById("btn-color-black").classList.remove("active");
        e.target.classList.add("active");
        resetGame();
    });

    document.getElementById("btn-ai-heuristic").addEventListener("click", (e) => {
        if(isSubmitting)return;
        document.getElementById("btn-ai-mcts").classList.remove("active");
        e.target.classList.add("active");
        resetGame();
    });

    document.getElementById("btn-ai-mcts").addEventListener("click", (e) => {
        if(isSubmitting)return;
        document.getElementById("btn-ai-heuristic").classList.remove("active");
        e.target.classList.add("active");
        resetGame();
    });

    document.getElementById("btn-new-game").addEventListener("click", () => {
        if(isSubmitting)return;
        initBoardGrid();
        resizeCanvas();
        resetGame();
    });

    document.getElementById("toggle-heatmap").addEventListener("change", (e) => {
        showHeatmap = e.target.checked;
        renderBoard();
    });

    document.getElementById("toggle-ownership").addEventListener("change", (e) => {
        showOwnership = e.target.checked;
        const row = document.getElementById("horizon-selector-row");
        if (row) row.style.display = showOwnership ? "flex" : "none";
        renderBoard();
    });

    [0, 1, 2, 3].forEach(h => {
        const btn = document.getElementById(`btn-horizon-${h}`);
        if (btn) {
            btn.addEventListener("click", () => {
                [0, 1, 2, 3].forEach(i => document.getElementById(`btn-horizon-${i}`)?.classList.remove("active"));
                btn.classList.add("active");
                selectedHorizon = h;
                renderBoard();
            });
        }
    });

    const toggleNextLoc = document.getElementById("toggle-next-loc");
    if (toggleNextLoc) {
        toggleNextLoc.addEventListener("change", (e) => {
            showNextLoc = e.target.checked;
            renderBoard();
        });
    }

    // Deep MCGS Graph Analysis Trigger (/api/analysis)
    function formatCoord(r, c) {
        return `${String.fromCharCode(65 + c)}${boardSize - r}`;
    }

    const simsSelect=document.getElementById("analysis-sims");
    const analysisButtonLabel=()=>`全图分析 · ${simsSelect.value} sims`;
    simsSelect.addEventListener("change",()=>{if(!btnDeepAnalyze.disabled)btnDeepAnalyze.textContent=analysisButtonLabel();});
    document.getElementById("btn-copy-record").addEventListener("click",async(e)=>{
        const btn=e.currentTarget;
        const record=moveHistory.map((m,i)=>`${i+1}. ${formatCoord(m[0],m[1])}`).join(" ");
        try{await navigator.clipboard.writeText(record);btn.textContent="已复制";}catch(_){btn.textContent="复制失败";}
        setTimeout(()=>btn.textContent="复制棋谱",1400);
    });
    if (btnDeepAnalyze) {
        btnDeepAnalyze.addEventListener("click", async () => {
            const analyzedRevision = positionRevision;
            btnDeepAnalyze.disabled = true;
            const simulations=Number(simsSelect.value);
            btnDeepAnalyze.innerText = `分析中 · ${simulations} sims…`;
            try {
                const resp = await fetch("/api/analysis", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ size: boardSize, moves: moveHistory, simulations }),
                });
                const data = await resp.json();
                if (analyzedRevision !== positionRevision) return;
                if (!resp.ok) throw new Error(data.detail || "Analysis failed");

                if (data.wdl_black) updateWinrateBar(data.wdl_black, data.winrate);
                updateSearchEvaluation(data.search_value_black ?? (data.player * data.value), "当前局面搜索");
                if (data.policy_heatmap) policyHeatmap = data.policy_heatmap;
                if (data.future_ownership_maps) futureOwnershipMaps = data.future_ownership_maps;
                if (data.next_shape_loc_heatmap) nextShapeLocHeatmap = data.next_shape_loc_heatmap;

                const statusMap = {
                    PROVEN_WIN: `⚡ 证毕必胜 (${data.endInPly} 步杀)`,
                    PROVEN_LOSS: `💀 证毕必败 (${data.endInPly} 步负)`,
                    PROVEN_DRAW: `🤝 证毕必和 (${data.endInPly} 步)`,
                    UNKNOWN: `未证（行动方 Q=${(data.value ?? 0).toFixed(3)}）`,
                };
                analysisResultBox.style.display = "block";
                analysisStatusEl.innerText = `状态: ${statusMap[data.status] || data.status || "终局"}`;

                const pv = Array.isArray(data.pv) ? data.pv : [];
                let p = data.player || currentPlayer;
                pvOverlay = pv.slice(0, 10).map(([r, c], idx) => {
                    const item = { row: r, col: c, ply: idx + 1, player: p };
                    p = -p;
                    return item;
                });
                analysisPvInfoEl.innerText = pv.length > 0
                    ? `主变 PV: ${pv.slice(0, 10).map(([r, c]) => formatCoord(r, c)).join(" → ")}`
                    : "主变 PV: 无";

                analysisTopMovesEl.innerHTML = "";
                (data.moves || []).slice(0, 5).forEach(item => {
                    const [r, c] = item.move;
                    const rowDiv = document.createElement("div");
                    rowDiv.className = "candidate-row";
                    rowDiv.innerHTML = `<span><strong>${formatCoord(r, c)}</strong> (P=${(item.prior * 100).toFixed(1)}%)</span><span>边:${item.edgeVisits} / 共享:${item.visits} | Q:${item.value.toFixed(3)}</span>`;
                    rowDiv.addEventListener("mouseenter", () => {
                        hoveredCandidate = { row: r, col: c };
                        renderBoard();
                    });
                    rowDiv.addEventListener("mouseleave", () => {
                        hoveredCandidate = null;
                        renderBoard();
                    });
                    analysisTopMovesEl.appendChild(rowDiv);
                });
                renderBoard();
            } catch (err) {
                if (analyzedRevision !== positionRevision) return;
                console.error("Deep analysis failed:", err);
                if (analysisResultBox) {
                    analysisResultBox.style.display = "block";
                    analysisStatusEl.innerText = `⚠️ 分析失败: ${err.message}`;
                }
            } finally {
                btnDeepAnalyze.disabled = false;
                btnDeepAnalyze.innerText = analysisButtonLabel();
            }
        });
    }

    // Killer AI DIY Solver Trigger
    const btnKillerSolve = document.getElementById("btn-killer-solve");
    const killerResultBox = document.getElementById("killer-result-box");
    const kPWin = document.getElementById("k-p-win");
    const kPLoss = document.getElementById("k-p-loss");
    const kPNone = document.getElementById("k-p-none");
    const killerBestInfo = document.getElementById("killer-best-info");
    const killerTimingInfo = document.getElementById("killer-timing-info");

    let killerSearchPending = false;
    function refreshKillerButton() {
        if (!btnKillerSolve) return;
        btnKillerSolve.disabled = isGameOver || killerSearchPending;
        btnKillerSolve.innerText = isGameOver ? "对局已结束" :
            (killerSearchPending ? "⏳ 正在进行 1400 模拟子空间深搜..." : "战术搜索 · 1400 sims");
    }

    if (btnKillerSolve) {
        btnKillerSolve.addEventListener("click", async () => {
            if (isGameOver || killerSearchPending) return;
            const analyzedRevision = positionRevision;
            killerSearchPending = true;
            refreshKillerButton();
            try {
                const resp = await fetch("/api/killer_solve", { method: "POST" });
                const data = await resp.json();
                if (analyzedRevision !== positionRevision) return;
                if (resp.ok && data.status === "terminal") {
                    isGameOver = true;
                    killerOverlay = null;
                    kPWin.innerText = kPLoss.innerText = kPNone.innerText = "";
                    killerBestInfo.innerText = data.winner === 0 ? "对局已结束：和棋" :
                        (data.winner === 1 ? "对局已结束：黑胜" : "对局已结束：白胜");
                    killerTimingInfo.innerText = "";
                    killerResultBox.style.display = "block";
                    renderBoard();
                    return;
                }
                if (!resp.ok || data.status !== "success") throw new Error(data.detail || data.message || "战术搜索失败");
                if (data.status === "success") {
                    const candidates = Array.isArray(data.candidates) ? data.candidates : [];
                    killerOverlay = { candidates, legal_policy: data.legal_policy, best_move: data.best_move };
                    renderBoard();

                    killerResultBox.style.display = "block";
                    const w = Math.round(data.outcome_probs.win * 100);
                    const l = Math.round(data.outcome_probs.loss * 100);
                    const n = Math.round(data.outcome_probs.none * 100);

                    kPWin.innerText = `必胜: ${w}%`;
                    kPLoss.innerText = `必败: ${l}%`;
                    kPNone.innerText = `无解: ${n}%`;

                    if (data.best_move) {
                        killerBestInfo.innerText = `🎯 推荐落点: 行 ${data.best_move.row + 1}, 列 ${data.best_move.col + 1} (候选共 ${candidates.length} 点)`;
                    } else {
                        killerBestInfo.innerText = `🎯 推荐落点: 无`;
                    }
                    killerTimingInfo.innerText = `⚡ 搜索耗时: ${data.search_time_ms} ms (1400 模拟 | ${data.is_immediate_win ? '⚡ 瞬态绝杀' : 'DAG 图搜索'})`;
                }
            } catch (err) {
                console.error("Killer solve failed:", err);
                if (analyzedRevision === positionRevision) { killerResultBox.style.display="block"; killerBestInfo.textContent=err.message; killerTimingInfo.textContent=""; }
            } finally {
                killerSearchPending = false;
                refreshKillerButton();
            }
        });
    }

    // Navigation Tabs
    const tabGame = document.getElementById("btn-tab-game");
    const tabDashboard = document.getElementById("btn-tab-dashboard");
    const viewGame = document.getElementById("view-game");
    const viewDashboard = document.getElementById("view-dashboard");

    let dashboardInterval = null;

    tabGame.addEventListener("click", () => {
        tabDashboard.classList.remove("active");
        tabGame.classList.add("active");
        viewDashboard.classList.remove("active");
        viewGame.classList.add("active");
        if (dashboardInterval) {
            clearInterval(dashboardInterval);
            dashboardInterval = null;
        }
    });

    tabDashboard.addEventListener("click", () => {
        tabGame.classList.remove("active");
        tabDashboard.classList.add("active");
        viewGame.classList.remove("active");
        viewDashboard.classList.add("active");
        loadTrainingMetrics();
        if (!dashboardInterval) {
            dashboardInterval = setInterval(loadTrainingMetrics, 3000);
        }
    });

    // =========================================================================
    // =========================================================================
    // Training Dashboard Chart.js Integration (6 Dedicated Charts)
    // =========================================================================
    // Fixed-frame, dependency-free charts. Data refreshes never recreate DOM or alter layout.
    const specs = [
        ["chart-policy-loss",false,[["策略","policy_loss","#257da7"]],false],
        ["chart-value-own-loss",false,[["WDL","value_loss","#258c72"],["领地","ownership_loss","#c78b35"]],false],
        ["chart-aux-losses",false,[["战术焦点","next_shape_loc_loss","#269bb0"]],false],
        ["chart-winrate",false,[["Rapfi","arena_winrate_bot","#587bc9"],["历史冠军","arena_winrate_champ","#269b77"]],true],
        ["chart-killer-loss",true,[["总损失","loss_total","#cd5e70"],["分类","loss_outcome","#c78b35"],["策略","loss_policy","#9473cf"]],false],
        ["chart-killer-acc",true,[["分类准确率","outcome_acc","#258c72"],["选点准确率","policy_acc","#269bb0"]],true]
    ];
    const charts = specs.map(([id,killer,series,percent])=>{
        const el=document.getElementById(id), legend=document.getElementById(id+"-legend");
        const chart={el,series,killer,percent,rows:[],hidden:new Set(),hover:null};
        series.forEach(([name,key,color])=>{
            const btn=document.createElement("button"), dot=document.createElement("i");
            dot.style.setProperty("--series",color); btn.append(dot,document.createTextNode(name));
            btn.type="button";btn.setAttribute("aria-pressed","true");
            btn.onclick=()=>{chart.hidden.has(key)?chart.hidden.delete(key):chart.hidden.add(key);
                btn.setAttribute("aria-pressed",String(!chart.hidden.has(key)));draw(chart);};
            legend.append(btn);
        });
        el.addEventListener("pointermove",e=>{chart.hover=e.clientX-el.getBoundingClientRect().left;draw(chart);});
        el.addEventListener("pointerleave",()=>{chart.hover=null;draw(chart);});
        new ResizeObserver(()=>draw(chart)).observe(el.parentElement);
        return chart;
    });
    function value(row,key,percent){
        const v=row[key] ?? (key==="arena_winrate_bot"?row.arena_winrate:null);
        return typeof v==="number"&&Number.isFinite(v)?v*(percent?100:1):null;
    }
    function brighten(hex){return "#"+[1,3,5].map(i=>Math.round(parseInt(hex.slice(i,i+2),16)*.72+255*.28).toString(16).padStart(2,"0")).join("");}
    function draw(c){
        const box=c.el.getBoundingClientRect(),w=box.width,h=box.height;
        if(w<40||h<40)return;
        const dpr=Math.min(2,window.devicePixelRatio||1);
        const pw=Math.round(w*dpr),ph=Math.round(h*dpr);
        if(c.el.width!==pw||c.el.height!==ph){c.el.width=pw;c.el.height=ph;}
        const g=c.el.getContext("2d");g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h);
        const css=getComputedStyle(document.documentElement), axis=css.getPropertyValue("--axis"),gridColor=css.getPropertyValue("--grid");
        const l=44,r=w-14,t=15,b=h-32,rows=c.rows;
        const active=c.series.filter(([,key])=>!c.hidden.has(key));
        let lo=Infinity,hi=-Infinity;
        for(const row of rows) for(const [,key] of active){const v=value(row,key,c.percent);if(v!==null){lo=Math.min(lo,v);hi=Math.max(hi,v);}}
        if(c.percent){lo=0;hi=100;}else if(!Number.isFinite(lo)){lo=0;hi=1;}else{const pad=Math.max((hi-lo)*.08,Math.abs(hi)*.015,.001);lo=Math.max(0,lo-pad);hi+=pad;}
        const minStep=rows.length?rows[0].step:0,maxStep=rows.length?rows.at(-1).step:1;
        const x=step=>l+(step-minStep)/Math.max(1,maxStep-minStep)*(r-l),y=v=>b-(v-lo)/(hi-lo)*(b-t);
        g.font=canvasFont(10,"Consolas, monospace");g.fillStyle=axis;g.strokeStyle=gridColor;g.lineWidth=1;
        for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4,yy=y(v);g.beginPath();g.moveTo(l,yy);g.lineTo(r,yy);g.stroke();g.textAlign="right";g.textBaseline="middle";g.fillText(c.percent?v.toFixed(0)+"%":v.toFixed(2),l-6,yy);}
        for(let i=0;i<=4;i++){const step=minStep+(maxStep-minStep)*i/4,xx=l+(r-l)*i/4;g.textAlign=i===0?"left":i===4?"right":"center";g.textBaseline="top";g.fillText(Math.round(step).toLocaleString(),xx,b+9);}
        if(!rows.length){g.textAlign="center";g.fillText("等待训练数据",w/2,h/2);return;}
        g.save();g.beginPath();g.rect(l,t,r-l,b-t);g.clip();
        for(const [,key,color] of active){
            // Preserve the original samples; no smoothing that could invent extrema.
            g.beginPath();let started=false;for(const row of rows){const v=value(row,key,c.percent);if(v===null){started=false;continue;}const xx=x(row.step),yy=y(v);if(started)g.lineTo(xx,yy);else{g.moveTo(xx,yy);started=true;}}
            const ink=document.documentElement.dataset.theme==="dark"?brighten(color):color;
            g.strokeStyle=ink;g.lineJoin="round";g.lineCap="round";g.lineWidth=4;g.globalAlpha=.18;g.shadowColor=ink;g.shadowBlur=7;g.stroke();
            g.shadowBlur=0;g.globalAlpha=1;g.lineWidth=1.65;g.stroke();
            const last=rows.at(-1),v=value(last,key,c.percent);if(v!==null){g.beginPath();g.arc(x(last.step),y(v),3,0,Math.PI*2);g.fillStyle=ink;g.fill();}
        }
        g.restore();
        if(c.hover!==null&&c.hover>=l&&c.hover<=r){
            const target=minStep+(maxStep-minStep)*(c.hover-l)/(r-l);
            let left=0,right=rows.length-1;while(left<right){const mid=(left+right)>>1;if(rows[mid].step<target)left=mid+1;else right=mid;}
            const row=left>0&&Math.abs(rows[left-1].step-target)<Math.abs(rows[left].step-target)?rows[left-1]:rows[left],xx=x(row.step);
            g.strokeStyle=axis;g.setLineDash([3,3]);g.beginPath();g.moveTo(xx,t);g.lineTo(xx,b);g.stroke();g.setLineDash([]);
            const labels=["Step "+row.step,...active.map(([name,key])=>{const v=value(row,key,c.percent);return name+"  "+(v===null?"—":v.toFixed(3)+(c.percent?"%":""));})];
            g.font=canvasFont(11,"Consolas, monospace");const tw=Math.max(...labels.map(a=>g.measureText(a).width))+18,th=labels.length*17+12;
            const tx=Math.max(2,Math.min(r-tw,xx+8)),ty=t+5;g.fillStyle=css.getPropertyValue("--card-bg");g.strokeStyle=gridColor;g.fillRect(tx,ty,tw,th);g.strokeRect(tx,ty,tw,th);g.fillStyle=css.getPropertyValue("--text-main");g.textAlign="left";g.textBaseline="top";labels.forEach((a,i)=>g.fillText(a,tx+9,ty+6+17*i));
        }
    }
    let metricsBusy=false;
    async function loadTrainingMetrics(){
        if(metricsBusy)return;metricsBusy=true;
        try{
            const responses=await Promise.all([fetch("/api/metrics",{cache:"no-store"}),fetch("/api/killer_metrics",{cache:"no-store"})]);
            if(responses.some(r=>!r.ok))throw new Error("HTTP error");
            const [main,killer]=await Promise.all(responses.map(r=>r.json()));
            const clean=rows=>Array.isArray(rows)?rows.filter(r=>Number.isFinite(r.step)).sort((a,b)=>a.step-b.step):[];
            const m=clean(main),k=clean(killer);
            for(const c of charts){c.rows=c.killer?k:m;draw(c);}
            const metric=(id,v,loss=false)=>document.getElementById(id).textContent=Number.isFinite(v)?(loss?v.toFixed(4):v.toLocaleString()):"—";
            metric("metric-main-step",m.at(-1)?.step);metric("metric-killer-step",k.at(-1)?.step);
            metric("metric-main-loss",m.at(-1)?.policy_loss,true);metric("metric-killer-loss",k.at(-1)?.loss_total,true);
            document.getElementById("metrics-status").textContent="实时同步 · "+new Date().toLocaleTimeString();
        }catch(err){document.getElementById("metrics-status").textContent="连接异常 · 保留上次数据";console.error(err);}
        finally{metricsBusy=false;}
    }
    const themeButton=document.getElementById("theme-toggle");
    const fontFamily = document.getElementById("ui-font-family");
    const fontScale = document.getElementById("ui-font-scale");
    const fontValue = document.getElementById("ui-font-value");
    const fontStyles = {classic:null,sans:'"Segoe UI","Microsoft YaHei UI",sans-serif',serif:'"Songti SC","SimSun",Georgia,serif',mono:'"Cascadia Mono",Consolas,monospace'};
    let typographyScale = 1, typographyStyle = "classic";
    function canvasFont(size, fallback, bold=false) {
        return (bold ? "bold " : "") + (size * typographyScale) + "px " + (fontStyles[typographyStyle] || fallback);
    }
    function updateTypography(style, percent, save=true) {
        typographyStyle = Object.hasOwn(fontStyles,style) ? style : "classic";
        const parsed=Number(percent);
        const value=Number.isFinite(parsed)?Math.max(85,Math.min(125,Math.round(parsed/5)*5)):100;
        typographyScale=value/100;
        document.documentElement.dataset.fontStyle=typographyStyle;
        document.documentElement.style.setProperty("--font-scale",String(typographyScale));
        fontFamily.value=typographyStyle; fontScale.value=String(value); fontValue.textContent=value+"%";
        if(save)try{localStorage.setItem("axiom-font-style",typographyStyle);localStorage.setItem("axiom-font-scale",String(value));}catch(_){}
        if(grid.length)renderBoard();
        charts.forEach(draw);
    }
    fontFamily.addEventListener("change",()=>updateTypography(fontFamily.value,fontScale.value));
    fontScale.addEventListener("input",()=>updateTypography(fontFamily.value,fontScale.value));
    document.getElementById("ui-font-reset").addEventListener("click",()=>updateTypography("classic",100));
    try{updateTypography(localStorage.getItem("axiom-font-style")||"classic",localStorage.getItem("axiom-font-scale")||100,false);}catch(_){updateTypography("classic",100,false);}
    function applyTheme(dark){
        document.documentElement.dataset.theme=dark?"dark":"light";
        try{localStorage.setItem("axiom-theme",dark?"dark":"light");}catch(_){}
        document.getElementById("theme-name").textContent=dark?"象牙":"墨色";
        themeButton.setAttribute("aria-label",dark?"切换至象牙主题":"切换至墨色主题");
        renderBoard();charts.forEach(draw);
    }
    let changingTheme=false;
    themeButton.addEventListener("click",async e=>{
        if(changingTheme)return;
        const dark=document.documentElement.dataset.theme!=="dark";
        if(!document.startViewTransition||matchMedia("(prefers-reduced-motion: reduce)").matches){applyTheme(dark);return;}
        changingTheme=true;
        const rect=themeButton.getBoundingClientRect(),x=e.detail?e.clientX:rect.left+rect.width/2,y=e.detail?e.clientY:rect.top+rect.height/2;
        const radius=Math.hypot(Math.max(x,innerWidth-x),Math.max(y,innerHeight-y));
        try{const transition=document.startViewTransition(()=>applyTheme(dark));await transition.ready;
            document.documentElement.animate({clipPath:[`circle(0px at ${x}px ${y}px)`,`circle(${radius}px at ${x}px ${y}px)`]},
                {duration:420,easing:"cubic-bezier(.2,.7,.2,1)",pseudoElement:"::view-transition-new(root)"});
            await transition.finished;
        }catch(_){applyTheme(dark);}finally{changingTheme=false;}
    });
    initBoardGrid();
    applyTheme(document.documentElement.dataset.theme==="dark");

    // Start
    initBoardGrid();
    resizeCanvas();
    renderBoard();
    new ResizeObserver(() => renderBoard()).observe(canvas);
    window.addEventListener("resize", renderBoard);
    fetch("/api/state").then(resp => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return resp.json();
    }).then(handleStateUpdate).catch(err => { console.error("State load failed:", err); statusBannerEl.textContent="连接引擎失败："+err.message; });
});
