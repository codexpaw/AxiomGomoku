/**
 * Interactive Gomoku Board Renderer & API Connector.
 * Features:
 * - Canvas 2D Board Rendering with Realistic 3D Stone Shading
 * - Real-time AI Heatmap (Policy Probs) & Ownership Territory Overlay
 * - Live Winrate Bar Gauge & Status Updates
 * - Chart.js Multi-Task Training Curves Dashboard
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
    let showOwnership = true;
    let showNextLoc = true;

    // Layout constants
    let cellSize = 36;
    let padding = 30;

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
        const totalSize = (boardSize - 1) * cellSize + padding * 2;
        canvas.width = totalSize;
        canvas.height = totalSize;
    }

    function initBoardGrid() {
        grid = Array(boardSize).fill(0).map(() => Array(boardSize).fill(0));
    }

    // =========================================================================
    // Canvas Board Drawing
    // =========================================================================

    function renderBoard() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // 1. Draw Grid Lines
        ctx.strokeStyle = "#5c3c1e";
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

        // 2. Draw Star Points (星位)
        let starPoints = [];
        if (boardSize === 19) starPoints = [3, 9, 15];
        else if (boardSize === 15) starPoints = [3, 7, 11];
        else if (boardSize === 9) starPoints = [2, 4, 6];
        else if (boardSize >= 9) starPoints = [Math.floor(boardSize / 2)];

        ctx.fillStyle = "#5c3c1e";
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
                        ctx.font = isTop ? "bold 11px sans-serif" : "bold 10px sans-serif";
                        ctx.textAlign = "center";
                        ctx.textBaseline = "middle";
                        ctx.fillText(`${(prob * 100).toFixed(0)}%`, x, y);
                        ctx.restore();
                    }
                }
            }
        }

        // 4.5 Draw Killer AI Candidate Threat Overlay if active (Crimson Badges & Reticle)
        if (killerOverlay && killerOverlay.candidates) {
            killerOverlay.candidates.forEach(cand => {
                const r = cand.row;
                const c = cand.col;
                const cellVal = (grid && grid[r]) ? (grid[r][c] ?? 0) : 0;
                if (cellVal === 0) {
                    const x = padding + c * cellSize;
                    const y = padding + r * cellSize;
                    const isBest = killerOverlay.best_move && killerOverlay.best_move.row === r && killerOverlay.best_move.col === c;

                    // If not best move and visit prob is effectively 0, skip cluttering the board with 0% badges
                    if (!isBest && cand.prob < 0.02) {
                        return;
                    }

                    ctx.save();
                    if (isBest) {
                        ctx.fillStyle = "rgba(225, 29, 72, 0.90)"; // Crimson for Best Kill Move
                        ctx.strokeStyle = "#ffffff";
                        ctx.lineWidth = 2.2;
                    } else {
                        ctx.fillStyle = `rgba(244, 63, 94, ${Math.min(0.85, cand.prob * 1.5 + 0.2)})`; // Rose for candidate threats
                        ctx.strokeStyle = "rgba(255, 255, 255, 0.7)";
                        ctx.lineWidth = 1.0;
                    }

                    ctx.beginPath();
                    ctx.arc(x, y, cellSize * 0.38, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.stroke();

                    // Probability text
                    ctx.fillStyle = "#ffffff";
                    ctx.font = isBest ? "bold 11px sans-serif" : "bold 10px sans-serif";
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    const pct = Math.round(cand.prob * 100);
                    const txt = isBest ? (pct > 0 ? `杀 ${pct}%` : "杀点") : `${pct}%`;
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
                ctx.font = "bold 11px sans-serif";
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
    canvas.addEventListener("click", async (e) => {
        if (isGameOver || currentPlayer !== humanPlayer || isSubmitting) return;

        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / (rect.width || canvas.width);
        const scaleY = canvas.height / (rect.height || canvas.height);
        const mouseX = (e.clientX - rect.left) * scaleX;
        const mouseY = (e.clientY - rect.top) * scaleY;

        const col = Math.round((mouseX - padding) / cellSize);
        const row = Math.round((mouseY - padding) / cellSize);

        const cellVal = (grid && grid[row]) ? grid[row][col] : null;

        if (row >= 0 && row < boardSize && col >= 0 && col < boardSize && cellVal === 0) {
            isSubmitting = true;
            statusBannerEl.innerText = "🤖 AI 思考中...";
            try {
                const resp = await fetch("/api/move", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ row, col }),
                });
                const data = await resp.json();
                handleStateUpdate(data);
            } catch (err) {
                console.error("Move error:", err);
                statusBannerEl.innerText = "⚠️ 网络或操作异常";
            } finally {
                isSubmitting = false;
            }
        }
    });

    async function resetGame() {
        const humanColor = document.getElementById("btn-color-black").classList.contains("active") ? "black" : "white";
        const aiMode = document.getElementById("btn-ai-heuristic").classList.contains("active") ? "heuristic" : "mcts";
        statusBannerEl.innerText = "🔄 游戏重置中...";

        try {
            const resp = await fetch("/api/reset", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ size: boardSize, human_color: humanColor, ai_mode: aiMode }),
            });
            const data = await resp.json();
            handleStateUpdate(data);
        } catch (err) {
            console.error("Reset error:", err);
        }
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
        lastMove = data.last_move;
        moveHistory = Array.isArray(data.move_history) ? data.move_history : [];
        isGameOver = Boolean(data.is_game_over);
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
                updateSizeButtons(sz);
                boardSize = sz;
                initBoardGrid();
                resizeCanvas();
                resetGame();
            });
        }
    });

    document.getElementById("btn-color-black").addEventListener("click", (e) => {
        document.getElementById("btn-color-white").classList.remove("active");
        e.target.classList.add("active");
        resetGame();
    });

    document.getElementById("btn-color-white").addEventListener("click", (e) => {
        document.getElementById("btn-color-black").classList.remove("active");
        e.target.classList.add("active");
        resetGame();
    });

    document.getElementById("btn-ai-heuristic").addEventListener("click", (e) => {
        document.getElementById("btn-ai-mcts").classList.remove("active");
        e.target.classList.add("active");
        resetGame();
    });

    document.getElementById("btn-ai-mcts").addEventListener("click", (e) => {
        document.getElementById("btn-ai-heuristic").classList.remove("active");
        e.target.classList.add("active");
        resetGame();
    });

    document.getElementById("btn-new-game").addEventListener("click", () => {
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

    if (btnDeepAnalyze) {
        btnDeepAnalyze.addEventListener("click", async () => {
            const analyzedRevision = positionRevision;
            btnDeepAnalyze.disabled = true;
            btnDeepAnalyze.innerText = "⏳ 正在执行 800 模拟全图分析...";
            try {
                const resp = await fetch("/api/analysis", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ size: boardSize, moves: moveHistory, simulations: 800 }),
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
                btnDeepAnalyze.innerText = "🔬 启动 800 模拟全图分析";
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

    if (btnKillerSolve) {
        btnKillerSolve.addEventListener("click", async () => {
            btnKillerSolve.disabled = true;
            btnKillerSolve.innerText = "⏳ 正在进行 1400 模拟子空间深搜...";
            try {
                const resp = await fetch("/api/killer_solve", { method: "POST" });
                const data = await resp.json();
                if (data.status === "success") {
                    killerOverlay = { candidates: data.candidates, best_move: data.best_move };
                    renderBoard();

                    killerResultBox.style.display = "block";
                    const w = Math.round(data.outcome_probs.win * 100);
                    const l = Math.round(data.outcome_probs.loss * 100);
                    const n = Math.round(data.outcome_probs.none * 100);

                    kPWin.innerText = `必胜: ${w}%`;
                    kPLoss.innerText = `必败: ${l}%`;
                    kPNone.innerText = `无解: ${n}%`;

                    if (data.best_move) {
                        killerBestInfo.innerText = `🎯 推荐杀法点: 行 ${data.best_move.row + 1}, 列 ${data.best_move.col + 1} (候选共 ${data.candidates.length} 点)`;
                    } else {
                        killerBestInfo.innerText = `🎯 推荐杀法点: 无`;
                    }
                    killerTimingInfo.innerText = `⚡ 搜索耗时: ${data.search_time_ms} ms (1400 模拟 | ${data.is_immediate_win ? '⚡ 瞬态绝杀' : 'DAG 图搜索'})`;
                }
            } catch (err) {
                console.error("Killer solve failed:", err);
            } finally {
                btnKillerSolve.disabled = false;
                btnKillerSolve.innerText = "🗡️ 启动 1400 模拟子空间算杀";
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
    let policyLossChart = null;
    let valueOwnLossChart = null;
    let auxLossChart = null;
    let winrateChart = null;
    let killerLossChart = null;
    let killerAccChart = null;

    async function loadTrainingMetrics() {
        try {
            const resp = await fetch("/api/metrics");
            const metrics = await resp.json();
            if (metrics && metrics.length > 0) {
                const steps = metrics.map(m => m.step);
                const policyLoss = metrics.map(m => m.policy_loss);
                const valueLoss = metrics.map(m => m.value_loss);
                const ownLoss = metrics.map(m => m.ownership_loss);
                const nxtLocLoss = metrics.map(m => m.next_shape_loc_loss !== undefined ? m.next_shape_loc_loss : 0);
                const winratesBot = metrics.map(m => (m.arena_winrate_bot !== undefined ? m.arena_winrate_bot : m.arena_winrate) * 100);
                const winratesChamp = metrics.map(m => (m.arena_winrate_champ !== undefined ? m.arena_winrate_champ * 100 : null));

                // 1. Policy Loss Chart (Dedicated Auto-Scaling Y-Axis)
                const ctxPolicy = document.getElementById("chart-policy-loss")?.getContext("2d");
                if (ctxPolicy) {
                    if (policyLossChart) policyLossChart.destroy();
                    policyLossChart = new Chart(ctxPolicy, {
                        type: "line",
                        data: {
                            labels: steps,
                            datasets: [
                                { label: "Policy Loss (策略交叉熵)", data: policyLoss, borderColor: "#3b82f6", backgroundColor: "rgba(59, 130, 246, 0.08)", fill: true, tension: 0.2 },
                            ]
                        },
                        options: {
                            responsive: true,
                            scales: {
                                x: { title: { display: true, text: "Training Step" } },
                                y: { title: { display: true, text: "Policy Loss (Nats)" } }
                            }
                        }
                    });
                }

                // 2. Value & Ownership Loss Chart (Dedicated Micro-Range Auto-Scaling Y-Axis)
                const ctxValOwn = document.getElementById("chart-value-own-loss")?.getContext("2d");
                if (ctxValOwn) {
                    if (valueOwnLossChart) valueOwnLossChart.destroy();
                    valueOwnLossChart = new Chart(ctxValOwn, {
                        type: "line",
                        data: {
                            labels: steps,
                            datasets: [
                                { label: "价值损失（WDL 交叉熵）", data: valueLoss, borderColor: "#10b981", tension: 0.2 },
                                { label: "Ownership Loss (领地稠密 BCE)", data: ownLoss, borderColor: "#f59e0b", tension: 0.2 },
                            ]
                        },
                        options: {
                            responsive: true,
                            scales: {
                                x: { title: { display: true, text: "Training Step" } },
                                y: {
                                    title: { display: true, text: "BCE Loss (微观动态刻度)" },
                                    // Let Chart.js zoom in dynamically on the actual variations
                                    grace: '5%'
                                }
                            }
                        }
                    });
                }

                // 3. Tactical Focus Location Auxiliary Loss Chart
                const ctxAux = document.getElementById("chart-aux-losses")?.getContext("2d");
                if (ctxAux) {
                    if (auxLossChart) auxLossChart.destroy();
                    auxLossChart = new Chart(ctxAux, {
                        type: "line",
                        data: {
                            labels: steps,
                            datasets: [
                                { label: "Next Shape Loc (焦点定位 BCE)", data: nxtLocLoss, borderColor: "#06b6d4", backgroundColor: "rgba(6, 182, 212, 0.08)", fill: true, tension: 0.2 },
                            ]
                        },
                        options: {
                            responsive: true,
                            scales: {
                                x: { title: { display: true, text: "Training Step" } },
                                y: { title: { display: true, text: "Next Shape Loc BCE Loss" }, grace: '5%' }
                            }
                        }
                    });
                }

                // 4. Arena Winrate Chart
                const ctxWin = document.getElementById("chart-winrate")?.getContext("2d");
                if (ctxWin) {
                    if (winrateChart) winrateChart.destroy();
                    winrateChart = new Chart(ctxWin, {
                        type: "line",
                        data: {
                            labels: steps,
                            datasets: [
                                { label: "vs RAPFI 考官胜率 (%) [50%晋级]", data: winratesBot, borderColor: "#6366f1", backgroundColor: "rgba(99, 102, 241, 0.12)", fill: true, tension: 0.2 },
                                { label: "对历史擂主得分率（成对 SPRT）", data: winratesChamp, borderColor: "#10b981", backgroundColor: "transparent", borderDash: [4, 4], fill: false, tension: 0.2 },
                            ]
                        },
                        options: { responsive: true, scales: { y: { min: 0, max: 100, title: { display: true, text: "Winrate (%)" } } } }
                    });
                }
            }

            // 5 & 6. Killer AI Dedicated Charts
            const kResp = await fetch("/api/killer_metrics");
            const kMetrics = await kResp.json();
            if (kMetrics && kMetrics.length > 0) {
                const kSteps = kMetrics.map(m => m.step);
                const kTotalLoss = kMetrics.map(m => m.loss_total);
                const kOutcomeLoss = kMetrics.map(m => m.loss_outcome !== undefined ? m.loss_outcome : 0);
                const kPolicyLoss = kMetrics.map(m => m.loss_policy !== undefined ? m.loss_policy : 0);
                const kOutcomeAcc = kMetrics.map(m => m.outcome_acc * 100);
                const kPolicyAcc = kMetrics.map(m => m.policy_acc * 100);

                // 5. Killer Loss Dedicated Chart (0 ~ 3.0 range)
                const ctxKLoss = document.getElementById("chart-killer-loss")?.getContext("2d");
                if (ctxKLoss) {
                    if (killerLossChart) killerLossChart.destroy();
                    killerLossChart = new Chart(ctxKLoss, {
                        type: "line",
                        data: {
                            labels: kSteps,
                            datasets: [
                                { label: "Killer Total Loss", data: kTotalLoss, borderColor: "#f43f5e", backgroundColor: "rgba(244, 63, 94, 0.08)", fill: true, tension: 0.2 },
                                { label: "Outcome 3分类 Loss", data: kOutcomeLoss, borderColor: "#fb923c", tension: 0.2 },
                                { label: "Policy 子空间 Loss", data: kPolicyLoss, borderColor: "#a855f7", tension: 0.2 },
                            ]
                        },
                        options: {
                            responsive: true,
                            scales: {
                                x: { title: { display: true, text: "Killer Step" } },
                                y: { title: { display: true, text: "Killer Loss" }, grace: '5%' }
                            }
                        }
                    });
                }

                // 6. Killer Accuracy Dedicated Chart (0 ~ 100% range)
                const ctxKAcc = document.getElementById("chart-killer-acc")?.getContext("2d");
                if (ctxKAcc) {
                    if (killerAccChart) killerAccChart.destroy();
                    killerAccChart = new Chart(ctxKAcc, {
                        type: "line",
                        data: {
                            labels: kSteps,
                            datasets: [
                                { label: "Outcome 3分类准确率 (%)", data: kOutcomeAcc, borderColor: "#10b981", tension: 0.2 },
                                { label: "Policy 杀法选点命中率 (%)", data: kPolicyAcc, borderColor: "#06b6d4", tension: 0.2 },
                            ]
                        },
                        options: {
                            responsive: true,
                            scales: {
                                x: { title: { display: true, text: "Killer Step" } },
                                y: { min: 0, max: 100, title: { display: true, text: "准确率 (%)" } }
                            }
                        }
                    });
                }
            }
        } catch (err) {
            console.error("Failed to load metrics:", err);
        }
    }

    // Start
    initBoardGrid();
    resizeCanvas();
    fetch("/api/state").then(resp => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return resp.json();
    }).then(handleStateUpdate).catch(err => console.error("State load failed:", err));
});
