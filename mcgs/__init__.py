"""
MCGS (Monte Carlo Graph Search) Package for KataGo Gomoku AI.
"""

from .pure_mcgs import PureMCGS, MCGSNode
from .killer_mcgs import KillerMCGS

BatchedMCGS = PureMCGS

__all__ = ["PureMCGS", "KillerMCGS", "MCGSNode", "BatchedMCGS"]
