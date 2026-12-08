"""Single loader for the native training extensions."""
import importlib

importlib.import_module('torch')  # Initialize libtorch before the extension.
from engine import genius_tss_ext, mcgs_fast_ext

__all__ = ['FastBoard', 'FastMCGSEngine', 'FastMCTSEngine', 'SearchCancelled', 'genius_tss_ext']

FastBoard = mcgs_fast_ext.FastBoard
FastMCGSEngine = mcgs_fast_ext.FastMCGSEngine
FastMCTSEngine = FastMCGSEngine

SearchCancelled = mcgs_fast_ext.SearchCancelled
