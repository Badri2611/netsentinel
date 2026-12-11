"""Drain3 log-template parser with persisted state.

Training fits the parser and saves its state; inference loads the *same* state and only
calls ``match`` (never mutates it), so event IDs are identical in both phases.
"""
from pathlib import Path

from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig

from .config import MODELS

STATE_PATH = MODELS / "drain_state.bin"


def _config() -> TemplateMinerConfig:
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = 0.5
    cfg.drain_depth = 4
    cfg.drain_max_children = 100
    cfg.drain_max_clusters = 1024
    cfg.profiling_enabled = False
    cfg.parametrize_numeric_tokens = True
    cfg.masking_instructions = [
        MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(\d{1,3}\.){3}\d{1,3}((?=[^A-Za-z0-9])|$)", "IP"),
        MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)\d+((?=[^A-Za-z0-9])|$)", "NUM"),
    ]
    return cfg


class LogParser:
    def __init__(self, state_path: Path | None = None):
        handler = FilePersistence(str(state_path)) if state_path else None
        self.miner = TemplateMiner(handler, _config())

    # --- training side -------------------------------------------------
    def fit(self, messages) -> None:
        for m in messages:
            self.miner.add_log_message(str(m))

    def save(self) -> None:
        self.miner.save_state("final")

    # --- both sides ----------------------------------------------------
    def match(self, message: str):
        """Return the cluster id of the best matching template, or None if unseen."""
        c = self.miner.match(str(message), full_search_strategy="always")
        return None if c is None else int(c.cluster_id)

    def templates(self) -> dict[int, str]:
        return {int(c.cluster_id): c.get_template() for c in self.miner.drain.clusters}
