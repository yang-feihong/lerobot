"""Select the single command token representing the EE delta reference."""

import torch


def reference_command_memory(history, valid, ee_valid):
    """An EE-only token is always valid, including a measured-state fallback.

    Selection/fallback happens before delta encoding, not later inside the model.
    Legacy temporal inputs never call this function.
    """
    if history.shape[1] != 1 or valid.shape != history.shape[:2] or ee_valid.shape != valid.shape:
        raise ValueError("EE-only reference requires exactly one token")
    if not valid.all() or not ee_valid.all():
        raise ValueError("EE-only reference must be valid; construct measured-state fallback before normalization")
    return history, valid
