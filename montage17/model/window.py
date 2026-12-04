"""Canonical prefix padding shared by the frozen 250 Hz decision windows."""
import numpy as np

START = 35
STORED = 185

def pad_observed(prefix):
    """Extend the last observed sample to satisfy the fixed 185-sample storage interface."""
    suffix = np.broadcast_to(prefix[..., -1:], (*prefix.shape[:-1], STORED - prefix.shape[-1]))
    return np.concatenate((prefix, suffix), axis=-1)


def canonical_epochs(data, samples):
    """Retain only the observed prefix when accepting a padded 185-sample interface."""
    stop = START + samples
    array = np.asarray(data)
    if array.shape[-1] != STORED:
        raise ValueError("Expected an epoch with 185 storage samples")
    prefix = array[..., :stop]
    if not np.isfinite(prefix).all():
        raise ValueError("Nonfinite observation inside the observed prefix")
    return pad_observed(prefix)
