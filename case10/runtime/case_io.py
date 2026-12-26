"""Shared, strict boundary parsing for PINN and reference solvers."""
import warnings

FACES = ('left', 'right', 'bottom', 'top', 'front', 'back')


def require_six_vacuum(data, context='calculation'):
    """Project policy: all production benchmarks and PINN runs use six V faces."""
    boundaries = read_boundaries(data)
    if any(value != 'V' for value in boundaries.values()):
        raise ValueError(f'{context}: six-vacuum-only project; reflective cases/checkpoints are retired')
    return boundaries


def read_boundaries(data):
    result = {}
    for face in FACES:
        key = 'bc_' + face
        legacy = 'bc_' + key
        if key not in data and legacy not in data:
            raise ValueError(f'Missing {key}: refusing to silently use another boundary problem')
        def value(k):
            v = str(data[k].item() if hasattr(data[k], 'item') else data[k]).strip().upper()
            if v not in ('R', 'V', 'REFLECTIVE', 'VACUUM'):
                raise ValueError(f'Invalid {k}: {v!r}')
            return v[0]
        if key in data and legacy in data and value(key) != value(legacy):
            raise ValueError(f'Conflicting {key} and {legacy}')
        if key not in data:
            warnings.warn(f'Reading legacy misspelled {legacy} as {key}', UserWarning)
        result[key] = value(key if key in data else legacy)
    return result
