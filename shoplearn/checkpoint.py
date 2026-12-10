"""Versioned NPZ storage: exact float tables, JSON metadata, atomic replacement."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from .session import Session, Settings

VERSION = 1


def _digest(meta, q, visits):
    h = hashlib.sha256(meta.encode('utf-8'))
    for table in (q, visits):
        h.update(np.ascontiguousarray(table, dtype='<f8').tobytes())
    return h.hexdigest()


def save(session, filename):
    settings = asdict(session.settings)
    if np.isposinf(settings['half_life']):
        settings['half_life'] = 'inf'
    meta = json.dumps({'version': VERSION, 'settings': settings, 'days': session.days,
                       'environment': session.env.get_state(),
                       'agent_rng': session.rng.bit_generator.state},
                      sort_keys=True, allow_nan=False)
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temp = file.name
            np.savez_compressed(file, metadata=meta, q=session.q, visits=session.visits,
                                digest=_digest(meta, session.q, session.visits))
        os.replace(temp, path)
    finally:
        if temp is not None and os.path.exists(temp):
            os.unlink(temp)


def load(filename):
    """Reject incomplete, inconsistent or unsupported checkpoint data."""
    try:
        with np.load(filename, allow_pickle=False) as data:
            if set(data.files) != {'metadata', 'q', 'visits', 'digest'}:
                raise ValueError('unexpected checkpoint fields')
            meta = data['metadata'].item()
            q, visits = data['q'], data['visits']
            if not isinstance(meta, str) or data['digest'].item() != _digest(meta, q, visits):
                raise ValueError('checkpoint checksum mismatch')
        record = json.loads(meta)
        if type(record['version']) is not int or record['version'] != VERSION:
            raise ValueError('unsupported checkpoint version')
        raw = record['settings']
        if raw['half_life'] == 'inf':
            raw['half_life'] = float('inf')
        for key in ('alpha', 'half_life', 'epsilon'):
            if type(raw[key]) not in (int, float):
                raise ValueError(f'invalid saved {key}')
        session = Session(Settings(**raw))
        days = record['days']
        if type(days) is not int or days < 1:
            raise ValueError('invalid days trained')
        mask = session.mask
        if q.shape != mask.shape or visits.shape != mask.shape:
            raise ValueError('wrong checkpoint table shape')
        if q.dtype != np.float64 or visits.dtype != np.float64:
            raise ValueError('wrong checkpoint table type')
        if not np.isfinite(q[mask]).all() or not np.isneginf(q[~mask]).all():
            raise ValueError('invalid Q values')
        if (not np.isfinite(visits).all() or (visits < 0).any()
                or (visits != np.floor(visits)).any() or visits[~mask].any()
                or int(visits.sum()) != days):
            raise ValueError('invalid visit counts')
        session.env.set_state(record['environment'])
        env = session.env.get_state()
        if env['stock'] is None or env['rng'] is None or env['day'] != days % session.params.horizon:
            raise ValueError('invalid saved episode state')
        session.rng.bit_generator.state = record['agent_rng']
        session.q, session.visits, session.days = q, visits, days
        return session
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError,
            OverflowError, EOFError, RuntimeError, zipfile.BadZipFile) as error:
        raise ValueError(f'cannot load checkpoint: {error}') from error
