import json
import subprocess
import sys
import numpy as np
import pytest
from shoplearn.checkpoint import _digest


def cli(*args):
    return subprocess.run([sys.executable, '-m', 'shoplearn', *map(str, args)],
                          capture_output=True, text=True)


def train(path, *extra):
    return cli('train', '--fee', 200, '--days', 103, '--seed', 42, '--out', path, *extra)


def assert_error(result):
    assert result.returncode != 0
    assert result.stderr.strip()
    assert 'Traceback' not in result.stderr
    assert not result.stdout.strip()


def test_evaluate_and_resume(tmp_path):
    a, b = tmp_path / 'split.npz', tmp_path / 'full.npz'
    assert train(a).returncode == 0
    assert train(a, '--resume', a).returncode == 0
    assert cli('train', '--fee', 200, '--days', 206, '--seed', 42, '--out', b).returncode == 0
    r = cli('evaluate', a)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert data == json.loads(cli('evaluate', b).stdout)
    assert data['days_trained'] == 206
    assert len(data['q_sha256']) == 64
    assert len(data['policy']) == 11
    assert all(0 <= a <= 10 - s for s, a in enumerate(data['policy']))
    assert data['regret'] == pytest.approx(data['optimum'] - data['score'])


@pytest.mark.parametrize('flag,value', [('--fee', -1), ('--seed', -2), ('--days', 0),
                                       ('--alpha', 0), ('--alpha', 'nan'), ('--epsilon', 2),
                                       ('--half-life', 0), ('--half-life', '-inf')])
def test_bad_args(tmp_path, flag, value):
    path = tmp_path / 'should-not-exist.npz'
    assert_error(train(path, flag, value))
    assert not path.exists()


@pytest.mark.parametrize('flag,value', [('--fee', 300), ('--seed', 7), ('--alpha', 0.8),
                                       ('--epsilon', 0.9), ('--half-life', 5)])
def test_mismatch(tmp_path, flag, value):
    path = tmp_path / 'original.npz'
    assert train(path).returncode == 0
    before = path.read_bytes()
    assert_error(train(path, '--resume', path, flag, value))
    assert path.read_bytes() == before


def test_missing_and_truncated(tmp_path):
    missing = tmp_path / 'missing.npz'
    assert_error(cli('evaluate', missing))
    assert train(missing).returncode == 0
    missing.write_bytes(missing.read_bytes()[:50])
    assert_error(cli('evaluate', missing))
    new = tmp_path / 'new.npz'
    assert_error(train(new, '--resume', missing))
    assert not new.exists()


def test_version(tmp_path):
    path = tmp_path / 'old.npz'
    assert train(path).returncode == 0
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data['metadata'].item())
        q, visits = data['q'], data['visits']
    meta['version'] = 99
    encoded = json.dumps(meta)
    np.savez(path, metadata=encoded, q=q, visits=visits, digest=_digest(encoded, q, visits))
    assert_error(cli('evaluate', path))


def test_compare():
    r = cli('compare', '--fee', 200, '--days', 50, '--n-seeds', 2)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert {x['route']: x['runs'] for x in data['routes']} == {
        'order-up-to sweep': 2, 'value iteration': 1, 'Q-learning': 2}
    assert all('regret_mean' in x and 'score_sd' in x for x in data['routes'])
