import numpy as np
import pytest
from lab08_core import check_bellman_backup, check_q_learning, run_q_learning, InventoryEnv, ShopParams
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.session import Settings, Session, GAMMA
from shoplearn.checkpoint import save, load


def test_supplied_checks():
    check_bellman_backup(bellman_backup)
    check_q_learning(epsilon_greedy, q_update)


@pytest.mark.parametrize('first,second', [(1, 1), (99, 2), (100, 100), (137, 234)])
@pytest.mark.parametrize('half_life', [50.0, float('inf')])
def test_checkpoint_exact(tmp_path, first, second, half_life):
    cfg = Settings(200, 17, alpha=0.3, half_life=half_life, epsilon=0.4)
    continuous = Session(cfg)
    continuous.train(first + second)
    initial = Session(cfg)
    initial.train(first)
    file = tmp_path / 'saved.npz'
    save(initial, file)
    resumed = load(file)
    resumed.train(second)
    save(resumed, file)
    final = load(file)
    assert final.q.tobytes() == continuous.q.tobytes()
    assert np.array_equal(final.visits, continuous.visits)
    assert final.days == first + second
    assert final.env.get_state() == continuous.env.get_state()
    assert final.rng.bit_generator.state == continuous.rng.bit_generator.state


def test_matches_supplied_loop():
    cfg = Settings(200, 15, 0.4, 29.0, 0.3)
    seen = []
    def capture(q, *args):
        q_update(q, *args)
        seen[:] = [q.copy()]
    run_q_learning(ShopParams(order_fixed_cost=cfg.fee), GAMMA, 321, cfg.seed,
                   epsilon_greedy, capture, cfg.alpha, cfg.half_life, cfg.epsilon)
    session = Session(cfg)
    session.train(321)
    assert session.q.tobytes() == seen[0].tobytes()


def test_resume_does_not_replay(tmp_path, monkeypatch):
    session = Session(Settings(100, 12))
    session.train(117)
    path = tmp_path / 'state.npz'
    save(session, path)
    steps = []
    original = InventoryEnv.step
    def count(self, action):
        steps.append(action)
        return original(self, action)
    monkeypatch.setattr(InventoryEnv, 'step', count)
    restored = load(path)
    restored.train(13)
    assert len(steps) == 13
