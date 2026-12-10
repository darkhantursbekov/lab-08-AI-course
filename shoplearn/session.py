"""Stateful training loop matching lab08_core.run_q_learning."""
from dataclasses import dataclass
import numpy as np
from lab08_core import InventoryEnv, ShopParams, legal_mask
from .learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def validate(self):
        if type(self.fee) is not int or self.fee < 0:
            raise ValueError('fee must be a nonnegative integer')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if not (0 < self.alpha <= 1):
            raise ValueError('alpha must be in (0, 1]')
        if not self.half_life > 0:
            raise ValueError('half-life must be positive')
        if not (0 <= self.epsilon <= 1):
            raise ValueError('epsilon must be in [0, 1]')


class Session:
    """Owns the tables, both random streams and the current shop."""
    def __init__(self, settings):
        settings.validate()
        self.settings = settings
        self.params = ShopParams(order_fixed_cost=settings.fee)
        self.mask = legal_mask(self.params)
        self.q = np.where(self.mask, 0.0, -np.inf)
        self.visits = np.zeros(self.mask.shape, dtype=np.float64)
        demand_seed, choice_seed = np.random.SeedSequence(settings.seed).spawn(2)
        self.env = InventoryEnv(self.params)
        self.env.reset(seed=demand_seed)
        self.rng = np.random.default_rng(choice_seed)
        self.days = 0

    def train(self, days):
        if type(days) is not int or days < 1:
            raise ValueError('days must be a positive integer')
        state = self.env.get_state()['stock']
        cfg = self.settings
        for _ in range(days):
            action = epsilon_greedy(self.q, state, cfg.epsilon, self.mask, self.rng)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            rate = cfg.alpha / (1.0 + self.visits[state, action] / cfg.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, rate, GAMMA, self.mask)
            state = next_state
            if terminated or truncated:
                state, _ = self.env.reset()
        self.days += days
