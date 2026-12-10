"""Bellman backup and tabular Q-learning operations."""
import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    future = (p_next @ v).T
    return np.where(mask, reward + gamma * future, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng):
    actions = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(actions))
    return int(np.argmax(np.where(mask[state], q[state], -np.inf)))


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    best = np.max(q[next_state, mask[next_state]])
    old = q[state, action]
    q[state, action] = old + alpha * (reward + gamma * best - old)
