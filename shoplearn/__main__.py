"""Command line interface for ShopLearn."""
import argparse
import hashlib
import json
import sys
import numpy as np
from lab08_core import ShopParams, greedy_policy, score_policy, run_value_iteration, compare_strategies
from .learners import bellman_backup, epsilon_greedy, q_update
from .session import Session, Settings, GAMMA
from .checkpoint import load, save


def parser():
    root = argparse.ArgumentParser(prog='python -m shoplearn')
    commands = root.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train')
    train.add_argument('--fee', type=int, required=True)
    train.add_argument('--seed', type=int, required=True)
    train.add_argument('--days', type=int, required=True)
    train.add_argument('--out', required=True)
    train.add_argument('--resume')
    train.add_argument('--alpha', type=float)
    train.add_argument('--half-life', type=float)
    train.add_argument('--epsilon', type=float)
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('file')
    compare = commands.add_parser('compare')
    compare.add_argument('--fee', type=int, required=True)
    compare.add_argument('--days', type=int, required=True)
    compare.add_argument('--n-seeds', type=int, required=True)
    return root


def train(args):
    if args.days < 1:
        raise ValueError('days must be at least 1')
    if args.resume is not None:
        session = load(args.resume)
        for key in ('fee', 'seed', 'alpha', 'half_life', 'epsilon'):
            provided = getattr(args, key)
            if provided is not None and provided != getattr(session.settings, key):
                raise ValueError(f'resume setting mismatch: {key}')
    else:
        defaults = Settings(args.fee, args.seed)
        settings = Settings(args.fee, args.seed, **{
            key: getattr(defaults, key) if getattr(args, key) is None else getattr(args, key)
            for key in ('alpha', 'half_life', 'epsilon')})
        session = Session(settings)
    session.train(args.days)
    save(session, args.out)
    return {'days_trained': session.days, 'fee': args.fee, 'seed': args.seed}


def evaluate(filename):
    session = load(filename)
    policy = greedy_policy(session.q, session.mask)
    score = score_policy(session.params, policy, GAMMA)
    optimum = run_value_iteration(session.params, GAMMA, bellman_backup).score
    return {'days_trained': session.days, 'fee': session.settings.fee,
            'seed': session.settings.seed, 'score': score, 'optimum': optimum,
            'regret': optimum - score, 'policy': policy.probs.argmax(axis=1).tolist(),
            'q_sha256': hashlib.sha256(np.ascontiguousarray(session.q, dtype='<f8').tobytes()).hexdigest()}


def compare(args):
    if args.fee < 0 or args.days < 1 or args.n_seeds < 2:
        raise ValueError('compare requires fee >= 0, days >= 1 and n-seeds >= 2')
    result = compare_strategies(ShopParams(order_fixed_cost=args.fee), GAMMA,
                                backup=bellman_backup, choose_action=epsilon_greedy,
                                update=q_update, q_steps=args.days,
                                seeds=tuple(range(args.n_seeds)))
    rows = [{k: v for k, v in row.items() if k != 'seconds_per_run'} for row in result.rows()]
    return {'fee': args.fee, 'days': args.days, 'n_seeds': args.n_seeds,
            'optimum': result.optimum, 'routes': rows}


def main():
    args = parser().parse_args()
    try:
        if args.command == 'train':
            result = train(args)
        elif args.command == 'evaluate':
            result = evaluate(args.file)
        else:
            result = compare(args)
        print(json.dumps(result, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
