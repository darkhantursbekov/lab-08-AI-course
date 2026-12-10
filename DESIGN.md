# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed? | Why |
|---|---|---|
| Fee, seed, alpha, half-life, epsilon | Saved as metadata | Resume checks and identical settings |
| Total days | Saved | Count all training sessions |
| Q-table | Saved as float64 array | Preserve all learned values exactly |
| Visit counts | Saved as float64 array | Continue the per-pair learning-rate schedule |
| Stock, episode day and demand generator | Saved via get_state | Resume at the correct point in the environment |
| Exploration generator | Saved | Continue the random action stream |
| Legal mask and shop parameters | Recomputed | Derived from the fixed shop and delivery fee |
| Greedy policy, score, optimum, regret, Q hash | Recomputed | Derived outputs, not necessary for continuing |

Replaying would take time proportional to all previously trained days instead of only the newly requested days. Changes to the random stream or learning algorithm could also change the replayed result. Saving the tables and both random generator states avoids this cost and preserves the actual learned state.

## 2. Tools and storage

- Checkpoint: compressed NumPy NPZ with JSON metadata and a SHA-256 checksum. JSON-only storage was an alternative; NPZ preserves float arrays directly, including negative infinity for illegal orders. Loading disables pickle. A temporary file and atomic replacement protect existing checkpoints from an incomplete write.
- CLI: argparse instead of Click; argparse ships with Python, supports required arguments and returns usage errors without a traceback.
- Tests: pytest instead of unittest; parametrization makes different session boundaries and invalid input cases easy to cover.
- Dependency pinning: exact requirements.txt pins instead of uv.lock; pip is already available in a Python virtual environment.
- CI: GitHub Actions instead of manually running tests; each push triggers the same Python 3.12 installation and test commands.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing or truncated file | Rejects it before writing output | test_missing_and_truncated |
| Unsupported checkpoint version | Rejects the file | test_version |
| Invalid command-line value | Nonzero exit, short stderr message | test_bad_args |
| Settings mismatch on resume | Leaves original checkpoint unchanged | test_mismatch |
| Resume diverges from continuous run | Regression test fails on a byte difference | test_checkpoint_exact |
| Resume repeats old days | Regression test detects extra environment steps | test_resume_does_not_replay |

Concurrent writers to the same checkpoint are not coordinated: atomic replacement prevents a partial archive, but the last writer wins. Handling concurrent sessions would require file locking or a transactional store.

## 4. AI-use declaration

ChatGPT was used to generate the three learner functions, training session, NPZ checkpoint storage, CLI, tests, workflow, README and design draft. The functions were written using the supplied Lab 08 interface because the public Lab 07 notebook still contained placeholders. The student should review this declaration, run the tests on the original course core, and be able to explain the implementation before submission.
