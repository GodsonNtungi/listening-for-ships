# How the experiments were run

The modelling in this repo was done by an AI coding agent (Claude Code) working in the project folder, with me setting the goals, the gates and the checks, and reading every result before anything was submitted.

## The loop

1. **Propose.** The agent writes a hypothesis into `research_log.md`, with the test that would prove it wrong.
2. **Train.** Candidate models train on synthetic mixes (ships layered over real sea recordings). `run_parallel.sh` runs two training jobs at once; `mem_watch.sh` logs memory every minute and kills the biggest job if the machine runs short.
3. **Grade locally.** `src/score_local.py` and `src/examtest.py` score each candidate on a local exam before it can go anywhere.
4. **Gate.** A rule the agent worked under, not a separate script: a candidate is submitted only if the local grader predicts it beats the best so far, and the prediction is written next to the submission in `submission_log.csv`, so the grader itself gets checked against the real leaderboard. Later rows without a prediction were hypothesis tests and scale probes (for example the all-zeros and all-0.15 files), judged on other exams described in `research_log.md`.
5. **Record.** Every hypothesis, result and dead end goes into `research_log.md`, including the ones that failed.

## The problem the loop could not see

The first grader was built from the same mix recipes as the training data. A model trained on those recipes looked excellent locally (predicted 0.856) and scored 0.786 on the leaderboard. The agent only ever sees the grader, so it had no way to notice.

The fix was to calibrate the grader against reality: keep only the mix recipes whose results reproduce past leaderboard scores, and hold them out of training. After that the grader predicted the next three submissions within about 0.01 (0.7997 predicted vs 0.8109 actual; 0.8006 vs 0.8044; 0.8047 vs 0.8094), and the best score rose from 0.786 to 0.811. See `submission_log.csv`.

## The limit, stated plainly

Later work in `research_log.md` showed that the leaderboard mostly rewarded getting the overall level of the guesses right: a constant guess of 0.15 scored 0.790, and the best model's correlation with the truth was only about 0.43. So part of the jump to 0.811 came from a better overall level, not only from the fixed grader, and none of the later ideas beat 0.811. The log keeps those failed ideas and the rule they led to: a new exam must predict a new model's score before it may steer a submission.

## The experiment subagents

`agents/` holds the three Claude Code subagents I use for autonomous experiment loops:

- `ml-researcher.md`: changes one to three settings per run, keeps a change only if cross-validated score beats the best, and logs every run.
- `experiment-validator.md`: re-runs promising changes on extra seeds, rejects gains that move less than the noise, and checks for leakage.
- `research-analyst.md`: reads the run log and rewrites the list of next directions, including a "do not re-test" list.

They share state through `research_directions.md` and a run log. I wrote them for tabular competitions (one loop ran 48 experiments and kept 7, rejecting a relabelling trick and a leaked feature); this ship-noise project used the same discipline through a single agent and the grader above.

## Files

- `mem_watch.sh`: memory watchdog for parallel training.
- `run_parallel.sh`: launches parallel training variants and marks when they finish.
- `submission_log.csv`: every leaderboard submission, what changed, and (from 25 Oct) the local grader's prediction.
- `research_log.md`: the agent's research log, hypotheses and verdicts, failures included.
- `agents/`: the three experiment subagent definitions.
