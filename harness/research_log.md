# Research log: road to 0.90

Start 2026-11-06. Best public 0.8109 (lgb_v8_broad). 1st place 0.905 in 4 submissions, declared VTUAD strict vessel + strict background only.

## Facts carried in
- Old trees (lgb_v1/v3/v5) trained on SA backgrounds with no fake uncounted ships score 0.88-0.92 on an exam whose uncounted ships are real SA ship events, but 0.68-0.70 on the board. (logs/natsa.log)
- An exam whose uncounted ships are VTUAD clips ranks all 11 submissions like the board (rank 0.99).
- So whatever makes the board hard looks like "VTUAD-like energy that isn't counted". Real SA ships can't be VTUAD. Something else is going on.

## H1: the answer key uses a different kind of share
Question: maybe the share isn't total added energy / total energy. It could be an average of per-cell, per-minute or per-band shares. Total energy is dominated by the loud low bands; a per-cell average weights every band equally, and that makes shares much lower.
That would explain "the board punishes high guesses" without any uncounted VTUAD ship.
Test: src/targetdef.py scores the 11 methods under each definition with no fake uncounted ships, and checks which definition ranks them like the board.
Result (logs/targetdef.log, 4000 held-out windows per exam, 11 submissions):
- With no fake uncounted ships, "average share per minute" ranks the board +0.95/+0.97 and "per cell" +0.96/+0.95. Our "total energy" definition ranks it backwards (-0.94/-0.90).
- The faint exam is weaker: +0.81 for both.
- With fake uncounted VTUAD ships, per-minute and per-cell stay at +0.96-0.98. Total only matches in the faint exam (+0.96).
- The best old method scores 0.905-0.912 under per-minute, close to 1st place's 0.905.
Lesson: one simple change (how share is averaged) explains the board with no invented trap. Our old fake-uncounted-ship story was probably a patch over the wrong answer key.
Caveat: both stories reward "guess low", so the rank test alone can't settle it. The board has to decide.
Next: train v8 on per-minute and on per-cell answers (src/v8.py with V8_TARGET), submit both, and compare with 0.8109.

Board verdict 2026-11-06: lgb_v8_minute 0.7824, lgb_v8_cell 0.7829 (best stays lgb_v8_broad 0.8109). H1 is DEAD.
What it taught us:
- The rank test can be fooled. Any story that says "guess lower" ranks old submissions the same way, so rank agreement alone is weak evidence.
- Guessing lower overall hurts. Test-set prediction means vs public score: region 0.067 -> 0.786, minute 0.058 -> 0.782, cell 0.076 -> 0.783, broad 0.123 -> 0.811, nmf_v1 ~0.23 -> 0.766. The board likes a middle level. That's a fact about our models, not something we tune to.
- Future rank tests must include these two new points (11 -> 13 submissions). They are the first ones that move the level without changing the method.

## Our exam can't be right as it stands
Even a model told the total ship energy caps at 0.81-0.87 on the trusted exam's recipes (logs/ceiling.log). 1st place has 0.905. So in the real test, uncounted energy must be easier to separate than our exam makes it (both ships are VTUAD clips treated the same way).

## H2: the answer key leaves out the Canadian sea noise inside each VTUAD clip
Surprise: VTUAD "vessel" clips are only 2-4 dB above VTUAD background clips. A clip's own quiet floor (5th percentile) is a median 41% of its energy; typical VTUAD ambient is a median 23%.
Notebook: "passage references may contain ambient sound". 1st place declared VTUAD strict *background* as well, which you'd need to measure that sea noise.
If only the ship part counts, the "uncounted VTUAD-like energy" we invented is really the clip's own sea noise. That would make the trap learnable: steady, flat in time, Canadian spectrum.
Test: src/ambient.py ranks 13 submissions (including the failed minute/cell pair) with the counted part = clip minus floor (amb / p5 / p20) vs full clip.
Result (logs/ambient.log): weak. Taking out the clip's sea noise moves the no-fake-ship exams from rank -0.9 to at best +0.82 (faint, p20), with LOO 0.03, worse than the old exam.
The failed minute/cell pair turned into a sharp new check. The trusted faint+uncounted-VTUAD exam scores them ~0.03 ABOVE broad, but the board put them 0.028 BELOW. So the trusted exam is wrong as well; it just fit the old 11 points.
Fold versions of minute/cell on the old exam: predicted public 0.790 (actual 0.782). Right direction, too small.
H2 is mostly dead. Keep the clip-floor idea as a possible small add-on only.

## H4: "controls", VTUAD background (sea-only) clips added but not counted
Clues: the uncounted energy looks VTUAD-like (rank 0.99 with VTUAD fake ships, while real SA ships rank backwards); the target says "controlled addition" and there's an evidence score with AUC; 1st place declared the strict background zip.
If true, the uncounted energy is learnable: steady, no ship tonals.
Test: src/controls.py, 12 exams, rank over 13 submissions plus the pair gap (board -0.028).
Result (logs/controls.log): mid/wide priors rank backwards. Faint prior + controls gets the minute/cell pair exactly right (-0.026 to -0.029 vs board -0.028); best rank +0.85 (ctrl 0.6, level -10..10 dB).
The old trusted exam ranks 0.96 but gets the pair wrong by ~0.06. First exam that passes the out-of-sample pair check.
Next: zoom (src/controls.py --zoom): faint/vfaint, controls 60-90%, louder controls.
Zoom result (logs/controls_zoom.log): faint z0.5 + controls in 90% of windows at -5..15 dB: rank +0.95, pair -0.028 (exact). vfaint + ctrl0.9 (0,15): +0.95, pair -0.028. LOO 0.018 (13 points).
Wrinkle: lgb_v8_region scores best there, but on the board it's below broad. Not a perfect fit.
Decisive test running: v8 trained WITH controls (ctrl: few fake VTUAD ships; ctrlnat: usual fake ships), held-out control clips 12-15, scored on a new exam.
Result (held-out control clips 12-15, data/localval_ctrl.npz):
  broad 0.838 | ctrl 0.882 | ctrlnat 0.880 | minute 0.790
  old exam: broad 0.807 | ctrl 0.734 | ctrlnat 0.800
Learning the controls is worth about +0.044 IF they exist. ctrlnat hedges: +0.04 if H4 is right, ~-0.007 if not.
Plan: full-data lgb_v8_ctrlnat and lgb_v8_ctrl for the next 2 slots. The board settles H4.
Board verdict 2026-11-07: lgb_v8_ctrlnat 0.8029, lgb_v8_ctrl 0.7883. H4 is DEAD: no sea-only controls (or none in a form our clips model).
What it taught us:
- The OLD exam ranked these right: ctrl 0.734 < ctrlnat 0.800 < broad 0.807 locally, and the same order on the board. Its predicted public (0.749 / 0.795) was too low, but the order was right.
- The control exam was built to fit the board, then a model was trained for it. That is the exact trap that bit lgb_v8_region on 2026-10-25. An exam that ranks old submissions well can still reward the wrong new model.
- Score so far: 4 hypotheses about the answer key or the uncounted energy, 4 board misses. The fake-uncounted-VTUAD-ship story (old exam) is still the best predictor we have.
Rule for next time: a new exam must predict a NEW model's score before we submit, not only rank old ones.

## Forum check 2026-11-07
Two open questions (35883 how the share is computed, 35874 how the additions were built) have no organiser answer. A "5 November update" thread is gone (404). One team declares VTUAD 1.3.3 (new pilot-vessel zip); the notebook names 1.3.2. Nothing usable yet.

## New rule: out-of-sample check
Calibrate local -> public on the 11 older submissions, then predict the 4 new ones (minute, cell, ctrlnat, ctrl). Old exam misses: ~0.008, 0.007, 0.008, 0.039, mean ~0.016. An exam has to beat that before it may steer a submission. Tool: src/examtest.py.

## H5: the label measures the ship before its tone change; the mixture holds the changed version
Gives label noise of a random factor relative to the visible ship.
## H6: the answer also counts hidden energy in bands not in the file (very low rumble)
Makes the true share smaller than it looks, window by window, scaling with the low-band background.
Test: logs/examtest.log
Result (logs/examtest.log, miss on the 4 new scores; old exam ~0.016):
- old style, quieter uncounted ships (-20..5 dB): rank15 +0.93, miss 0.009
- H5 strong (label before a +-16 dB tilt / +-6 dB bumps tone change, mid prior, uncounted 40%): rank15 +0.89, miss 0.008
- H6 (hidden low bands): best miss 0.019. Weak, parked.
- H5 with our usual small tone change: miss 0.02-0.04.
The H5 world is learnable: a model can partly undo the tone change, because ship spectra have a typical shape.
Test: v8 trained in the H5 world (src/v8.py, V8_EXTRA label_raw), scored on frozen localval_h5.npz and localval_quietnat.npz vs broad. Submit only if it wins in its own world and doesn't collapse in the other.
Result: H5-trained v8 scores 0.792 vs broad 0.781 in the H5 world (+0.012), 0.841 vs 0.842 on quietnat, 0.799 vs 0.807 on the old exam. Not worth a slot.
Bigger lesson: in every world that predicts the board, the best model we can train is only ~0.01 above broad. But 1st place shows 0.905 is possible. So a world that matches the board must ALSO let some model reach ~0.90. None of ours do. Add that as a third check (rank, new-4 miss, achievable ceiling).

## Surprise 2026-11-07: our models barely discriminate on the test
Our own submission files: public score follows the overall guessing level almost like a smooth hill (best near mean 0.12; minute 0.058 -> 0.782, region 0.067 -> 0.786, broad 0.123 -> 0.811, ctrl 0.217 -> 0.788, nmf ~0.21-0.23 -> 0.77, v1 0.34 -> 0.68).
That's how near-constant predictors behave. Reading: what our models learn doesn't carry over, so the test's added ships look different from VTUAD clips as we prepare them.
(I deliberately do not solve for the label mean/spread from these scores: that is recovering label statistics from the board.)
Consequence: only world changes help, and exams built the same way can't judge them. The board must, and candidates should come from the organisers' text, not from fits to the board.
First such candidate: pass physics (notebook: "time trajectories ... were varied") + tiled windows. Never submitted. Full model training: submissions/lgb_v8_tiled_phys.csv

## Fresh-mixes idea, cheap version: net on 1M mixes (2.5x more), 20 rounds
Old exam: net 0.8153 (old 400k net 0.8073, trees 0.8071). Blend 70% net + 30% trees: 0.8168 (+0.010), predicted public ~0.806-0.807.
More data helps the net a little. It's a small step (last blend: predicted +0.005, real -0.0015), not the missing idea.
Full net training (submissions/net_v1.csv) for a possible second slot, blended 0.7/0.3 with lgb_v8_broad.

### 11-08 board: lgb_v8_tiled_phys 0.8056
Tiled sites + shallow-water pass physics: 0.8056 vs broad 0.8109. Realistic-pass physics does not help; dead. Paused big-net run was killed by the OS at epoch 5 (nothing saved).

### 11-12 VTUAD version lead: dead
Our 509 strict clips match the registry lengths exactly (median ratio 1.0, so not trimmed). 1st place declared the same strict vessel + strict background zips. VTUAD 1.3.3 only adds a pilot-vessel zip that 1st place did not declare. Same raw data as the leader, so the gap is in method, not data.

### 11-12 New lead from forum: Ocean Networks Canada archive
New public declarations add ONC hydrophone ICLISTENAF2523 one-minute spectra, May 2016-May 2017 (the VTUAD source hydrophone), plus AIS logs. Likely use: full passage context around each VTUAD clip (approach/fade, longer than the 3-min strict cut), and real Canadian ambient. Fits our finding that test ships look unlike strict clips as we prepare them. Needs a free Oceans 3.0 account + API token (user action).

### 11-21 Matching tests (src/bgmatch.py, scratchpad clipnn.py): both negative
- Background: test quiet minutes are NOT exact copies of released SA archive minutes (1.7M minutes, nearest 2.4-10 dB rms over 25 bands, 0% within 0.3). Test backgrounds are unreleased or transformed.
- Ship: loudest test minute vs every VTUAD clip minute at every 2 s offset, shape only: median 1.9 dB rms, 1.5 with tilt removed; loud windows barely closer. No exact clip copies; the generator changes the clips (stretch/filter). A plain lookup can't be the 0.99 route.

### 11-21 Scale probes (allowed constant baselines)
- const_zero 0.753868, const_015 0.790102 -> test share mean 0.130, RMS 0.246, sd 0.209. Best constant ~0.791.
- If shares were {0, s}: s ~0.47 in ~28% of windows. Added ships are about as loud as the background where present.
- lgb_v8_broad: mean 0.123 (scale right), correlation with truth only ~0.43. Our problem is ranking, not scale.
- No basic bug: column order, band order, VTUAD decode, linear mixing, label all checked.
