# Development log

How the monitor went from the first model to the frozen v3.3. Most of the problems came from setup changes (sensor mounting, a loose zip tie, motor speed drift), not from the model itself. Each fix was to record new data in the changed setup and retrain.

All versions share the same network shape (MLP 12 → 16 → 16 → 3, int8) and the same acquisition: 1 kHz sampling, 256-sample windows, Hann-windowed FFT over three accelerometer axes.

## Hardware bring-up

Before any model work, `firmware/xiao_hw_test` checked each part of the rig: I2C scan and MPU6050 readings, LEDs, button, motor PWM through the PN2222 driver, and shunt current. Problems found and fixed on the bench:

- Reversed flyback diode. Its stripe was in the transistor's collector row instead of on the supply side, which shorts the supply when the transistor turns on.
- Loose MPU6050 mount, loose bypass jumpers and a battery lead problem.

The data-collection and monitor firmware both include an overcurrent trip (1000 mA instant, or 700 mA sustained for 3 windows) that latches the motor off. It protects the transistor and shunt during testing.

## v1: absolute band power

- Data: 31 development runs (1,669 windows after cleaning), recorded in cycles at both speeds. Runs 22, 28 and 29 (firm rub at 40%) included stalled windows, which were dropped along with one window on each side. Run 30 is the clean redo of that condition.
- Inputs: speed, log vibration level, peak frequency, spectral centroid and 8 absolute log band powers.
- Validation: leave-one-cycle-out, holding out whole runs.
- Held-out result: balanced accuracy 96.4%, AUC 0.999 (mech) and 0.995 (elec). int8 and float predictions agreed on 99.7% of windows.
- Baselines on the same folds:

| Method | Balanced accuracy |
|---|---|
| int8 MLP | 96.4% |
| Depth-3 decision tree (same 12 features) | 76.1% |
| Vibration-RMS + low-current threshold rule (tuned per speed) | 46.9% |

![v1 baselines](images/baselines_v1.png)

- Gate: τ = 0.80, K = 3.
- What went wrong: the sensor mount was re-tied before the first evaluation. That changed how loud all the vibration was, and the model produced false SLOWs. Absolute band power depended on the mounting, not just the motor.

![v1 feature separation](images/features_v1.png)

## v2 / v2.1: band fractions

- Change: each band input became the fraction of total spectral power in that band (log10). Mounting changes the overall level, but not the spectrum's shape, and fractions keep only the shape.
- Data: retrained on mount-1 and mount-2 runs.
- v2.1: added 6 more mount-2 runs at 40% (51 runs, 2,743 windows) and raised K from 3 to 4. Held-out balanced accuracy 95.2%, AUC 0.996 (mech) and 0.993 (elec).
- What went wrong: the model was over-confident on healthy inputs it hadn't seen, giving p = 1.0 where it should have been unsure. The v2.1 evaluation was stopped.

## v3: input-noise augmentation

- Change: trained on all development runs plus windows from the earlier evaluation trials, with Gaussian input-noise augmentation (σ = 0.3 in standardized units, 3 noisy copies per window) and stronger L2 regularization (α = 1e-2). This smooths the decision boundary and reduces confident calls on unfamiliar inputs.
- Gate: chosen on held-out groups, τ = 0.90, K = 3, kept from here on.
- Held-out results: balanced accuracy 0.941 on the 2,743 development windows, but only 0.60–0.65 on the 2,800 windows from the earlier evaluation trials. Those trial windows came from the shifted setups, which is exactly the data the later versions had to learn.

## v3.1 – v3.3: matching the current setup

- v3.1: added healthy windows from a pre-evaluation check run, so the model saw the rig as it was right before testing.
  - Rules fix: the open-sense-wire warning used *mean* current, which aliases to near zero at 40% duty (1 kHz sampling against 20 kHz PWM). It now uses peak-to-peak current, since some samples always land in the PWM on-phase.
- v3.2: the MPU6050 was re-tightened (mount 3), and 23 new runs were recorded in that mount and weighted ×3.
- v3.3 (final): added healthy windows from the v3.2 check run, then frozen for the final evaluation.

Two setup problems surfaced during these iterations, and both were fixed with new data rather than model changes:
- A loose zip tie added a ~400 Hz rattle that the model read as an electrical fault (false SLOW).
- Motor speed drifted from about 219 Hz to 207 Hz, making a healthy motor look like a small resistance fault.

## v3.3 final numbers

- Development, held out by run group: balanced accuracy 0.921 on 4,008 held-out development windows, AUC 0.998 (mech) / 0.960 (elec) (7,114 windows in the full training set)
- Gate on 74 held-out runs: K = 1 gave 5 false actions in 23 healthy runs; τ = 0.90, K = 3 gave 0 false actions and 2 misses in 51 fault runs
- Holding out each of the 23 mount-3 runs and replaying them through the firmware gate: 22/23 correct, 0 false actions in 7 healthy runs
- Final trials: 39/40 (see the main README for the counting rules and the two alternative counts)

## Next steps

- Evidence accumulation in the gate: act when 4 of the last 5 windows pass τ, so a single dip doesn't reset the streak (would have caught trial 36). Test by replaying the logged runs and counting false actions.
- Stall → STOP rule: treat a stall while the motor is commanded to run as STOP, so a powered motor is never left against a stalled wheel. Test by replaying the 9 logged stall attempts and running deliberate start-up stalls.
- Test on a robot driving with real load, with more than one motor and mount, and with intermittent and gradual faults.
