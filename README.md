# On-Device Vibration-Based Fault Monitor for a Robot Drive Motor

My project is an on-device fault monitor for a drive DC motor. This is also applied at a larger scale in industrial applications where they use vibration monitoring for exactly this like bearing wear or misalignment. Here, the XIAO computes FFT features from vibration readings from an MPU6050 accelerometer. It then runs an int8 MLP that classifies a mechanical fault (friction rub), an electrical fault (added series resistance) or normal operation. The XIAO also measures motor current with a current-sense resistor, but those current readings were unreliable so current was used only by the simple safety rules instead of the model.

![Bench setup](docs/images/setup_labeled.jpg)

*Bench setup. The XIAO board and the breadboard on the rover share the same ground; the remaining wires going up to the rover are for the MPU6050 accelerometer, which is inside the chassis, zip-tied to the motor next to the screwdriver.*

## Results at a glance

| | |
|---|---|
| Final evaluation (frozen v3.3, 40 trials) | 39/40: 20/20 at hi, 19/20 at lo |
| False actions in normal trials | 0 of 20 |
| Median delay | 1.6–1.8 s (3.4 s for elec at lo) |
| Model | MLP 12-16-16-3, int8, 531 params, 756 B |
| Inference only | 90 µs median, 96 µs p95 |
| Processing per window | 4.41 ms median (1.7% of the 256 ms window) |
| Flash / RAM | 342,046 B (10%) / 30,476 B (9%) |

## Demo

| Mechanical fault → STOP | Electrical fault → SLOW |
|---|---|
| <img src="docs/media/stop_mech.gif" width="260"> | <img src="docs/media/slow_elec.gif" width="260"> |
| Trial 6 (hi): box slid to FIRM, the screwdriver rubs the wheel. 3 windows in a row classified mech with p ≥ 0.90 → red LED, motor off, latched. Logged delay after the rub: 1.85 s. | Trial 8 (hi): J1a and J1b pulled, 8.3 Ω now in series with the motor. Gate passes after 3 elec windows → blue LED, duty capped at 40%, latched. Logged delay after the fault: 2.36 s. |

Full demo video (4 min): normal run, both faults at both speeds, the repeat tests and the stall failure case: [docs/media/demo.mp4](docs/media/demo.mp4)

<!-- To play the full demo inline on GitHub: edit this README on github.com, drag docs/media/demo.mp4 into the editor here, and G

itHub will insert a video link. -->

## Application and System

When a fault is detected, XIAO stops the motor for a mechanical fault or slows it for an electrical fault.

When something is rubbing against the wheel, the XIAO stops the motor as the safest choice because such can possibly overheat the motor or damage the part that it is rubbing against. If there was an electrical fault detected, it caps the motor speed at 40% because a bad connector isn't immediately destructive compared to a mechanical fault, but still is a warning sign, especially if it gets hot under high current. Stopping would be overkill, so at least for this case, the robot can still move. What the other/background class really means for this scope is a healthy motor needs to run at low speed 40% and high speed 60%. The lo and hi are my two operating conditions. With all of this, it must never trigger an action.

For the mechanical fault, I used a screwdriver taped firmly onto a box with LIGHT/FIRM marks on the table to mark the distances. This gave a stable, repeatable friction rub against the wheel whether it was lightly or firmly affecting it. For producing an electrical fault, I used bypass jumper wires that acted like shorts and were parallel to series resistors. When I pull these jumper wires, it puts 3.3 Ω (J1a) or 8.3 Ω (J1a + J1b) into the motor circuit. Faults like stalled motor or wire being disconnected are handled by simple rules while the classifier handles the subtle ones. Only the classifier's gate can stop or slow the motor, apart from an overcurrent safety trip. The rules only turn on a warning LED and log the event.

<img src="docs/images/rub_closeup.jpg" alt="Screwdriver rub on the wheel and status LEDs" width="420">

*Mechanical fault: the screwdriver fixed to the box rubs the wheel hub. Status LEDs (green / blue / red) on the breadboard.*

*Classes and gated actions. STOP and SLOW latch until re-armed with the breadboard button or by entering r in the Serial Monitor.*

| Class | How produced | Action (LED) |
|---|---|---|
| normal (other) | jumpers in, no contact | none (green) |
| mech | box at LIGHT/FIRM mark rubs hub | STOP: motor off (red) |
| elec | pull J1a (3.3 Ω) or J1a+J1b (8.3 Ω) | SLOW: duty ≤ 40 % (blue) |

### Hardware

| Part | Role |
|---|---|
| Seeed XIAO ESP32-S3 | sampling, FFT, inference, gate, LEDs |
| MPU6050 accelerometer (I2C, ±4 g, 1 kHz) | vibration sensor, zip-tied to the motor |
| PN2222 transistor + flyback diode | low-side PWM motor driver (20 kHz) |
| 2 Ω shunt | motor current sense into A0 |
| 3.3 Ω (J1a) and 5 Ω (J1b) resistor banks with bypass jumpers | electrical fault |
| Red / blue / green LEDs, push button | status and re-arm |

**Pin map (XIAO):** D1 PWM → transistor base · A0 shunt sense · D4/D5 I2C (SDA/SCL) · D3 red · D6 blue · D7 green · D9 re-arm button to GND

<img src="docs/images/rig_overview.jpg" alt="Rig overview" width="340"> <img src="docs/images/monitor_board.jpg" alt="Monitor breadboard" width="300">

*Left: the rig running healthy (green LED); the MPU6050 is mounted under the chassis next to the motor. Right: the monitor breadboard with the XIAO ESP32-S3, status LEDs and re-arm button.*

## Classifier

Motor current was planned as an input but dropped: with a freely spinning wheel, added resistance mainly lowers the motor's speed rather than its current, and the 1 kHz current readings land on random on/off moments of the 20 kHz PWM. Current is therefore used only by the safety rules.

Vibration is my main sensor because a motor's health shows up in how it shakes. When my test case motor was running at high speed, it was ranging 207-219 Hz peak. This range can easily be impacted by rubs that add friction, spread energy into other frequencies, and make the vibration irregular. For series resistance, whenever I added it, it slowed the motor and vibration got quieter.

For data collection, I recorded 74 development runs of 15 seconds each: 23 normal, 23 mech, 28 elec, at both speeds. These runs span across several mounting sessions for the accelerometer. My extra training data came from 2,800 windows of earlier evaluations I aborted, plus 306 healthy check-run windows, for 7,114 windows in total. The final v3.3 evaluation (final_v3) was recorded after v3.3 and its gate settings were frozen (was only for analysis). I changed the model after seeing those earlier evaluations so their trials were reused as development data.

How the model changed from v1 to v3.3, and why each change was made, is in the [development log](docs/development-log.md).

For input format and preprocessing, each of my windows had 256 samples at 1,000 per second which is 256 ms of vibration per decision (transformed with a Hann-windowed FFT). There were 12 inputs: the speed setting for lo or hi, the overall vibration level, the peak frequency, the spectral centroid, and 8 band powers (62.5 Hz bands, 0–500 Hz). Each band is a fraction of the total vibration power. Remounting the sensor changed how loud all the vibration was, which fooled the first model, but it did not change the spectrum's shape, and fractions keep only the shape.

The model was a small, MLP, basic neural network with 12 inputs, two hidden ReLU layers of 16 neurons, and 3 outputs. The Softmax function in this case takes the 3 output raw scores from the network's output layer and computes probabilities that sum to 1. The gate reads the probabilities which are then compared against the threshold τ. When training the model in scikit-learn, I used input-noise augmentation (3 noisy copies per window) as the earlier version gave p = 1.0 on unfamiliar healthy inputs. The data/runs recorded after the final sensor re-mount were weighted three times, and the trained network was quantized to int8 (531 parameters, 756 B) and exported to C.

For validation and testing fairly, I trained on everything except one group of runs, tested on that group, and repeated for every group. Whole runs are held out, never single windows because windows from the same run are nearly identical. Results on held-out development windows: balanced accuracy 0.921, AUC 0.998 for mech and 0.960 for elec. The main error is elec → normal (222/1,540 windows) where 93% of it came from the smaller 3.3 Ω fault. This slowed the motor only slightly, comparable to the healthy motor's own speed drift. Holding out each of the 23 runs recorded after the final re-mount and passing its scores through the firmware gate gave 22/23 correct actions and no false action in 7 normal runs. The miss came from the earliest run for taking out jumper wire at the 3.3 Ω bank at high speed. For per class recall: normal 94.5%, mech 97.0%, elec 84.6%.

![Held-out confusion matrix](docs/images/dev_confusion_v3.3.png)

*Held-out confusion matrix for 4,008 development windows; the main error is elec windows called normal (14%), mostly from the 3.3 Ω fault.*

For limitations and untested conditions, it was tested on a bench and not on a robot driving on the ground with real load. This also was working with one motor and one sensor mount. The faults were clean and step change only so no intermittent connectors or gradual wear.

Latency was measured on the board with its microsecond timer and memory comes from the compiler report; processing uses 1.7% of each 256 ms window. To confirm the board runs the validated model, the firmware's C inference code matched Python on 40 test inputs, and the board's start-up self-test gave the same probabilities as the model run on my computer.

*Deployed configuration, timing and resources.*

| Item | Value |
|---|---|
| Window | 256 samples at 1 kHz = 256 ms |
| Processing per window | 4.41 ms median (1.7 % of window) |
| Inference only | 90 µs median, 96 µs p95 |
| Model | MLP 12-16-16-3, int8, 531 params, 756 B |
| Flash | 342,046 B (10 % of 3,342,336) |
| RAM (globals) | 30,476 B (9 % of 327,680) |
| Gate | τ = 0.90, K = 3, 1 s settle, skip < 60 mg |

## Timing and Event Policy

Scheduling is continuous: 1 kHz sampling, 256-sample windows, and the model runs on every window. The observed interval is 256 ms (255–257 over 5,780 intervals) and processing takes 4.41 ms. A fault shorter than ~1 s can't trigger an action (3 windows needed).

For the gate, it accepts a window only if the top class is mech or elec with p ≥ τ = 0.90 so normal can never trigger an action. An action needs 3 accepted windows in a row of the same class. Each start begins with a kick before the motor runs (80% speed for 0.4 s) and the speed changes are not classified at all. The 1s settle period skips them and that is a design choice that keeps start-up and speed-change transients out of the classifier. The gate also skips windows below 60 mg where the wheel is not turning.

For latching, suppress, and rearming, STOP/SLOW stay latched until the button is pressed on the bread board or I enter r in the serial monitor input. There are no repeated actions while latched, but a rub can escalate SLOW → STOP; rearming resets the gate and a fault still present is caught again.

*Event gate, run once per 256 ms window.*

```
every window (256 ms):
    if not running, or < 1 s since a speed change,
       or vib < 60 mg, or MPU fault:
        streak = 0; skip window
    p = model(x)          # p_normal, p_mech, p_elec
    c = argmax(p)
    ok = (c != normal) and (p[c] >= 0.90)
    if c == elec and in_limp:
        ok = false        # repeat suppression
    if ok and c == last:
        streak = streak + 1
    else:
        streak = 1 if ok else 0
        last = c
    if streak >= 3:
        if c == mech: STOP       # motor off, latched
        if c == elec: SLOW       # duty <= 40%, latched
on re-arm (button or 'r'):
    clear latch; streak = 0;       1 s settle
```

τ = 0.90 and K = 3 because in 74 held-out dev runs, K = 1 led to 5 false actions out of 23 normal runs; K = 3, τ = 0.90 led to 0 false actions and 2 misses out of 51. For error costs, a false STOP stops the robot needlessly, a false SLOW limits it to 40%, a missed rub keeps grinding, a missed resistance fault keeps heating the connector, and a rub mistaken for elec keeps grinding at 40%. Each extra window adds 256 ms of delay and K = 2 missed one fewer, but K = 3 was kept for false-alarm margin.

![Gate settings](docs/images/gate_sweep.png)

*Gate settings on 74 held-out development runs: false actions (top) and missed faults (bottom) versus τ; the dotted line marks the chosen τ = 0.90 with K = 3.*

## System Evaluation

The configuration (model v3.3, τ = 0.90, K = 3) was frozen before the 40 final trials. For 40 trials, 20 were at high and then 20 at low where it was in blocks of normal, mech, normal, elec, which gives 20 normal + 20 faults over 2 conditions. Each trial is a separate motor start: countdown, fault applied on GO, held 10 seconds, and then motor stopped and rearmed.

I had trials that were repeated so the first valid attempt still counts. If the press to cause rub friction stalled the wheel, that was not counted because mech means a rub on a turning wheel. Nine lo attempts were stalls. The three counts were 39/40 counting the first valid attempt, 36/40 counting every first attempt including stalls, 44/45 over all valid attempts. Trials 22, 24, 34 and 36 were repeated, either to re-film them or because I applied the fault late. Since the first valid attempt counts, no repeat replaced a counted result.

*Final evaluation, primary attempts (v3.3, τ = 0.90, K = 3).*

| Speed | Class | n | Correct | Missed | False/wrong | Delay median (range), s |
|---|---|---|---|---|---|---|
| hi | normal | 10 | 10 | 0 | 0 | – |
| hi | mech | 5 | 5 | 0 | 0 | 1.85 (1.59–1.85) |
| hi | elec | 5 | 5 | 0 | 0 | 1.59 (1.33–9.53) |
| lo | normal | 10 | 10 | 0 | 0 | – |
| lo | mech | 5 | 5 | 0 | 0 | 1.85 (1.54–3.64) |
| lo | elec | 5 | 4 | 1 | 0 | 3.35 (1.33–6.20) |
| Total | | 40 | 39 | 1 | 0 | |

The table shows 39/40: 20/20 at hi and 19/20 at lo, where the miss was trial 36 (3.3 Ω at lo). My normal trials passed 20/20 with zero false actions and was the strongest result in this project. 12 single windows passed τ during normal running, but never 3 in a row. Delay median lasted 1.6 – 1.8 seconds (3.4 seconds for elec at lo) and slowest were 9.5 s and 6.2 s (elec, p hovering near 0.90).

At τ = 0.90, final windows gave elec precision 162/172, recall 162/287 (56%) and FPR 10/1,626, and mech precision 17/19, recall 17/25 and FPR 2/1,888. AUC was 0.95/0.97 for elec (hi/lo) and 1.00 for mech at hi. Only 56% of elec windows were caught, yet 9/10 elec trials succeeded, because the gate needs 3 in a row, not all. Mech has only 25 windows (STOP ends the run fast), so mech lo AUC (0.70) rests on 17 windows.

For the repeat tests, if the rub is held, then it goes STOP and nothing more happens while latched. If re-armed with the rub still there, then it goes STOP again in 1.9 seconds. When resistance is held, it is SLOW and re-detected 1.75 seconds after re-arm. If I re-arm after removing the fault, nothing happens.

![Final-evaluation confusion matrices](docs/images/final_confusion.png)

*Final-evaluation window confusion matrices at hi and lo speed; most errors are elec windows called normal at lo.*

![Final ROC curves](docs/images/final_roc.png)

*One-vs-rest ROC curves for the final windows; dots mark τ = 0.90, and n+ is the number of fault windows (mech lo has only 17).*

There were nine low attempts that stalled the wheel like trial 22. When the box was pressed at lo, p_mech hit 1.0 in 2 windows and then the wheel stopped. For the gate, vibration fell below 60 mg, so those windows were skipped as stall windows and the streak never reached 3. Only a STALL warning appeared. If no STOP, then the motor stays powered against a stalled wheel which could heat up. My LIGHT/FIRM marks were calibrated at hi and at lo the motor has less torque, so the same press stalls it. So in the rules layer, it could treat "STALL while the motor is commanded to run, for ≥ 2 windows" as STOP. With this, a stalled, powered motor would always be shut off even when the model never gets its 3 windows, but potentially, it could stop on harmless stalls too like a slow start or possibly weak battery. I would replay the 9 logged stall attempts, which should all trigger STOP, and run deliberate start-up stalls to count unwanted stops.

The main takeaway from this was that the model's biggest problems came from setup changes and not the model itself: retying the sensor mount led to false SLOWs in evaluation 1, a loose ziptie led to a new ~400 Hz rattle which signaled a false SLOW, and motor speed drifted from 219 to 207 Hz, making a healthy motor look like a small resistance fault. Each was fixed by recording new data in the changed setup.

## Failure Analysis

For trial 36, it missed SLOW. After J1a (3.3 Ω) was pulled at lo, 31 of 39 windows had elec as the top class, but p_elec bounced around 0.9: some windows above, some just below. For the gate, it never got 3 windows ≥ 0.90 in a row, so it reset each time. The motor kept running at 40% with an unflagged resistance fault, and the redo was caught only after 9.5 seconds. A small resistance looks like a slightly slow healthy motor. To fix this, I would add up the evidence, acting when 4 of the last 5 windows passed τ or when the sum of p_elec over the last 5 windows reached 4.0. One dip below 0.90 would then no longer reset the streak, so trials like 36 would be caught. The trade off from this is that scattered healthy windows could also add up and more risk of a false SLOW. I would replay the logged windows (74 dev runs + 20 final normal trials) through the new rule and count false actions and then run new J1a-at-lo trials and count misses and delays.

![Failure traces](docs/images/failure_traces.png)

*Failure traces (shaded: after onset; dotted: τ). (a) Trial 36: p_elec hovers near τ, never 3 windows in a row → SLOW missed. (b) Trial 22: the press stalls the wheel → only a STALL warning, no STOP.*

## Repository layout

```
firmware/
  fault_monitor_v3/     final firmware (model v3.3)
  data_collect/         firmware for recording labeled development runs
  xiao_hw_test/         hardware test (MPU6050, LEDs, button, motor PWM, current)
  archive/              earlier versions (v1, v2.1)
tools/
  collect.py            records labeled runs over serial into data/
  trials.py             runs the 40 final trials and the repeat test
training/               training, validation and int8 export scripts (v1, v2, v3)
data/                   74 development runs + manifest.csv
results/
  dev_v1/ dev_v2/ dev_v3/   development results per model version
  final_eval_v3.3/          every window and event from the final trials, including repeated attempts
docs/                   images, demo GIFs and video, development-log.md
```

## How to run

1. Flash `firmware/xiao_hw_test` (board: XIAO_ESP32S3, USB CDC On Boot enabled) and check the MPU6050, LEDs, button and motor.
2. Flash `firmware/data_collect` and run `python tools/collect.py` (needs `pyserial`) to record labeled runs into `data/`.
3. Train with the scripts in `training/` and copy the exported `model_weights.h` into the firmware folder.
4. Flash `firmware/fault_monitor_v3`. Serial commands: `1` start lo, `2` start hi, `s` stop, `r` re-arm, `?` config.
5. Run `python tools/trials.py` for the 40 trials and `python tools/trials.py --repeat` for the repeat test.

## References

1. InvenSense, "MPU-6000 and MPU-6050 Product Specification," Rev. 3.4, 2013.
2. Seeed Studio, "Getting Started with Seeed Studio XIAO ESP32S3." https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/
3. Espressif Systems, "Arduino core for the ESP32 (arduino-esp32)," v3.3.10. https://github.com/espressif/arduino-esp32
4. J. W. Cooley and J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series," Math. Comput., vol. 19, no. 90, pp. 297–301, 1965.
5. F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier transform," Proc. IEEE, vol. 66, no. 1, pp. 51–83, 1978.
6. B. Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference," in Proc. IEEE CVPR, 2018, pp. 2704–2713.
7. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.
8. C. R. Harris et al., "Array programming with NumPy," Nature, vol. 585, pp. 357–362, 2020.
9. J. D. Hunter, "Matplotlib: A 2D graphics environment," Comput. Sci. Eng., vol. 9, no. 3, pp. 90–95, 2007.
