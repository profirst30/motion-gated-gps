# Motion-gated GPS: switching the receiver on only when the tracker moves

**On a battery-powered LoRaWAN tracker, each position costs a GNSS fix and an uplink. A fixed schedule either wastes fixes while nothing moves or reports stale positions. This repository measures how much a motion trigger saves, and whether a tiny neural network on the microcontroller does better than a plain accelerometer threshold.**

Personal project. Demo page: https://profirst30.github.io/motion-gated-gps/

## The problem

A tracker worn by a person or fixed to an asset spends most of its day still. A position every minute keeps the map fresh while it moves, but repeats the same point for hours when it does not. A position every 15 minutes is cheap, but a short trip can start and end between two fixes.

The usual answer is to let the accelerometer decide: take a fix when motion starts, refresh it while moving, take a last one when motion stops, and stay quiet otherwise. The questions are how much energy this saves, how quickly motion is detected, and what the detector should be.

## What the repository does

1. **Data** (`src/har.py`). Raw 3-axis accelerometer windows from the UCI HAR dataset (30 people, smartphone at the waist), resampled from 50 Hz to 25 Hz, a cheaper accelerometer rate. Windows are 2.56 s long, every 1.28 s. The six activities become three tracker states: still (sitting, standing, lying), walking, stairs (up or down). Training uses the 21 official training subjects; all results are on the 9 test subjects, never seen during training.
2. **Two detectors** (`src/detect.py`).
   - **Threshold**: the standard deviation of the acceleration magnitude over a window, compared with one value fitted on the training subjects. It is the kind of rule an accelerometer wake-up interrupt applies, with the microcontroller asleep.
   - **Tiny CNN**: two 1-D convolutions and a dense layer that output the three states. It is quantized to full INT8 with TensorFlow Lite, then analysed with ST's STEdgeAI for a generic STM32 target (flash, RAM, MACC). It needs the microcontroller to wake up for every window.
3. **Schedules** (`src/policy.py`), replayed on the test subjects as one timeline:
   - a fix every 60 s, whatever happens;
   - a fix every 15 min;
   - **motion-gated**: a fix when motion starts (2 moving windows in a row), every 60 s while moving, and once when it stops (3 still windows in a row); nothing while still. It is run with each detector, and with the true labels as a reference.
4. **Energy** (`src/energy.py`, `src/radio.py`). One position report = one GNSS fix + one LoRaWAN uplink, with typical values from public datasheets:
   - GNSS: u-blox MAX-M10S data sheet (UBX-20035208 R08), Table 15 at 3.0 V, GPS only: 8 mA at VCC during acquisition + 2.1 mA at V_IO; Table 3: time to first fix 1 s hot, 29 s cold.
   - Radio: Semtech SX1276 data sheet (Rev. 7), 29 mA in transmit at +13 dBm, 3.3 V. Airtime from the formula of the same data sheet, EU868, 125 kHz, 11-byte payload (an assumption for latitude, longitude, accuracy and status).
   - Accelerometer: ST LIS2DW12 data sheet, 1.5 µA at 25 Hz in low-power mode 1, 1.8 V.

   The day is an assumption (number of trips and hours moving), and the demo page lets you change it.

## Results

All numbers below are written by `src/report.py` from `results/results.json`.

<!-- results -->
| detector | moving vs still (balanced accuracy) | 3 states (accuracy) | size | runs where |
|---|---:|---:|---|---|
| threshold on std of \|a\| (0.120 g) | 100.0% | n/a | 1 number | in the accelerometer (wake-up interrupt) |
| CNN FP32 | 98.9% | 95.5% | 835 parameters | MCU |
| CNN INT8 | 98.9% | 95.5% (stairs recall 93.9%) | 6,272 B TFLite; 12,948 B flash, 3,040 B RAM with runtime (STEdgeAI) | MCU, 24,811 MACC per window |

Replay of the 9 test subjects (62.9 min, 18 motion episodes):

| schedule | fixes | of which while still | episodes with a fix | median delay to first fix | p95 age of the position while moving |
|---|---:|---:|---:|---:|---:|
| fixed every 60 s | 63 | 32 | 18/18 | 22.4 s | 56 s |
| fixed every 15 min | 5 | 4 | 1/18 | 16.6 s | 800 s |
| motion-gated (threshold) | 53 | 17 | 18/18 | 1.3 s | 56 s |
| motion-gated (cnn_int8) | 56 | 20 | 18/18 | 1.3 s | 56 s |
| motion-gated (oracle) | 53 | 17 | 18/18 | 1.3 s | 56 s |

Energy per position report: GNSS hot fix 30.3 mJ (cold 879 mJ) + uplink 5.9 mJ at SF7 or 141.9 mJ at SF12.

Joules per day for an assumed day of 8 trips totalling 2.0 h (hot fixes; accelerometer included for the gated schedules):

| schedule | SF7 | SF12 |
|---|---:|---:|
| fixed every 60 s | 52.13 J | 247.97 J |
| fixed every 15 min | 3.48 J | 16.53 J |
| motion-gated (threshold) | 5.16 J | 23.65 J |
| motion-gated (cnn_int8) | 10.90 J | 50.97 J |
<!-- /results -->

## What this shows

- **Gating is the big win, not the model.** At the same freshness while moving, the motion-gated schedule takes the first fix of each trip after one window (median) instead of waiting for the next slot. On the test timeline it saves few fixes, because the subjects are still only in short gaps between activities. Over a day where the tracker is still most of the time, the saving is roughly tenfold (energy table). The 15-minute schedule is cheaper still, but it misses almost every trip.
- **On this data, the threshold is enough to start and stop.** It separates still from moving on every test window and triggers no false start. The CNN makes a few errors (still windows taken for stairs) that turn into false starts, and each false start costs two reports. A threshold also runs inside the accelerometer, while the CNN wakes the microcontroller every 1.28 s, which is not counted here.
- **What the CNN adds is context.** It recognises stairs, which a threshold cannot. On a tracker, a change of floor is a reason to rescan Wi-Fi or BLE indoors, where GNSS is useless. That is the use case where a model earns its flash.
- **The radio can cost more than the fix.** At SF12, one 11-byte uplink costs more energy than a hot GNSS fix; at SF7 it is the other way round. Cutting the number of reports helps on both sides.
- **What "while still" means.** The motion-gated schedule takes one fix on purpose after each stop is confirmed; those fixes are counted in the "while still" column. The fixed 60 s schedule spends about half of its fixes on a still tracker.

## Limits

- **Smartphone at the waist, laboratory protocol.** Still means sitting, standing or lying. A tracker on a pallet in a running truck, on a vibrating machine or on an animal sees very different signals, and a fixed threshold would then trigger on vibration. No such public data was used here.
- **Short, transition-heavy timeline.** The test subjects change activity every 15 to 60 seconds, far more often than in a real day. Counts per episode are meaningful; counts per hour are not, which is why the day is an assumption. The CNN false start rate rests on two events in about half an hour of still data.
- **Typical datasheet values, no board measurement.** Hot start assumes recent ephemeris; a cold start costs about 29 times more. The microcontroller's energy for the CNN, sleep currents, receive windows and the LoRaWAN join are not counted. STEdgeAI figures come from `analyze` for a generic STM32 target, not from a run on hardware.
- **Positions are not simulated.** The age of the last fix while moving stands in for position error.

## Reproduce

```
pip install -r requirements.txt
# data: https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip
# unzip it, then unzip "UCI HAR Dataset.zip" inside data/
python -m src.run       # trains, replays, writes results/results.json (STEdgeAI step skipped if not installed)
python -m src.report    # writes the tables above
python -m pytest -q
```

Machine used for the PC latency in `results/results.json`: AMD64 Family 25 Model 80 CPU (as reported by Python), Windows 11, Python 3.13, TensorFlow 2.20, one thread.

## Data

UCI HAR, "Human Activity Recognition Using Smartphones", D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, ESANN 2013. Its README asks that publications cite this paper and prohibits commercial use; this project is a non-commercial study.
