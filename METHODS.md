# How every number is calculated

Everything comes from **OpenF1**, which republishes the official timing feed. Data:

| Feed | Rate | What's in it |
|---|---|---|
| car_data | ~3.7 Hz | speed (km/h, whole numbers), throttle %, brake on/off, gear, rpm, DRS |
| location | ~3.7 Hz | x, y, z position of the car (decimetres; converted to metres) |
| laps | per lap | lap and sector times (official, ms), speed traps, lap start time |
| intervals | ~every 4 s | official gap to leader and to the car ahead |
| position | on change | official running order |
| stints, pit, race_control, weather | events | tyres, pit lane times, flags/messages, conditions |

**Rule used throughout:** where an official number exists, it is shown as it is. Anything
derived is labelled, and its accuracy was measured against official numbers (see
*Validation* at the bottom).

---

## 1. Lap table
One row per driver per lap: lap time, sectors, tyre compound and **tyre age** (laps on that
set including the current one), stint, pit in/out laps, track status, position at the lap
end, gap to the car ahead, track temperature.

- **Pit laps:** the pit record's lap is the *in-lap*; the next lap is the *out-lap* (timing
  takes the line in the pit lane, so the stop itself is inside the out-lap).
- **Track status:** race-control messages become intervals: "SAFETY CAR DEPLOYED" → SC,
  "VIRTUAL SAFETY CAR DEPLOYED" → VSC, red flag → RED, until the next track-wide CLEAR or
  GREEN. A lap overlapping one is marked with it. The first green lap after is a **restart**.

## 2. Gaps and positions
- **Position by lap** = official position feed at the moment each lap ends.
- **Gap to leader by lap** = the official gap published nearest to the driver crossing the
  line (within 1.5 s). If none exists, it's computed: (time the driver finished lap n) −
  (time the leader finished lap n). The computed value agrees with official timing to about
  ±0.1 s, because lap start stamps are approximate; the official one is exact.

## 3. Track model
Positions arrive every ~0.27 s, which is 20-90 m apart at racing speed. To measure along the
lap, the app builds a smooth closed **racing line**:
1. Fit a periodic smoothing spline through one clean fast lap.
2. **Refine:** project every position sample of up to 400 clean laps onto it, take the
   median (x, y) in each 5 m slice, and fit again. Hundreds of laps average out position noise.
3. **Calibrate the start/finish line:** at each official lap start, find where the car
   was on the line (interpolating between the two samples around that instant). The median
   of those distances is the origin error (typically 10-30 m); the line is shifted by it.
   After calibration the residual is about 0.1 m.
4. Sample every metre: position, distance `s` from the timing line, and curvature
   `κ = (x′y″ − y′x″) / (x′² + y′²)^1.5` (1/radius).

**Corners** are clear speed minima (≥12 km/h drop, ≥150 m apart) on the reference lap: where
cars really slow down. A chicane counts once, and flat-out kinks don't count, so the numbers
won't match official turn numbers.

## 4. Lap telemetry
- **Lap clock:** t = 0 at the official lap start; samples are interpolated at exactly t = 0
  and t = lap time, so the lap is complete at both ends.
- **Distance** = ∫ v dt (trapezoid rule), then scaled so the lap equals the track length.
  The scale factor is shown (`dist_scale`, normally within ±1%: speed is rounded to 1 km/h).
- **Longitudinal g** = dv/dt ÷ 9.81, after smoothing speed (Savitzky-Golay, 5 samples) because
  differentiating 1 km/h steps is otherwise noise. Peaks are *under*-estimated: at 3.7 Hz the
  sharpest braking spikes fall between samples.
- **Lateral g** = v² × κ ÷ 9.81, with κ taken where the car actually is (its measured x, y,
  projected on the line). **An estimate, about ±20%:** 3.7 Hz positions can't pin down the
  line through a corner precisely. Use it to compare, not as an absolute.

## 5. Comparing two laps (delta time)
Each lap gives time as a function of distance, t(s). On a 2 m grid:
`delta(s) = t_B(s) − t_A(s)`. Positive = B behind. At the end it equals exactly
lap time B − lap time A. **Minisectors:** the lap split into 25 equal lengths; the faster
driver in each is shown on the map.

**Corner metrics** (window = halfway to the previous corner → halfway to the next):
braking point (metres before the slowest point where the brake goes on), entry speed, minimum
speed, exit speed (100 m after the minimum), throttle pick-up (metres after the minimum to 90%
throttle), and time through the corner.

## 6. Race pace
**Clean laps** exclude: lap 1, in/out laps, SC/VSC/red/restart laps, missing times, laps
slower than 107% of the driver's median, and outliers within a stint (robust z-score from the
median absolute deviation > 3.5). Every excluded lap shows its reason.

**Fuel correction.** Lap time = pace + tyre wear + fuel + noise. Within a stint, tyre age
and fuel load both change by exactly one lap per lap, so **no method can separate them using
lap times alone** (they are collinear). So fuel is corrected with physics:
- fuel on board in lap n: `F(n) = F0 × (1 − (n − 0.5)/N)` (burned evenly)
- corrected time: `t_fc = t − k × F(n)` (k = seconds per kg)

Defaults: F0 = 100 kg up to 2025, 70 kg from 2026 (the new race fuel allowance); k = 0.03 s/kg.
Both are editable in the sidebar.

**Race pace** = median fuel-corrected clean lap. **Spread** = interquartile range
(consistency).

**Degradation** per stint = slope of fuel-corrected time vs tyre age, using the **Theil-Sen**
estimator (median of all pairwise slopes) with a 95% interval. It also contains track
evolution, which makes real tyre wear look slightly smaller.

## 7. Pit stops
- Pit lane time and stationary time: from timing.
- **Race time lost** = (in-lap + out-lap) − 2 × the driver's median clean lap within 5 laps
  either side. This includes slowing for the pit entry and the slow out-lap.
- **Typical loss** = median of green-flag stops (SC/VSC stops are cheaper and would bias it).

## 8. Machine learning
**Models**
1. *Physics-informed linear model*, fitted robustly (iteratively re-weighted least squares
   with Huber weights, so traffic laps can't drag it):
   `lap time = driver base pace + compound offset + degradation × tyre age
   + lap effect × lap number + dirty-air penalty × max(0, 2 s − gap ahead)`.
   Every coefficient is a physical quantity. Compounds with < 15 clean laps share the
   reference compound's numbers (not enough data for their own).
   Fuel and tyre wear are only separable because drivers pit on different laps. When that
   information is thin (everyone stops on the same lap), the model would be unidentifiable,
   so the lap effect gets a **weak prior** at the fuel-physics value. It's weak on purpose:
   in the tests, pit-lap variation of a few laps lets the data override a wrong prior.
2. *Gradient-boosted trees* (HistGradientBoosting), with **monotonic constraints** from
   physics: older tyres can't make a lap faster, a later lap (less fuel) can't make it slower.
   Features: tyre age, lap number, track temperature, gap ahead, compound, driver.

**Evaluation:** 5-fold cross-validation that leaves out **whole stints**. A random split would
put neighbouring laps of one stint in both training and test and look far better than it is.
A driver-median baseline shows what "no model" achieves. Importance is measured by permutation
(how much worse the model gets when a feature is shuffled) on the held-out stints.

**Strategy what-if:** the chosen model predicts every green-flag lap for a tyre plan; lap 1
and SC/VSC/red laps keep their real times (strategy doesn't change them), each stop adds the
typical pit loss, and the driver is assumed to be in clean air. The result is compared with
the *same model's* prediction of the real plan, so the model's own bias cancels out. Both
models are always shown; when they disagree, it's too close to call.

**Driving style:** corner metrics from each driver's 3 fastest clean laps (median), each
driver's average corner-speed level removed (otherwise faster cars just cluster together),
z-scored across drivers, compressed with PCA to 2 axes, and grouped with k-means (k chosen by
silhouette score). With ~20 drivers this describes patterns; it doesn't prove anything.

## 9. Replay and live
**Replay:** car positions interpolated every 0.5 s, hidden where the nearest real sample is
more than 3 s away; order and gaps from the official feeds; "PIT" when a car is more than 12 m
off the racing line below 130 km/h.

**Live:** the same calculations on only the data known so far. *Replay as live* filters a
finished session to each moment (laps count only once finished). *OpenF1 live* polls new rows
every 2 s and needs a paid OpenF1 account. Live insights: 5-lap pace, current-stint
degradation, closing rate (slope of the official interval over the last 4 lap ends), and laps
until within 1 s at that rate.

---

## Validation (2024 Italian GP race, OpenF1 session 9590)
| Check | Result |
|---|---|
| Gap to leader at the flag, all 13 finishers on the lead lap | equal to the official classification to 0.001 s |
| Computed (non-official) lap gaps vs official | mean −0.007 s, std 0.07 s |
| Delta time at the end of a lap comparison | equals the lap-time difference exactly (0.080 s) |
| Speed-integrated lap distance vs racing-line length | within 0.1% (`dist_scale` 0.9996-1.0008) |
| Start/finish line calibration residual | 0.13 m (raw offset 30 m, spread IQR 8 m) |
| Lap-on-lap gain learned from data vs fuel physics alone | −0.062 vs −0.057 s/lap |
| Lap-time model error on unseen stints | physics model 0.41 s, boosted 0.49 s, baseline 1.27 s |
| Typical pit loss | 25.8 s |

**2026 Abu Dhabi GP race (session 11436, the new 2026 cars):** finish gaps equal to the official
classification for every lead-lap finisher except NOR, who differs by exactly 5.000 s: a time
penalty added after the flag (the app flags these). Lap comparison end-delta equal to the
lap-time difference; model error on unseen stints 0.60 s (physics) / 0.63 s (boosted) vs 1.34 s
baseline; 2 safety cars detected; 22 cars.

**Penalties:** gaps in the charts are *on-track* timing. Time penalties added afterwards
appear only in the official classification; when they differ the Overview says so.

**Known limits:** 3.7 Hz sampling (short events can fall between samples; peak g values
are estimates); OpenF1 speed in whole km/h; lap start stamps accurate to ~0.1-0.2 s (which is
why official gaps are preferred); live data needs a paid account.
