# Cone policy

One Python package tracks cones, plans a path and issues speed, steering and camera-pan commands for the campus Slash. Adapters supply capture-aligned measurements. The package runs on a CPU with Python 3.11+, NumPy and SciPy.

## Install and run

Install this checkout in the interpreter that will run your adapter. The distribution is called `cone-policy` and the import is `cone_policy`.

```bash
python -m pip install .
python -m unittest discover -s tests
```

Create one session per drive. Each call consumes one exposure. This example uses an already-screened motion increment to show the calling convention with a fixed clock.

```python
from cone_policy import Capture, PolicySession

exposure = 1_000_000_000
session = PolicySession(motion_input="screened", clock_ns=lambda: exposure + 20_000_000)
result = session.step(Capture(
    sequence=1, acquisition_ns=exposure, exposure_ns=exposure, dt_s=1/30,
    observations=[(x, y) for x in (0.6, 1.3, 2.0) for y in (-0.6, 0.6)],
    motion={"valid": True, "delta": (0.0, 0.0, 0.0)}, max_age_ns=100_000_000,
    pan_rad=0.0, rgb_half_fov_rad=0.65,
))
command = result.output.command
print(command["speed_m_per_s"], command["steering_rad"], command["pan_command"])
```

Use `PolicySession()` for native screened VIO. Supply `imu_calibration` on startup and IMU samples for each interval. The first exposure establishes a motion baseline. Use `session.reset()` for a manual restart on the same or a different course. It forgets the cone map, learned track width, prior motion, previous command and pan search state. The adapter maintains the physical shaft estimate across a policy restart if the servo is still active.

## Adapter contract

| Input | Meaning |
| --- | --- |
| Capture identity | Match by sensor clock, generation and acquisition sequence before calling `step` once in exposure order. The adapter discards duplicates and late reports from a retired epoch. A changed source, clock, camera generation or estimator epoch clears local map and pan-search evidence. Its boundary capture holds the wheels while the policy establishes a new motion baseline. |
| `observations` | Measured cone surface points (forward, left) in metres at exposure, in the chassis frame whose origin is halfway between the axles. A matched detector result may legitimately contain zero cones. For a spatial detector with aligned RGB-D, `observations.admit_cone` applies the shared class, height and floor tests using the camera-to-chassis transform at exposure. |
| `motion` | `valid` and `delta=(dx_m, dy_m, dyaw_rad)` describing the current chassis pose relative to the preceding exposure, in the preceding chassis frame. Positive yaw turns left. Represent an invalid or missing increment with `valid=False, delta=None`. Feed native increments to screened VIO for a new backend. Use `motion_input="screened"` for replays that already contain accepted motion. |
| IMU | Samples carry `timestamp_ns`, `angular_velocity_rad_per_s` and `specific_force_m_per_s2`. Supply samples through the capture's sensor event, their rate in Hz, and the `base_from_imu` calibration. A moving camera mount uses the shared `ChassisIMU` to compensate for housing motion. |
| Clock and freshness | `dt_s` is the capture period in seconds. Exactly one of `exposure_ns` and `sdk_image_event_ns` supplies the event in the IMU sensor clock. `acquisition_ns` uses the same monotonic clock as the session's `clock_ns`. `max_age_ns` is the matched detector result's permissible age. Use `None` when the result is missing. A result can supply new cone evidence only while its capture age is between zero and its deadline, inclusive. Missing, expired and future-dated results contribute zero observations and hold the wheels. A fresh successful result with zero cones can still use a path supported by previously admitted observations. Expiry during processing holds the outgoing wheels. Evidence admitted while fresh remains in the map and ages normally. |
| Pan and recovery | `pan_rad` is the estimated shaft angle at exposure. `rgb_half_fov_rad` is the calibrated RGB horizontal half field of view. `PanServo` models a command-only servo. Submit the issued pan target at its effective time. Optional pickup recovery also takes the floor estimate from `reposition_recovery.estimate_floor`. |
| Output | Send `result.output.command` after all interlocks. It carries `sequence`, forward `speed_m_per_s`, road-wheel `steering_rad` (left positive), and `pan_command` when pan is active (−1 right to +1 left). `result.decision` and `result.motion` explain the chosen path and motion source. |

A successful `step` consumes the acquisition sequence and records the returned targets as the session’s previous command. Send that command once. An identity mismatch, duplicate or malformed required field raises `ValueError` before the policy consumes the capture. An adapter can correct that input and retry the same unconsumed sequence. Well-formed loss of native tracking or an invalid sensor interval goes through the motion and recovery checks and returns a command. Send returned zero-speed commands too. The adapter owns actuator authority, any watchdog and delivery confirmation. When delivery is uncertain, resolve it before advancing from that command history. Manual `reset()` establishes a new session.

For native motion screening, `base_from_imu` accepts a proper 3 × 3 rotation or a 4 × 4 rigid transform. Pan compensation also needs the IMU position in metres and takes the 4 × 4 form. All entries must be finite. With elementwise absolute tolerance $10^{-4}$, the rotation must satisfy $R^T R=I$ and $\det R=+1$, and the last row of the homogeneous matrix must equal $(0,0,0,1)$. Supply calibration on the first native capture. At an epoch change the session accepts a replacement calibration, or reuses the previous one if omitted. If calibration fails validation, correct it and retry that acquisition. `ChassisIMU.samples` takes integer nanosecond timestamps and advances its correction history only after the entire batch succeeds. Retry a rejected batch from its first sample. [Calibration](src/cone_policy/imu_calibration.py) · [Pan compensation](src/cone_policy/pan_imu.py)

The policy owns motion screening, cone tracking, two-sided and one-sided path selection, pursuit, speed control, pan search, optional pickup recovery and final command checks. Isaac supplies sensor acquisition, detector messages, native odometry and command delivery. The same session can consume matching observations from a ROS node or a DREAM Gym environment. Both adapters are future integrations.

The startup profile groups the policy settings with adapter presets used to reproduce Isaac studies. The adapter applies camera selection, capture cadence, detector options, native tracker configuration and plant settings. The portable session owns the motion, mapping, planning, pan, recovery and command decisions documented here. The package reads it once at import. Set `CONE_POLICY_PARAMETERS` to the path of a complete profile before launching the process to override it. The Isaac adapter saves the effective profile and source hashes with its run. [Default profile](src/cone_policy/policy_parameters.toml) · [Public capture and session API](src/cone_policy/session.py)

## Cone estimates and local IDs

An **observation** is a cone position measured in one capture. A **cone estimate** (`ConeEstimate`) stores its estimated position and covariance. With VO or VIO, the first observation creates the estimate. Each later observation associated with it updates that same estimate. The `observation_count` field starts at 1, increases by 1 for each later match, and stays the same while the cone is unseen.

Read `result.decision["cone_estimates"]` for the estimates and their local `cone_id` values. The pairs in `gate_cone_ids` follow the planned path. Each pair identifies the two cones bounding one gate, and the order within a pair carries no left/right meaning. In one-sided mode, `boundary_cone_ids` lists the cones along the chosen boundary in path order. An estimate keeps its ID while remembered, including when the cone is outside the current view. Once the estimate expires, observing the physical cone again can create a new ID. A manual restart, a new odometry epoch, or reanchoring after handling starts a fresh planner whose cone IDs begin at 1.

With `PolicySession(odometry_mode="off")`, supply `motion={"valid": False, "delta": None}`. Every exposure starts with empty cone and path geometry. Each admitted cone receives a new ID with `observation_count=1`. The planner tries connected Delaunay gates first. If those yield no path, a row of at least three distinct cones in the current exposure can qualify under the usual spacing, heading and clearance checks. An empty, expired or unsupported exposure issues zero drive. The session retains the estimated track width for later one-sided offsets, the previous issued command for speed control, and camera pan/search state. A manual restart clears these session values.

## Read a footprint prediction

`result.decision["cone_contact"]` describes the planner’s sweep over the braking horizon. `selected_sweep` is `"clear"` when the planner selected a driving arc and `None` when it selected none. Freshness, recovery and the final output checks still govern the command sent to the wheels.

`rejected_sweeps` counts candidate footprint checks in this decision, grouped by their geometric result.

| Field | Meaning |
| --- | --- |
| `possible_flange_brush` | The body reaches an estimated cone flange while its centre has positive clearance throughout the checked arc. |
| `cone_center_in_footprint` | The body reaches or encloses a cone centre at a checked pose, or on the exact straight sweep. |
| `clearance_uncertain` | The finest sampling bound leaves the clearance unresolved. |

For example, a clear selected sweep and two possible brushes mean that two candidate sweeps were rejected and the planner found another arc to drive. Multiple candidates can encounter the same estimated cone. For the issued action read `result.output.command`. Measured physical contact requires independent evidence. [Footprint geometry and selection](src/cone_policy/policy.py)

## Native visual support and pose continuity

An adapter with detailed tracking telemetry reports `motion["visual_support"]` on every capture, including the first. It classifies the estimator's contribution for that exact image pair. The table shows the combinations observed on the physical USB ZED 2i at 720p30 with Stereolabs SDK 5.6 GEN_3, the preferred estimator for that configuration. The adapter owns the SDK mapping and backend selection. [Jah comparison](https://github.com/pbeuchat43/robot_deployment/blob/12c21dd00dd4fa17453439beb0a7b9eaab73e779/docs/evidence/2026-12-03-zed-usb/gen3-comparison.md)

| Detailed odometry / fusion states | Adapter reports | How the session uses the pose |
| --- | --- | --- |
| `OK / VISUAL` or `OK / VISUAL INERTIAL` | `visually_supported` | A fresh pose can anchor the next increment. |
| `OK / INERTIAL` | `inertial_only` | Discard native translation and yaw, even while the inertial pose moves. |
| `INSUFFICIENT_FEATURES / UNAVAILABLE` | `visual_loss` | Discard native motion, including a plausible zero from a frozen pose. |
| Missing, unrecognized or unmatched detailed telemetry | `unknown` | Discard native motion until visual evidence returns. |

**When is an increment eligible?** The adapter computes the chassis delta from the immediately preceding original capture. Both poses must belong to consecutive capture IDs in the same tracking epoch and both must have visual support. At startup, after a gap or restart, and on first reacquisition, the current supported pose establishes an anchor. Its incoming delta is discarded. The next consecutive supported capture can supply an eligible increment. If only an absolute pose is available, send `pose_available=True, valid=False, delta=None` to establish the anchor. With no pose, send `pose_available=False, valid=False, delta=None`. When `pose_available` is omitted, the session infers a pose only from a valid finite increment. An adapter that differences absolute poses must replace its previous pose with the new visual anchor. [Public session tests](tests/test_visual_support.py)

In raw VO and raw VIO an ineligible interval holds speed and steering at zero. Screened VIO can use its existing bounded cone/gyro bridge while both sources independently support the interval. The capture that establishes the new anchor may also be bridged. Eligible later native increments still pass the normal plausibility, gravity and confirmation checks. Loss of bridge evidence or exhaustion of its budget triggers the existing stop latch. Returning vision alone cannot clear that latch. Pickup recovery sees only eligible native intervals when evaluating slide or rest. For diagnostics read `result.motion["visual_support"]` for native evidence, `native_interval_rejection` for the endpoint check, and `source` on screened output for the motion actually used.

Once a source begins reporting detailed support, an omitted report is `unknown`. Native input with SDK image-event timing uses this rule from the first capture. Existing D455/OAK inputs that have never supplied detailed support continue under their existing motion checks, including when they report only `visual_support_known=False`. An accepted-motion replay (`motion_input="screened"`) can replay a recorded cone/gyro bridge during native visual loss.

### Timing the physical ZED pair

Pass the original UVC sequence as `Capture.sequence`, set `exposure_ns=None`, and pass the SDK stereo-pair IMAGE timestamp as `sdk_image_event_ns`. Both physical per-eye exposure midpoints are unknown. The backend must join the exact capture in its source, camera generation and clock domain. Its native motion dictionary repeats `source_id`, `camera_generation`, `clock_domain`, `capture_sequence` and `sdk_image_event_ns`, including when the estimator result is missing. Sequence and IMAGE time advance in that camera timeline even if the estimator restarts. The session uses the event as the IMU interval boundary. Isaac continues to pass its simulated exposure in `exposure_ns`. The physical production profile and IMU timing qualification are owned by deployment and the hardware adapters. [Capture contract tests](tests/test_stereo_pair_event.py) · [Physical timing measurements](https://github.com/pbeuchat43/robot_deployment/blob/12c21dd00dd4fa17453439beb0a7b9eaab73e779/docs/evidence/2026-12-03-zed-usb/README.md#exposure-and-clock-evidence)

### Reproduce the cover case

The published Jah take contained 1,500 pairs. Detailed support was absent for every one of the 266 binocular-dark pairs (zero-based frames 1193–1458), while top-level pose remained `OK`. Both modes reported visual support again at frame 1467, 267 ms after clearing began. The public test feeds the measured loss intervals to the session with synthetic increments, timestamps, IDs and cone observations. It checks that frame 1467 anchors the pose and frame 1468 is eligible. Other session tests exercise the bridge, its stop latch, signed g+1 rejection and confirmed resumption. Run the following from the repository root after installing this checkout. [Measured scores](https://github.com/pbeuchat43/robot_deployment/blob/12c21dd00dd4fa17453439beb0a7b9eaab73e779/docs/evidence/2026-12-03-zed-usb/gen3-scored.json) · [Executable cover case](tests/test_jah_cover.py)

```bash
python -m unittest discover -s tests
```

## The first VIO gravity estimate

A backend can attach `capture_sequence`, `clock_domain`, `camera_generation`, `tracking_epoch` and optionally `estimator_generation` to the native motion dictionary. Include `gravity_state` (`available`, `unavailable` or `unknown`) and `first_gravity_sequence` (integer or `None`). Repeat that first acquisition ID on subsequent reports from the same epoch. Capture sequences refer to sensor acquisitions and can have gaps. Match each motion report to the enclosing capture before passing it to the session.

If the first gravity estimate belongs to acquisition *g*, the screened policy rejects the native increment ending at *g+1*, in either direction. It tries the existing cone/gyro bridge and issues a stop if motion cannot be supported. Subsequent returns to native motion go through the regular confirmation checks. Withheld telemetry leaves *g* unknown and the usual screens active. A report arriving after *g+1* cannot change an issued command or move the veto to a later frame. The original Isaac binding and its archived recordings report a per-capture gravity vector instead. [Motion screen](src/cone_policy/motion_filter.py) · [Gravity contract tests](tests/test_gravity_contract.py)
