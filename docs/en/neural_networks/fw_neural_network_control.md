# FW Neural Network Control

<Badge type="warning" text="Experimental" />

::: warning
This is an experimental module.
Use at your own risk.
:::

The Fixed-wing Neural Network module (`fw_nn_control`) runs a small, pre-trained multilayer perceptron (MLP) as a fixed-wing controller that flies the waypoints of an uploaded mission along the legs between them.
The network replaces the whole controller stack: it observes its track errors to the active leg and the flight state, and its actions go through the same elevon and differential-thrust mixer as in training to the servos and motors.

The module is written for a waypoint policy trained in [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) for a twin-motor flying wing with two elevons, and is tested on the Gazebo [Flying Wing](../sim_gazebo_gz/vehicles.md#flying-wing).
It does not use [TensorFlow Lite Micro](../neural_networks/tflm.md): the weights are exported into C++ source and run by a few lines of dense-layer code, which keeps the module small and free of dependencies.
Networks of fully connected layers with Identity, ReLU, Tanh, ELU or LeakyReLU activations are supported, which covers the actor of most reinforcement learning (RL) policies.

## Building

The module is included in the `px4_sitl_neural` build:

```sh
make px4_sitl_neural gz_flying_wing
```

To add it to another board, add this line to its `.px4board` file:

```sh
CONFIG_MODULES_FW_NN_CONTROL=y
```

The module is started by [`rc.fw_apps`](https://github.com/PX4/PX4-Autopilot/blob/main/ROMFS/px4fmu_common/init.d/rc.fw_apps) when `FW_NN_EN` is set (the default).

## Flying a Mission

1. Upload a mission of waypoints with a ground station.
   The module flies its `NAV_WAYPOINT` items in order, starting at the current mission item.
   A preceding _Change Speed_ item sets the target airspeed of the waypoints that follow it, otherwise the target airspeed is `FW_AIRSPD_TRIM`.
   Other items are ignored, and a landing pattern is not needed.
1. Take off and fly in any other mode, for example a normal takeoff followed by _Hold_.
1. Switch to the _Neural Control_ flight mode (for example `commander mode ext1` in the PX4 shell, or from the ground station).

The module registers _Neural Control_ with the commander in the same way as an [external mode](../ros2/px4_ros2_control_interface.md).
While the mode is active the module publishes `actuator_servos` and `actuator_motors` itself, and the PX4 controllers and control allocation stop publishing them.

The policy flies the active leg: the straight 3D line from the previous waypoint to the active one, as a PX4 mission defines it.
The first leg starts at the position where the mode is entered, as the first leg in training starts at the launch point.
Enter the mode roughly heading towards the first waypoint: training launched within 60° of the first leg.

Waypoints are sequenced as in training.
A waypoint is reached within the horizontal distance `FW_NN_WP_RAD` and the altitude difference `FW_NN_WP_ALT` of it.
It is missed when the vehicle has come within `FW_NN_WP_MISS` and leaves that distance again without reaching it: training ends the episode on a miss, the module goes on to the next waypoint, whose leg then starts at the missed one.
After the last waypoint the vehicle switches to _Hold_.

Keep the mission within what the policy was trained on: legs of a similar length, turns, altitude steps and target airspeeds within the training ranges.
The defaults of `FW_NN_WP_RAD`, `FW_NN_WP_ALT` and `FW_NN_WP_MISS` are the top level of the training curriculum.
A mission changed in flight takes effect the next time the mode is entered.

The mode is unavailable without a trained policy, a mission with at least one waypoint, a global position, and a home position, and while the attitude is outside the [attitude envelope](#attitude-envelope).

::: info
The commander keeps the slot of an external mode by its name (`COM_MODEn_HASH`), so the mode keeps its number across reboots.
After the mode is renamed, for example by a firmware update, it gets the next free slot (`ext2` instead of `ext1`).
Ground stations list the mode by its name, which is not affected.
:::

## Observations

The observations are computed as the training environment computes them, in its frames: body FLU (x forward, y left, z up) and world z up.
The module converts the PX4 estimates (body FRD and world NED) before feeding them to the network.
The vector has 16 elements, built in [`observations.hpp`](https://github.com/PX4/PX4-Autopilot/blob/main/src/modules/fw_nn_control/observations.hpp):

| Index | Observation                                                                                    |
| ----- | ---------------------------------------------------------------------------------------------- |
| 0     | (target airspeed - true airspeed) / airspeed error scale                                       |
| 1     | Cross-track offset of the leg (positive: leg to the left), capped, / track error scale         |
| 2     | Height of the leg above the aircraft at its along-track position, capped, / track error scale  |
| 3-4   | Cos and sin of the leg course relative to the heading, positive to the left                    |
| 5     | Climb angle of the leg [rad]                                                                   |
| 6     | Along-track distance still to fly to the waypoint (negative past it), capped, / distance scale |
| 7     | True airspeed [m/s]                                                                            |
| 8-10  | Unit gravity direction in body FLU: (0, 0, -1) with the wings level                            |
| 11-13 | Body rates in body FLU / body rate scale                                                       |
| 14    | Climb rate [m/s]                                                                               |
| 15    | 1 / height above the ground, with the height clamped from below                                |

The leg height is interpolated along the leg and held at its ends.

The height above the ground comes from a distance sensor when one is valid.
Otherwise the ground is taken as flat at the home altitude.

The scales and caps, the policy rate and the mixer constants are training constants: they are written into `policy.hpp` by the export script, from the training configuration (see [Exporting a Policy](#exporting-a-policy)).

## Actions and Mixer

The network outputs 4 actions.
Each action is assigned a role with `FW_NN_ACTn_FUNC` and multiplied by `FW_NN_ACTn_SCL` (`n` is the action index).
Actions with the same role add up, and each role is clamped to [-1, 1].
The defaults are the training layout `[aileron, elevator, throttle, yaw]`.

| Role     | Effect                                               | Default action |
| -------- | ---------------------------------------------------- | -------------- |
| Aileron  | Positive rolls right                                 | 0              |
| Elevator | Positive pitches nose up                             | 1              |
| Throttle | -1 is off, 0 is the trained throttle trim, 1 is full | 2              |
| Yaw      | Positive yaws nose left, with differential thrust    | 3              |

The roles go through the training mixer, in [`actions.hpp`](https://github.com/PX4/PX4-Autopilot/blob/main/src/modules/fw_nn_control/actions.hpp):

- Elevon left and right = trim + elevon limit × (elevator ∓ aileron), clamped to `FW_NN_EL_MIN` and `FW_NN_EL_MAX` (positive is trailing edge up).
- Motor left and right = collective ∓ differential limit × yaw, clamped to [0, 1].

The elevon angle is sent as the normalized servo command angle / `FW_NN_SV_DEFL`.
Configure the [actuator outputs](../config/actuators.md) so that Servo 1 is the left elevon, Servo 2 the right elevon, Motor 1 the left motor and Motor 2 the right motor, and so that servo command 1 deflects the trailing edge up by `FW_NN_SV_DEFL` (`SIM_GZ_SV_MAXA` in simulation).
The actuator output functions map them to any output channel.

The servo slew rate of the training mixer is left to the physical servo.

## Pilot Throttle

With `FW_NN_THR_MAN` enabled, the pilot's throttle stick sets the collective throttle instead of the policy, and the policy keeps control of the elevons and the differential thrust.
The mode then requires manual control (RC or joystick) and cannot be selected without it.

## Attitude Envelope

With `FW_NN_LIM_EN` enabled (the default) a PX4 flight mode takes over from the policy when the roll or the pitch leaves a set range:

- The roll is beyond `FW_NN_LIM_ROLL` to either side.
- The pitch is above `FW_NN_LIM_PUP` (nose up) or below `-FW_NN_LIM_PDN` (nose down).

The module then switches to the mode set by `FW_NN_LIM_MODE`: _Hold_ (default), _Return_, _Position_, _Altitude_ or _Stabilized_.
The policy keeps flying until the commander has switched.
_Altitude_ and _Stabilized_ need a pilot (RC or joystick), and _Hold_, _Return_ and _Position_ a global position.
If the commander does not switch within 1 s, for example because the mode needs a pilot and none is connected, the module reports itself unable to run and the commander's [failsafe](../config/safety.md) takes over.
_Neural Control_ then stays unavailable until another mode is selected, so the commander does not return to it when the failsafe action starts.

_Neural Control_ cannot be entered while the attitude is outside the range.
Enter it from wings-level flight: a _Hold_ loiter banks the wing, which can be outside a tight roll limit.

## Straight Line Debug Flight

With `FW_NN_DBG_LINE` enabled the mode ignores the mission and flies a straight line, to test the attitude control of the policy on its own.
On entry it takes the current heading and altitude, and keeps a virtual waypoint 80 m ahead on that heading at that altitude: the along-track observation stays saturated, so the waypoint is never reached.

The horizontal position is not used: the vehicle is always taken to be on the line, so the policy only corrects heading and altitude errors, not a sideways drift (for example from wind).
The mode then needs no GNSS fix, no global position and no home position, only the attitude, the angular velocity, the airspeed and a vertical position (barometer).
Without a distance sensor or a home position the height above ground is taken from the origin of the local frame, which is set on the ground at boot.

The parameter takes effect the next time the mode is entered.
A warning is reported each time the mode is entered with it set.

### Fake Airspeed

For tests on the ground, set `FW_NN_DBG_ASPD` to an airspeed (for example the trim airspeed `FW_AIRSPD_TRIM`, 13 to 18 m/s in training) and enable `FW_NN_DBG_LINE`.
The policy is then fed this airspeed instead of the measured one, and the mode no longer needs an airspeed sensor.
Combine it with `FW_NN_MOT_DIS` to tilt and turn the vehicle by hand and watch the elevons respond.
Set `FW_NN_DBG_ASPD` to -1 (the default) to use the measured airspeed.

Also set `FW_NN_DBG_HAGL` to a cruise height, for example 30 m.
The policy is then fed this height above ground instead of the estimated one.
On the ground the estimated height is about 0, and its inverse is an observation far outside training: it saturates the outputs, so the elevons stop following the attitude.
The altitude error to the line still comes from the vertical position, so raising or lowering the vehicle shows up as an altitude error.
Set `FW_NN_DBG_HAGL` to -1 (the default) to use the estimated height.

Both take effect the next time the mode is entered, and a critical warning is reported each time the mode is entered with either set.

::: warning
Do not fly with `FW_NN_DBG_ASPD` or `FW_NN_DBG_HAGL` set: the policy cannot see a stall, an overspeed or the ground.
:::

::: warning
_Hold_, _Return_ and _Position_ need a global position: without GNSS set `FW_NN_LIM_MODE` to _Altitude_ or _Stabilized_ so the [attitude envelope](#attitude-envelope) can still hand over, and keep a pilot ready to take over.
:::

## Dry Tests

With `FW_NN_MOT_DIS` enabled the module commands the motors off (their disarmed value), while it still runs the policy and drives the elevons.
Use it to check the control surface response on the ground, for example by carrying the vehicle along the mission.
A warning is reported each time the mode is entered with the motors disabled.
Only the module's own motor commands are affected: the mode that takes over outside the attitude envelope, and every other mode, still drives the motors.

::: warning
Do not fly with `FW_NN_MOT_DIS` set.
:::

## Exporting a Policy

The module is built with a placeholder policy that outputs zero.
While it is in place the mode reports itself unavailable and cannot be selected.

Export a trained policy with [`export_policy.py`](https://github.com/PX4/PX4-Autopilot/blob/main/src/modules/fw_nn_control/export_policy.py), which overwrites `policy.hpp` and `policy.cpp` in the module folder, and rebuild PX4.
For an [rsl_rl](https://github.com/leggedrobotics/rsl_rl) checkpoint, as saved by Isaac Lab (requires PyTorch):

```sh
python3 src/modules/fw_nn_control/export_policy.py --checkpoint logs/rsl_rl/flying_wing/2026-12-01_10-00-00/model_1500.pt
```

The script reads the actor layers and, if the policy was trained with empirical normalisation, the observation mean and standard deviation.
From the `params` folder of the run it reads the training constants (`env.yaml`: observation scales and caps, mixer, policy rate) and the hidden layer activation (`agent.yaml`).
It prints every constant with its source: check them against the training configuration.
Constants it cannot find take the defaults of the flying-wing waypoint environment.

For other training frameworks, save the weights in a NumPy archive with the arrays `w0`, `b0`, `w1`, `b1`, ... (weights as `[outputs, inputs]`, the `torch.nn.Linear` layout), and optionally `obs_mean` and `obs_std`, and pass the environment configuration with `--env-yaml`:

```sh
python3 src/modules/fw_nn_control/export_policy.py --npz policy.npz --env-yaml env.yaml --activation elu
```

To use different observations or actions, change `observations.hpp` or `actions.hpp`, and `OBSERVATION_SIZE` or `ACTION_SIZE` in `export_policy.py`, together with the training environment.
The build fails if the exported policy does not match the sizes the module uses.

## Safety Checks

The module checks every cycle that the position, attitude, angular velocity and airspeed it feeds the network are valid, recent and finite.
If they are not, or if the network outputs a value that is not finite, it repeats the last command and reports itself unable to run, so the commander leaves the mode.
After a non-finite output the mode stays unavailable until another mode is selected.

See also [Attitude Envelope](#attitude-envelope).

## Logging

The module publishes the observation vector, the network output, the active mission item and the timing of each step in [`FixedWingNeuralControl`](../msg_docs/FixedWingNeuralControl.md).
The topic is logged with the debug [logging profile](../dev_log/logging.md) (`SDLOG_PROFILE` bit 5).

## Parameters

| Parameter         | Description                                                       |
| ----------------- | ----------------------------------------------------------------- |
| `FW_NN_EN`        | Start the module on boot.                                         |
| `FW_NN_ACTn_FUNC` | Role of action `n`: disabled, throttle, aileron, elevator or yaw. |
| `FW_NN_ACTn_SCL`  | Scale of action `n`, negative to reverse it.                      |
| `FW_NN_THR_MAN`   | Pilot sets the collective throttle instead of the policy.         |
| `FW_NN_SV_DEFL`   | Elevon deflection at servo command 1.                             |
| `FW_NN_EL_MIN`    | Elevon travel limit, trailing edge down.                          |
| `FW_NN_EL_MAX`    | Elevon travel limit, trailing edge up.                            |
| `FW_NN_WP_RAD`    | Waypoint acceptance radius.                                       |
| `FW_NN_WP_ALT`    | Waypoint altitude tolerance.                                      |
| `FW_NN_WP_MISS`   | Waypoint miss radius.                                             |
| `FW_NN_LIM_EN`    | Enable the attitude envelope.                                     |
| `FW_NN_LIM_ROLL`  | Largest roll angle to either side.                                |
| `FW_NN_LIM_PUP`   | Highest pitch angle, nose up.                                     |
| `FW_NN_LIM_PDN`   | Lowest pitch angle, nose down (set positive).                     |
| `FW_NN_LIM_MODE`  | Flight mode that takes over outside the envelope.                 |
| `FW_NN_MOT_DIS`   | Motors off in the mode, for dry tests.                            |
| `FW_NN_DBG_LINE`  | Fly a straight line on the entry heading and altitude, no GNSS.   |
| `FW_NN_DBG_ASPD`  | Fake airspeed for the straight line flight, for ground tests.     |
| `FW_NN_DBG_HAGL`  | Fake height above ground for the straight line flight.            |
