/****************************************************************************
 *
 *   Copyright (c) 2026 PX4 Development Team. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in
 *    the documentation and/or other materials provided with the
 *    distribution.
 * 3. Neither the name PX4 nor the names of its contributors may be
 *    used to endorse or promote products derived from this software
 *    without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 * FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 * COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 * BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
 * OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
 * AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 * ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 ****************************************************************************/

/**
 * @file ActionsChecksTest.cpp
 * Unit tests for the action roles, the training mixer and the observation checks.
 *
 * to run, on a config that enables the module:
 *   cmake -DCMAKE_TESTING=ON build/px4_sitl_neural
 *   ninja -C build/px4_sitl_neural unit-ActionsChecks
 */

#include <gtest/gtest.h>
#include <cmath>

#include <mathlib/mathlib.h>

#include "actions.hpp"
#include "checks.hpp"

using namespace fw_nn;

// Training layout [aileron, elevator, throttle, yaw] and mixer constants
static const int32_t kTrainingRoles[kActionSize] = {2, 3, 1, 4};
static const float kUnitScales[kActionSize] = {1.f, 1.f, 1.f, 1.f};
static const MixerConfig kMixer{0.35f, {0.f, 0.f}, 0.f, 0.25f, math::radians(-14.f), math::radians(24.f), math::radians(25.f)};
static constexpr float kTol = 1e-6f;

static ActuatorCommands run(const float actions[kActionSize], const MixerConfig &mixer = kMixer,
			    float manual = NAN)
{
	ActionRoles roles{};
	EXPECT_TRUE(map_actions(actions, kTrainingRoles, kUnitScales, roles));
	return mix(roles, mixer, manual);
}

TEST(Mixer, ElevatorRaisesBothTrailingEdges)
{
	const float actions[kActionSize] = {0.f, 0.5f, 0.f, 0.f};
	const ActuatorCommands c = run(actions);
	EXPECT_NEAR(c.elevon[0], 0.175f, kTol);
	EXPECT_NEAR(c.elevon[1], 0.175f, kTol);
	EXPECT_NEAR(c.servo[0], 0.175f / math::radians(25.f), kTol);
}

TEST(Mixer, AileronRollsRight)
{
	// left trailing edge down, right up
	const float actions[kActionSize] = {0.4f, 0.f, 0.f, 0.f};
	const ActuatorCommands c = run(actions);
	EXPECT_NEAR(c.elevon[0], -0.14f, kTol);
	EXPECT_NEAR(c.elevon[1], 0.14f, kTol);
}

TEST(Mixer, ElevonTravelLimits)
{
	// full elevator and full opposite aileron mix to 0.7 rad on one side, beyond the travel
	const float up[kActionSize] = {-1.f, 1.f, 0.f, 0.f};
	EXPECT_NEAR(run(up).elevon[0], math::radians(24.f), kTol);
	EXPECT_NEAR(run(up).elevon[1], 0.f, kTol);
	const float down[kActionSize] = {1.f, -1.f, 0.f, 0.f};
	EXPECT_NEAR(run(down).elevon[0], math::radians(-14.f), kTol);
}

TEST(Mixer, ThrottleCurveWithTrim)
{
	const float off[kActionSize] = {0.f, 0.f, -0.5f, 0.f};
	EXPECT_NEAR(run(off).motor[0], 0.f, kTol); // trim 0: negative throttle is off

	MixerConfig trimmed = kMixer;
	trimmed.throttle_trim = 0.4f;
	const float zero[kActionSize] = {0.f, 0.f, 0.f, 0.f};
	EXPECT_NEAR(run(zero, trimmed).motor[0], 0.4f, kTol);
	const float half_down[kActionSize] = {0.f, 0.f, -0.5f, 0.f};
	EXPECT_NEAR(run(half_down, trimmed).motor[0], 0.2f, kTol);
	const float half_up[kActionSize] = {0.f, 0.f, 0.5f, 0.f};
	EXPECT_NEAR(run(half_up, trimmed).motor[0], 0.7f, kTol);
}

TEST(Mixer, YawPositiveIsNoseLeft)
{
	// right motor above, left below the collective
	const float actions[kActionSize] = {0.f, 0.f, 0.6f, 0.4f};
	const ActuatorCommands c = run(actions);
	EXPECT_NEAR(c.motor[0], 0.6f - 0.1f, kTol);
	EXPECT_NEAR(c.motor[1], 0.6f + 0.1f, kTol);
}

TEST(Mixer, ActionsClampedBeforeMixing)
{
	const float actions[kActionSize] = {0.f, 0.f, 3.f, -3.f};
	const ActuatorCommands c = run(actions);
	EXPECT_NEAR(c.motor[0], 1.f, kTol); // 1 + 0.25, clamped
	EXPECT_NEAR(c.motor[1], 0.75f, kTol);
}

TEST(Mixer, PilotThrottleReplacesCollective)
{
	const float actions[kActionSize] = {0.f, 0.f, 0.8f, 0.4f};
	const ActuatorCommands c = run(actions, kMixer, manual_collective(0.f)); // stick at half
	EXPECT_NEAR(c.motor[0], 0.5f - 0.1f, kTol);
	EXPECT_NEAR(c.motor[1], 0.5f + 0.1f, kTol);
	EXPECT_FLOAT_EQ(manual_collective(-1.f), 0.f);
	EXPECT_FLOAT_EQ(manual_collective(1.f), 1.f);
}

TEST(Roles, RemappedOrderAndSigns)
{
	// a policy that outputs [throttle, yaw, elevator, aileron], trained with nose down elevator
	const int32_t functions[kActionSize] = {1, 4, 3, 2};
	const float scales[kActionSize] = {1.f, 1.f, -1.f, 0.5f};
	const float actions[kActionSize] = {0.3f, -0.2f, 0.4f, 0.8f};
	ActionRoles roles{};
	ASSERT_TRUE(map_actions(actions, functions, scales, roles));
	EXPECT_FLOAT_EQ(roles.throttle, 0.3f);
	EXPECT_FLOAT_EQ(roles.yaw, -0.2f);
	EXPECT_FLOAT_EQ(roles.elevator, -0.4f);
	EXPECT_FLOAT_EQ(roles.aileron, 0.4f);
	EXPECT_TRUE(roles.has_throttle);
}

TEST(Roles, NoThrottleRoleIsOff)
{
	const int32_t functions[kActionSize] = {2, 3, 0, 4};
	const float actions[kActionSize] = {0.f, 0.f, 1.f, 0.f};
	ActionRoles roles{};
	ASSERT_TRUE(map_actions(actions, functions, kUnitScales, roles));
	EXPECT_FALSE(roles.has_throttle);
	EXPECT_FLOAT_EQ(mix(roles, kMixer, NAN).motor[0], 0.f);
}

TEST(Roles, NonFiniteRejected)
{
	ActionRoles roles{};
	const float actions[kActionSize] = {0.f, NAN, 0.f, 0.f};
	EXPECT_FALSE(map_actions(actions, kTrainingRoles, kUnitScales, roles));
	const float finite[kActionSize] = {0.f, 0.f, 0.f, 0.f};
	const float bad_scales[kActionSize] = {1.f, INFINITY, 1.f, 1.f};
	EXPECT_FALSE(map_actions(finite, kTrainingRoles, bad_scales, roles));
}

static ObservationSnapshot good(uint64_t now)
{
	ObservationSnapshot o{};
	o.position_timestamp = now - 1000;
	o.xy_valid = o.z_valid = o.v_xy_valid = o.v_z_valid = true;
	o.position[2] = -30.f;
	o.velocity[0] = 12.f;
	o.attitude_timestamp = now - 1000;
	o.q[0] = 1.f;
	o.angular_velocity_timestamp = now - 1000;
	o.airspeed_timestamp = now - 1000;
	o.true_airspeed = 13.f;
	return o;
}

static constexpr uint64_t kNow = 100000000;

TEST(Checks, GoodObservations)
{
	EXPECT_EQ(check_observations(good(kNow), kNow), ObservationFault::None);

	// a stamp ahead of now is not stale
	ObservationSnapshot o = good(kNow);
	o.airspeed_timestamp = kNow + 5000;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::None);
}

TEST(Checks, EachFault)
{
	ObservationSnapshot o = good(kNow);
	o.v_z_valid = false;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::PositionInvalid);

	o = good(kNow);
	o.position_timestamp = kNow - kMaxLocalPositionAge - 1;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::PositionStale);

	o = good(kNow);
	o.velocity[1] = NAN;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::PositionNotFinite);

	o = good(kNow);
	o.attitude_timestamp = 0;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::AttitudeStale);

	o = good(kNow);
	o.q[3] = NAN;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::AttitudeNotFinite);

	o = good(kNow);
	o.angular_velocity_timestamp = kNow - kMaxAngularVelocityAge - 1;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::AngularVelocityStale);

	o = good(kNow);
	o.angular_velocity[0] = INFINITY;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::AngularVelocityNotFinite);

	o = good(kNow);
	o.airspeed_timestamp = kNow - kMaxAirspeedAge - 1;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::AirspeedStale);

	o = good(kNow);
	o.true_airspeed = NAN;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::AirspeedNotFinite);
}

TEST(Checks, HorizontalNotRequired)
{
	// the straight line debug flight runs without GNSS: no horizontal position or velocity
	ObservationSnapshot o = good(kNow);
	o.xy_valid = o.v_xy_valid = false;
	o.position[0] = NAN;
	o.velocity[1] = NAN;
	EXPECT_EQ(check_observations(o, kNow), ObservationFault::PositionInvalid);
	EXPECT_EQ(check_observations(o, kNow, false), ObservationFault::None);

	// the vertical position is still required
	o.z_valid = false;
	EXPECT_EQ(check_observations(o, kNow, false), ObservationFault::PositionInvalid);

	o = good(kNow);
	o.velocity[2] = NAN;
	EXPECT_EQ(check_observations(o, kNow, false), ObservationFault::PositionNotFinite);
}

TEST(ActionsChecksTest, AttitudeEnvelope)
{
	const AttitudeEnvelope envelope{true, math::radians(60.f), math::radians(30.f), math::radians(-30.f)};

	EXPECT_FALSE(outside_envelope(0.f, 0.f, envelope));
	EXPECT_FALSE(outside_envelope(math::radians(59.f), math::radians(29.f), envelope));
	EXPECT_FALSE(outside_envelope(math::radians(-59.f), math::radians(-29.f), envelope));

	EXPECT_TRUE(outside_envelope(math::radians(61.f), 0.f, envelope));
	EXPECT_TRUE(outside_envelope(math::radians(-61.f), 0.f, envelope));
	EXPECT_TRUE(outside_envelope(0.f, math::radians(31.f), envelope));
	EXPECT_TRUE(outside_envelope(0.f, math::radians(-31.f), envelope));
	EXPECT_TRUE(outside_envelope(NAN, 0.f, envelope));
	EXPECT_TRUE(outside_envelope(0.f, INFINITY, envelope));

	// Asymmetric pitch range
	const AttitudeEnvelope nose_down{true, math::radians(60.f), math::radians(20.f), math::radians(-40.f)};
	EXPECT_FALSE(outside_envelope(0.f, math::radians(-35.f), nose_down));
	EXPECT_TRUE(outside_envelope(0.f, math::radians(25.f), nose_down));

	// Disabled: never outside
	AttitudeEnvelope disabled = envelope;
	disabled.enabled = false;
	EXPECT_FALSE(outside_envelope(math::radians(170.f), math::radians(80.f), disabled));
	EXPECT_FALSE(outside_envelope(NAN, NAN, disabled));
}
