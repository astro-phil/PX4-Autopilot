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
 * @file ObservationsTest.cpp
 * Unit tests for the observation vector of the waypoint policy, in particular the
 * conversion from PX4's body FRD and world NED to the body FLU and world ENU frames of
 * the training environment.
 *
 * to run, on a config that enables the module:
 *   cmake -DCMAKE_TESTING=ON build/px4_sitl_neural
 *   ninja -C build/px4_sitl_neural unit-Observations
 */

#include <gtest/gtest.h>

#include <mathlib/mathlib.h>

#include "observations.hpp"

using namespace fw_nn;
using matrix::Eulerf;
using matrix::Quatf;
using matrix::Vector3f;

static constexpr float kTol = 1e-5f;
static const ObservationScales kScales{2.f, 20.f, 20.f, 50.f, 2.f, 0.1f};

// Level, nose north, 14 m/s, 30 m above the ground, waypoint 40 m north and 5 m higher
static ObservationInputs level_north()
{
	ObservationInputs in{};
	in.position_ned = Vector3f(0.f, 0.f, -30.f);
	in.velocity_ned = Vector3f(14.f, 0.f, -0.5f);
	in.attitude = Quatf(Eulerf(0.f, 0.f, 0.f));
	in.angular_velocity_frd = Vector3f(0.2f, 0.4f, -0.6f);
	in.true_airspeed = 14.f;
	in.waypoint_ned = Vector3f(40.f, 0.f, -35.f);
	in.target_airspeed = 15.f;
	in.height_above_ground = 30.f;
	return in;
}

TEST(Observations, LevelNorthWaypointAhead)
{
	float o[kObservationSize];
	build_observation(level_north(), kScales, o);

	EXPECT_NEAR(o[0], (15.f - 14.f) / 2.f, kTol); // airspeed error
	EXPECT_NEAR(o[1], 5.f / 20.f, kTol); // waypoint 5 m higher
	EXPECT_NEAR(o[2], 1.f, kTol); // straight ahead
	EXPECT_NEAR(o[3], 0.f, kTol);
	EXPECT_NEAR(o[4], 40.f / 50.f, kTol);
	EXPECT_NEAR(o[5], 14.f, kTol);
	// gravity in body FLU, wings level: (0, 0, -1)
	EXPECT_NEAR(o[6], 0.f, kTol);
	EXPECT_NEAR(o[7], 0.f, kTol);
	EXPECT_NEAR(o[8], -1.f, kTol);
	// FRD rates to FLU: q and r change sign, then / 2 rad/s
	EXPECT_NEAR(o[9], 0.1f, kTol);
	EXPECT_NEAR(o[10], -0.2f, kTol);
	EXPECT_NEAR(o[11], 0.3f, kTol);
	EXPECT_NEAR(o[12], 0.5f, kTol); // climbing
	EXPECT_NEAR(o[13], 1.f / 30.f, kTol);
}

TEST(Observations, WaypointToTheLeftIsPositiveBearing)
{
	// nose east, waypoint north: 90 deg to the left
	ObservationInputs in = level_north();
	in.attitude = Quatf(Eulerf(0.f, 0.f, math::radians(90.f)));
	in.waypoint_ned = Vector3f(40.f, 0.f, -30.f);
	float o[kObservationSize];
	build_observation(in, kScales, o);
	EXPECT_NEAR(o[2], 0.f, kTol);
	EXPECT_NEAR(o[3], 1.f, kTol);

	// waypoint south: to the right
	in.waypoint_ned = Vector3f(-40.f, 0.f, -30.f);
	build_observation(in, kScales, o);
	EXPECT_NEAR(o[3], -1.f, kTol);
}

TEST(Observations, BearingZeroRightAboveWaypoint)
{
	ObservationInputs in = level_north();
	in.waypoint_ned = Vector3f(0.f, 0.f, -40.f);
	float o[kObservationSize];
	build_observation(in, kScales, o);
	EXPECT_NEAR(o[2], 1.f, kTol);
	EXPECT_NEAR(o[3], 0.f, kTol);
	EXPECT_NEAR(o[4], 0.f, kTol);
}

TEST(Observations, GravityFollowsBankAndPitch)
{
	ObservationInputs in = level_north();
	float o[kObservationSize];

	// right bank: gravity points to the right wing, body FLU -y
	in.attitude = Quatf(Eulerf(math::radians(30.f), 0.f, 0.f));
	build_observation(in, kScales, o);
	EXPECT_NEAR(o[7], -0.5f, kTol);
	EXPECT_NEAR(o[8], -cosf(math::radians(30.f)), kTol);

	// nose up: gravity points backwards, body FLU -x
	in.attitude = Quatf(Eulerf(0.f, math::radians(30.f), 0.f));
	build_observation(in, kScales, o);
	EXPECT_NEAR(o[6], -0.5f, kTol);

	// inverted
	in.attitude = Quatf(Eulerf(math::radians(180.f), 0.f, 0.f));
	build_observation(in, kScales, o);
	EXPECT_NEAR(o[8], 1.f, kTol);
}

TEST(Observations, CapsAndClamps)
{
	ObservationInputs in = level_north();
	in.waypoint_ned = Vector3f(400.f, 0.f, -130.f); // 100 m higher, 400 m away
	in.height_above_ground = 0.f;
	float o[kObservationSize];
	build_observation(in, kScales, o);
	EXPECT_NEAR(o[1], 1.f, kTol); // capped at 20 m, / 20 m
	EXPECT_NEAR(o[4], 1.f, kTol); // capped at 50 m
	EXPECT_NEAR(o[13], 10.f, kTol); // 1 / 0.1 m

	ObservationScales uncapped = kScales;
	uncapped.altitude_error_cap = -1.f;
	build_observation(in, uncapped, o);
	EXPECT_NEAR(o[1], 5.f, kTol);
}
