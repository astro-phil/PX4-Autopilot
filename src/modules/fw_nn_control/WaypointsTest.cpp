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
 * @file WaypointsTest.cpp
 * Unit tests for the waypoint sequencing of the waypoint policy.
 *
 * to run, on a config that enables the module:
 *   cmake -DCMAKE_TESTING=ON build/px4_sitl_neural
 *   ninja -C build/px4_sitl_neural unit-Waypoints
 */

#include <gtest/gtest.h>

#include "waypoints.hpp"

using namespace fw_nn;
using matrix::Vector3f;

static const WaypointConfig kConfig{2.f, 2.f, 10.f};
static const Vector3f kWaypoint(100.f, 50.f, -20.f);

TEST(Waypoints, ReachedWithinRadiusAndAltitude)
{
	bool approached = false;
	EXPECT_EQ(check_waypoint(Vector3f(99.f, 50.5f, -21.5f), kWaypoint, kConfig, approached), WaypointEvent::Reached);
	EXPECT_FALSE(approached);
}

TEST(Waypoints, OverflyingTooHighIsNoHitThenMiss)
{
	bool approached = false;
	// approaching, within the miss radius but 5 m too high
	EXPECT_EQ(check_waypoint(Vector3f(92.f, 50.f, -25.f), kWaypoint, kConfig, approached), WaypointEvent::None);
	EXPECT_TRUE(approached);
	EXPECT_EQ(check_waypoint(Vector3f(100.f, 50.f, -25.f), kWaypoint, kConfig, approached), WaypointEvent::None);
	// leaving the miss radius
	EXPECT_EQ(check_waypoint(Vector3f(111.f, 50.f, -25.f), kWaypoint, kConfig, approached), WaypointEvent::Missed);
	EXPECT_FALSE(approached);
}

TEST(Waypoints, FarAwayIsNeitherHitNorMiss)
{
	bool approached = false;
	EXPECT_EQ(check_waypoint(Vector3f(0.f, 0.f, -20.f), kWaypoint, kConfig, approached), WaypointEvent::None);
	EXPECT_FALSE(approached);
}

TEST(Waypoints, AltitudeIgnoredWhenDisabled)
{
	const WaypointConfig config{2.f, -1.f, 10.f};
	bool approached = false;
	EXPECT_EQ(check_waypoint(Vector3f(100.f, 50.f, -80.f), kWaypoint, config, approached), WaypointEvent::Reached);
}

TEST(Waypoints, MissCheckDisabled)
{
	const WaypointConfig config{2.f, 2.f, 0.f};
	bool approached = false;
	EXPECT_EQ(check_waypoint(Vector3f(95.f, 50.f, -30.f), kWaypoint, config, approached), WaypointEvent::None);
	EXPECT_EQ(check_waypoint(Vector3f(200.f, 50.f, -30.f), kWaypoint, config, approached), WaypointEvent::None);
	EXPECT_FALSE(approached);
}
