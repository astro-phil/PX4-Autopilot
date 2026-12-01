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
 * @file waypoints.hpp
 * Waypoint sequencing of the flying-wing waypoint policy, as the Isaac Lab training
 * environment does it (WaypointsEnv._get_dones). Header only and free of uORB so it
 * can be unit tested directly.
 *
 * A waypoint is reached within the horizontal radius and, if set, within the altitude
 * tolerance of its altitude. It is missed when the vehicle has come within the larger
 * miss radius and leaves it again without reaching it. Training ends the episode on a
 * miss; the module goes on to the next waypoint. Both radii are horizontal, so they
 * describe vertical cylinders around the waypoint.
 */

#pragma once

#include <math.h>

#include <matrix/matrix/math.hpp>

namespace fw_nn
{

struct WaypointConfig {
	float radius; // [m] horizontal acceptance radius
	float altitude_tolerance; // [m], negative to ignore the altitude
	float miss_radius; // [m], not above radius to disable the miss check
};

enum class WaypointEvent {
	None,
	Reached,
	Missed,
};

/**
 * Check the active waypoint. approached says whether the vehicle has been within the
 * miss radius of it, and is cleared when an event activates the next waypoint.
 */
static inline WaypointEvent check_waypoint(const matrix::Vector3f &position_ned, const matrix::Vector3f &waypoint_ned,
		const WaypointConfig &config, bool &approached)
{
	const matrix::Vector3f offset = waypoint_ned - position_ned;
	const float distance = matrix::Vector2f(offset(0), offset(1)).norm();

	bool reached = distance < config.radius;

	if (config.altitude_tolerance >= 0.f) {
		reached = reached && (fabsf(offset(2)) <= config.altitude_tolerance);
	}

	bool missed = false;

	if (config.miss_radius > config.radius) {
		const bool inside = distance <= config.miss_radius;
		missed = approached && !inside && !reached;
		approached = approached || inside;
	}

	if (reached || missed) {
		approached = false;
		return reached ? WaypointEvent::Reached : WaypointEvent::Missed;
	}

	return WaypointEvent::None;
}

} // namespace fw_nn
