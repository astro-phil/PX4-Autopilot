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
 * @file observations.hpp
 * The observation vector of the flying-wing waypoint policy, computed as the Isaac
 * Lab training environment does (WaypointsEnv._leg and _get_observations), in its
 * frames: body FLU (x forward, y left, z up) and world ENU (z up). PX4 estimates in
 * body FRD and world NED, so everything is converted here. Header only and free of
 * uORB so it can be unit tested directly.
 *
 * The aircraft follows the active leg, the straight 3D line from the leg start (the
 * previous waypoint, or the position the mode was entered at for the first leg) to
 * the active waypoint.
 *
 * Layout, kObservationSize floats, scales and caps from policy.hpp (training config):
 *   [0]      (target airspeed - true airspeed) / airspeed error scale
 *   [1]      cross-track offset of the leg (positive: leg to the left), capped / track error scale
 *   [2]      height of the leg above the aircraft at its along-track position, capped / track error scale
 *   [3..4]   cos and sin of the leg course relative to the heading (positive: to the left)
 *   [5]      leg climb angle [rad]
 *   [6]      along-track distance still to fly (negative past the waypoint), capped / distance scale
 *   [7]      true airspeed [m/s]
 *   [8..10]  unit gravity direction in body FLU, (0, 0, -1) wings level
 *   [11..13] body rates p, q, r in body FLU / body rate scale
 *   [14]     climb rate, world up [m/s]
 *   [15]     1 / max(height above ground, minimum height) [1/m]
 *
 * Change this function and kObservationSize together with the training environment;
 * the policy is checked against kObservationSize at build time.
 */

#pragma once

#include <math.h>

#include <mathlib/mathlib.h>
#include <matrix/matrix/math.hpp>

namespace fw_nn
{

static constexpr int kObservationSize = 16;

// A leg shorter than this horizontally has no direction: its course is taken along world x [m]
static constexpr float kLegMinLength = 1e-3f;

// World NED to world ENU, and body FLU to body FRD (its own inverse)
static inline matrix::Dcmf ned_to_enu()
{
	const float m[9] = {0.f, 1.f, 0.f,
			    1.f, 0.f, 0.f,
			    0.f, 0.f, -1.f
			   };
	return matrix::Dcmf(m);
}

static inline matrix::Dcmf flu_to_frd()
{
	const float m[9] = {1.f, 0.f, 0.f,
			    0.f, -1.f, 0.f,
			    0.f, 0.f, -1.f
			   };
	return matrix::Dcmf(m);
}

/** Rotation from body FLU to world ENU, given the one from body FRD to world NED */
static inline matrix::Dcmf rotation_flu_to_enu(const matrix::Quatf &attitude)
{
	return ned_to_enu() * matrix::Dcmf(attitude) * flu_to_frd();
}

static inline float wrap_pi(float angle)
{
	return atan2f(sinf(angle), cosf(angle));
}

/** Clamp to +-cap, or no clamp for a negative cap */
static inline float cap_symmetric(float value, float cap)
{
	return (cap >= 0.f) ? math::constrain(value, -cap, cap) : value;
}

// Scales and caps of the observations, the training configuration in policy.hpp
struct ObservationScales {
	float airspeed_error; // [m/s]
	float track_error; // [m]
	float track_error_cap; // [m], negative for none
	float distance; // [m]
	float distance_cap; // [m], negative for none
	float body_rate; // [rad/s]
	float inverse_height_min; // [m]
};

struct ObservationInputs {
	matrix::Vector3f position_ned; // vehicle_local_position [m]
	matrix::Vector3f velocity_ned; // vehicle_local_position [m/s]
	matrix::Quatf attitude; // vehicle_attitude, rotation from body FRD to world NED
	matrix::Vector3f angular_velocity_frd; // vehicle_angular_velocity [rad/s]
	float true_airspeed; // airspeed_validated [m/s]
	matrix::Vector3f leg_start_ned; // start of the active leg, same local frame [m]
	matrix::Vector3f waypoint_ned; // active waypoint, end of the leg [m]
	float target_airspeed; // of the active waypoint [m/s]
	float height_above_ground; // [m]
};

// Position relative to the active leg, as WaypointsEnv._leg, in world ENU
struct Leg {
	float cross_track; // [m], positive: leg to the left of the aircraft
	float vertical_track; // [m], height of the leg above the aircraft
	float along_track_remaining; // [m], negative past the waypoint
	float course; // [rad], world ENU, counterclockwise from x (east)
	float climb_angle; // [rad]
};

static inline Leg leg_geometry(const matrix::Vector3f &position_enu, const matrix::Vector3f &leg_start_enu,
			       const matrix::Vector3f &waypoint_enu)
{
	const matrix::Vector3f leg = waypoint_enu - leg_start_enu;
	const float length = matrix::Vector2f(leg(0), leg(1)).norm();
	const bool has_length = length > kLegMinLength;
	const matrix::Vector2f direction = has_length ? matrix::Vector2f(leg(0) / length, leg(1) / length)
					   : matrix::Vector2f(1.f, 0.f);
	const matrix::Vector3f relative = position_enu - leg_start_enu;
	const float along = relative(0) * direction(0) + relative(1) * direction(1);
	const float fraction = has_length ? math::constrain(along / length, 0.f, 1.f) : 1.f;

	Leg result{};
	result.cross_track = direction(1) * relative(0) - direction(0) * relative(1);
	result.vertical_track = leg_start_enu(2) + fraction * leg(2) - position_enu(2);
	result.along_track_remaining = length - along;
	result.course = atan2f(direction(1), direction(0));
	result.climb_angle = atan2f(leg(2), length);
	return result;
}

static inline void build_observation(const ObservationInputs &in, const ObservationScales &scales,
				     float observation[kObservationSize])
{
	const matrix::Dcmf R = rotation_flu_to_enu(in.attitude);
	const Leg leg = leg_geometry(ned_to_enu() * in.position_ned, ned_to_enu() * in.leg_start_ned,
				     ned_to_enu() * in.waypoint_ned);
	// heading: yaw of the body x (nose) axis about world z
	const float heading = atan2f(R(1, 0), R(0, 0));
	const float course_error = wrap_pi(leg.course - heading);
	const matrix::Vector3f gravity_flu = R.transpose() * matrix::Vector3f(0.f, 0.f, -1.f);
	const matrix::Vector3f body_rate_flu = flu_to_frd() * in.angular_velocity_frd;

	observation[0] = (in.target_airspeed - in.true_airspeed) / scales.airspeed_error;
	observation[1] = cap_symmetric(leg.cross_track, scales.track_error_cap) / scales.track_error;
	observation[2] = cap_symmetric(leg.vertical_track, scales.track_error_cap) / scales.track_error;
	observation[3] = cosf(course_error);
	observation[4] = sinf(course_error);
	observation[5] = leg.climb_angle;
	observation[6] = cap_symmetric(leg.along_track_remaining, scales.distance_cap) / scales.distance;
	observation[7] = in.true_airspeed;

	for (int i = 0; i < 3; i++) {
		observation[8 + i] = gravity_flu(i);
		observation[11 + i] = body_rate_flu(i) / scales.body_rate;
	}

	observation[14] = -in.velocity_ned(2);
	observation[15] = 1.f / math::max(in.height_above_ground, scales.inverse_height_min);
}

} // namespace fw_nn
