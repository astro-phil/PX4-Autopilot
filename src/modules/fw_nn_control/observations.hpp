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
 * Lab training environment does (WaypointsEnv._get_observations), in its frames:
 * body FLU (x forward, y left, z up) and world ENU (z up). PX4 estimates in body FRD
 * and world NED, so everything is converted here. Header only and free of uORB so it
 * can be unit tested directly.
 *
 * Layout, kObservationSize floats, scales and caps from policy.hpp (training config):
 *   [0]      (target airspeed - true airspeed) / airspeed error scale
 *   [1]      altitude error (waypoint minus vehicle, capped) / altitude error scale
 *   [2..3]   cos and sin of the bearing to the waypoint relative to the nose,
 *            positive to the left, 0 within 1 mm horizontally
 *   [4]      min(horizontal distance to the waypoint, cap) / cap
 *   [5]      true airspeed [m/s]
 *   [6..8]   unit gravity direction in body FLU, (0, 0, -1) wings level
 *   [9..11]  body rates p, q, r in body FLU / body rate scale
 *   [12]     climb rate, world up [m/s]
 *   [13]     1 / max(height above ground, minimum height) [1/m]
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

static constexpr int kObservationSize = 14;

// Below this horizontal distance the bearing is undefined and observed as 0 [m]
static constexpr float kBearingMinDistance = 1e-3f;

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

// Scales and caps of the observations, the training configuration in policy.hpp
struct ObservationScales {
	float airspeed_error; // [m/s]
	float altitude_error; // [m]
	float altitude_error_cap; // [m], negative for none
	float distance_cap; // [m]
	float body_rate; // [rad/s]
	float inverse_height_min; // [m]
};

struct ObservationInputs {
	matrix::Vector3f position_ned; // vehicle_local_position [m]
	matrix::Vector3f velocity_ned; // vehicle_local_position [m/s]
	matrix::Quatf attitude; // vehicle_attitude, rotation from body FRD to world NED
	matrix::Vector3f angular_velocity_frd; // vehicle_angular_velocity [rad/s]
	float true_airspeed; // airspeed_validated [m/s]
	matrix::Vector3f waypoint_ned; // active waypoint, same local frame [m]
	float target_airspeed; // of the active waypoint [m/s]
	float height_above_ground; // [m]
};

/** Bearing of the waypoint relative to the nose, positive to the left, in world ENU [rad] */
static inline float waypoint_bearing(const matrix::Dcmf &R_flu_to_enu, const matrix::Vector3f &offset_enu)
{
	const float horizontal_distance = matrix::Vector2f(offset_enu(0), offset_enu(1)).norm();

	if (!(horizontal_distance > kBearingMinDistance)) {
		return 0.f;
	}

	// heading: yaw of the body x (nose) axis about world z
	const float heading = atan2f(R_flu_to_enu(1, 0), R_flu_to_enu(0, 0));
	return wrap_pi(atan2f(offset_enu(1), offset_enu(0)) - heading);
}

static inline void build_observation(const ObservationInputs &in, const ObservationScales &scales,
				     float observation[kObservationSize])
{
	const matrix::Dcmf R = rotation_flu_to_enu(in.attitude);
	const matrix::Vector3f offset_enu = ned_to_enu() * (in.waypoint_ned - in.position_ned);
	const float horizontal_distance = matrix::Vector2f(offset_enu(0), offset_enu(1)).norm();
	const float bearing = waypoint_bearing(R, offset_enu);
	const matrix::Vector3f gravity_flu = R.transpose() * matrix::Vector3f(0.f, 0.f, -1.f);
	const matrix::Vector3f body_rate_flu = flu_to_frd() * in.angular_velocity_frd;

	float altitude_error = offset_enu(2);

	if (scales.altitude_error_cap >= 0.f) {
		altitude_error = math::constrain(altitude_error, -scales.altitude_error_cap, scales.altitude_error_cap);
	}

	observation[0] = (in.target_airspeed - in.true_airspeed) / scales.airspeed_error;
	observation[1] = altitude_error / scales.altitude_error;
	observation[2] = cosf(bearing);
	observation[3] = sinf(bearing);
	observation[4] = math::min(horizontal_distance, scales.distance_cap) / scales.distance_cap;
	observation[5] = in.true_airspeed;

	for (int i = 0; i < 3; i++) {
		observation[6 + i] = gravity_flu(i);
		observation[9 + i] = body_rate_flu(i) / scales.body_rate;
	}

	observation[12] = -in.velocity_ned(2);
	observation[13] = 1.f / math::max(in.height_above_ground, scales.inverse_height_min);
}

} // namespace fw_nn
