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
 * @file checks.hpp
 * Checks the controller runs before it trusts its observations and its output.
 * Header only and free of uORB so they can be unit tested directly.
 */

#pragma once

#include <math.h>
#include <px4_platform_common/defines.h>
#include <stdint.h>

namespace fw_nn
{

// Oldest observation the network is run on [us]
static constexpr uint64_t kMaxLocalPositionAge = 100000;
static constexpr uint64_t kMaxAttitudeAge = 50000;
static constexpr uint64_t kMaxAngularVelocityAge = 10000;
static constexpr uint64_t kMaxAirspeedAge = 200000;

// The controller runs on angular velocity updates. If they stop, a delayed run
// this long after the last one is what notices.
static constexpr uint64_t kAngularVelocityWatchdog = 2 * kMaxAngularVelocityAge;

enum class ObservationFault : uint8_t {
	None = 0,
	PositionInvalid = 1,
	PositionStale = 2,
	PositionNotFinite = 3,
	AttitudeStale = 4,
	AttitudeNotFinite = 5,
	AngularVelocityStale = 6,
	AngularVelocityNotFinite = 7,
	AirspeedStale = 8,
	AirspeedNotFinite = 9,
};

// What the network is fed, copied out of the uORB topics
struct ObservationSnapshot {
	uint64_t position_timestamp;
	bool xy_valid;
	bool z_valid;
	bool v_xy_valid;
	bool v_z_valid;
	float position[3];
	float velocity[3];
	uint64_t attitude_timestamp;
	float q[4];
	uint64_t angular_velocity_timestamp;
	float angular_velocity[3];
	uint64_t airspeed_timestamp;
	float true_airspeed;
};

static inline bool all_finite(const float *values, int count)
{
	for (int i = 0; i < count; i++) {
		if (!PX4_ISFINITE(values[i])) {
			return false;
		}
	}

	return true;
}

// A stamp of zero has never been set. A stamp ahead of now is not stale.
static inline bool fresh(uint64_t now, uint64_t stamp, uint64_t max_age)
{
	return (stamp != 0) && ((now <= stamp) || ((now - stamp) <= max_age));
}

// Without horizontal_required (the straight line debug flight) only the vertical position and
// velocity are checked: the horizontal ones are not used then, so no GNSS is needed.
static inline ObservationFault check_observations(const ObservationSnapshot &o, uint64_t now,
		bool horizontal_required = true)
{
	if (!o.z_valid || !o.v_z_valid || (horizontal_required && (!o.xy_valid || !o.v_xy_valid))) {
		return ObservationFault::PositionInvalid;
	}

	if (!fresh(now, o.position_timestamp, kMaxLocalPositionAge)) {
		return ObservationFault::PositionStale;
	}

	const bool vertical_finite = PX4_ISFINITE(o.position[2]) && PX4_ISFINITE(o.velocity[2]);
	const bool horizontal_finite = all_finite(o.position, 2) && all_finite(o.velocity, 2);

	if (!vertical_finite || (horizontal_required && !horizontal_finite)) {
		return ObservationFault::PositionNotFinite;
	}

	if (!fresh(now, o.attitude_timestamp, kMaxAttitudeAge)) {
		return ObservationFault::AttitudeStale;
	}

	if (!all_finite(o.q, 4)) {
		return ObservationFault::AttitudeNotFinite;
	}

	if (!fresh(now, o.angular_velocity_timestamp, kMaxAngularVelocityAge)) {
		return ObservationFault::AngularVelocityStale;
	}

	if (!all_finite(o.angular_velocity, 3)) {
		return ObservationFault::AngularVelocityNotFinite;
	}

	if (!fresh(now, o.airspeed_timestamp, kMaxAirspeedAge)) {
		return ObservationFault::AirspeedStale;
	}

	if (!PX4_ISFINITE(o.true_airspeed)) {
		return ObservationFault::AirspeedNotFinite;
	}

	return ObservationFault::None;
}

// Attitude range the policy may fly in before a PX4 controller takes over [rad]
struct AttitudeEnvelope {
	bool enabled;
	float roll_max; // largest bank angle to either side
	float pitch_max; // highest pitch, nose up
	float pitch_min; // lowest pitch, nose down (negative)
};

// Roll and pitch as Euler angles of the body FRD frame in NED, pitch positive nose up.
// A non finite angle counts as outside.
static inline bool outside_envelope(float roll, float pitch, const AttitudeEnvelope &envelope)
{
	if (!envelope.enabled) {
		return false;
	}

	if (!PX4_ISFINITE(roll) || !PX4_ISFINITE(pitch)) {
		return true;
	}

	return (fabsf(roll) > envelope.roll_max) || (pitch > envelope.pitch_max) || (pitch < envelope.pitch_min);
}

} // namespace fw_nn
