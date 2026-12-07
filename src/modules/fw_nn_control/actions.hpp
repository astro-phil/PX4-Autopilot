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
 * @file actions.hpp
 * How the network output reaches the actuators: the action roles and the mixer of the
 * Isaac Lab training environment (flyingwing.control.PlaneControl), elevon mixing and
 * differential thrust without feedback. Header only and free of uORB so it can be unit
 * tested directly.
 *
 * Each action is assigned a role by FW_NN_ACT<n>_FUNC and multiplied by
 * FW_NN_ACT<n>_SCL, actions with the same role add up, and each role is clamped to
 * [-1, 1]. The default roles are the training layout [aileron, elevator, throttle, yaw]:
 *   aileron   + rolls right (left elevon trailing edge down, right up)
 *   elevator  + pitches nose up (both elevon trailing edges up)
 *   throttle  -1, 0, 1 -> 0, throttle trim, 1, piecewise linear
 *   yaw       + yaws nose LEFT (right motor above, left motor below collective)
 *
 * Mixer, with the training constants in policy.hpp:
 *   elevon left/right = trim + elevon limit * (elevator -/+ aileron), clamped to the
 *                       elevon travel, positive trailing edge up
 *   motor left/right  = collective -/+ differential limit * yaw, clamped to [0, 1]
 * The elevon angle becomes the normalized servo command angle / FW_NN_SV_DEFL, so the
 * actuator output configuration has to map servo command 1 to FW_NN_SV_DEFL (positive
 * trailing edge up). Servo 1 and Motor 1 are the left side, Servo 2 and Motor 2 the right.
 * The servo slew rate of the training mixer is left to the physical servo.
 */

#pragma once

#include <math.h>
#include <px4_platform_common/defines.h>
#include <stdint.h>

namespace fw_nn
{

static constexpr int kActionSize = 4;
static constexpr int kSides = 2; // left, right

enum class ActionFunction : int32_t {
	Disabled = 0,
	Throttle = 1,
	Aileron = 2,
	Elevator = 3,
	Yaw = 4,
};

struct ActionRoles {
	float aileron;
	float elevator;
	float throttle;
	float yaw;
	bool has_throttle;
};

struct MixerConfig {
	float elevon_limit; // deflection for a full-scale mixed command [rad]
	float elevon_trim[kSides]; // at zero action [rad]
	float throttle_trim; // throttle at a zero throttle action
	float differential_limit; // per-motor throttle offset at full yaw
	float elevon_min; // elevon travel, positive trailing edge up [rad]
	float elevon_max; // [rad]
	float servo_deflection; // elevon angle at servo command 1 [rad]
};

struct ActuatorCommands {
	float elevon[kSides]; // [rad], positive trailing edge up
	float servo[kSides]; // normalized servo command [-1, 1]
	float motor[kSides]; // [0, 1]
};

static inline float clamp(float x, float low, float high)
{
	return (x < low) ? low : ((x > high) ? high : x);
}

/**
 * Assign the actions to their roles. Returns false, and leaves the roles unchanged,
 * for a non finite action or scale.
 */
static inline bool map_actions(const float actions[kActionSize], const int32_t functions[kActionSize],
			       const float scales[kActionSize], ActionRoles &roles)
{
	float sum[5] {};
	bool has_throttle = false;

	for (int i = 0; i < kActionSize; i++) {
		const float value = scales[i] * actions[i];

		if (!PX4_ISFINITE(value)) {
			return false;
		}

		const int32_t function = functions[i];

		if ((function > static_cast<int32_t>(ActionFunction::Disabled)) && (function <= static_cast<int32_t>(ActionFunction::Yaw))) {
			sum[function] += value;
			has_throttle |= (function == static_cast<int32_t>(ActionFunction::Throttle));
		}
	}

	roles.throttle = clamp(sum[static_cast<int>(ActionFunction::Throttle)], -1.f, 1.f);
	roles.aileron = clamp(sum[static_cast<int>(ActionFunction::Aileron)], -1.f, 1.f);
	roles.elevator = clamp(sum[static_cast<int>(ActionFunction::Elevator)], -1.f, 1.f);
	roles.yaw = clamp(sum[static_cast<int>(ActionFunction::Yaw)], -1.f, 1.f);
	roles.has_throttle = has_throttle;
	return true;
}

/** Throttle of a throttle action in [-1, 1]: -1 -> 0, 0 -> trim, 1 -> 1 */
static inline float collective(float throttle_action, float trim)
{
	return (throttle_action >= 0.f) ? trim + throttle_action * (1.f - trim) : trim + throttle_action * trim;
}

/** Collective throttle from the pilot's throttle stick, which is -1 at minimum and 1 at maximum */
static inline float manual_collective(float throttle_stick)
{
	return PX4_ISFINITE(throttle_stick) ? clamp(0.5f * (throttle_stick + 1.f), 0.f, 1.f) : 0.f;
}

/**
 * Mix the roles to the actuators. A finite manual_collective replaces the collective
 * of the throttle role (pilot throttle).
 */
static inline ActuatorCommands mix(const ActionRoles &roles, const MixerConfig &config, float manual_collective_value)
{
	float collective_value = 0.f;

	if (PX4_ISFINITE(manual_collective_value)) {
		collective_value = manual_collective_value;

	} else if (roles.has_throttle) {
		collective_value = collective(roles.throttle, config.throttle_trim);
	}

	const float elevon_mix[kSides] = {roles.elevator - roles.aileron, roles.elevator + roles.aileron};
	const float thrust_mix[kSides] = {collective_value - config.differential_limit * roles.yaw,
					  collective_value + config.differential_limit *roles.yaw
					 };

	ActuatorCommands commands{};

	for (int i = 0; i < kSides; i++) {
		commands.elevon[i] = clamp(config.elevon_trim[i] + config.elevon_limit * elevon_mix[i], config.elevon_min,
					   config.elevon_max);
		commands.servo[i] = clamp(commands.elevon[i] / config.servo_deflection, -1.f, 1.f);
		commands.motor[i] = clamp(thrust_mix[i], 0.f, 1.f);
	}

	return commands;
}

} // namespace fw_nn
