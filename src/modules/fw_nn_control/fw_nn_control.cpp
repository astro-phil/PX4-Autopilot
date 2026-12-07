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
 * @file fw_nn_control.cpp
 * Fixed-wing neural network control module: a waypoint policy flies the uploaded mission.
 */

#include "fw_nn_control.hpp"

#include <commander/px4_custom_mode.h>
#include <drivers/drv_hrt.h>
#include <px4_platform_common/events.h>
#include <string.h>

#ifndef __PX4_NUTTX
#include <chrono>
#endif

ModuleBase::Descriptor FixedWingNeuralNetworkControl::desc{task_spawn, custom_command, print_usage};

namespace
{
constexpr char kModeName[] = "Neural Control";
constexpr hrt_abstime kUnavailableReportInterval = 10_s;
// Time the commander has to switch to FW_NN_LIM_MODE before the failsafe takes over
constexpr hrt_abstime kTakeoverTimeout = 1_s;
// Distance of the virtual waypoint ahead in the straight line debug flight, within the trained leg
// lengths (60 to 100 m) and beyond the along-track distance cap, so the observation stays constant [m]
constexpr float kDebugLineDistance = 80.f;
} // namespace

FixedWingNeuralNetworkControl::FixedWingNeuralNetworkControl() :
	ModuleParams(nullptr),
	ScheduledWorkItem(MODULE_NAME, px4::wq_configurations::nav_and_controllers)
{
}

FixedWingNeuralNetworkControl::~FixedWingNeuralNetworkControl()
{
	perf_free(_loop_perf);
}

bool FixedWingNeuralNetworkControl::init()
{
	const char *problem = fw_nn::mlp::layout_problem(fw_nn::policy::kLayers, fw_nn::policy::kNumLayers,
			      fw_nn::kObservationSize, fw_nn::kActionSize, fw_nn::policy::kMaxWidth);

	if (problem != nullptr) {
		PX4_ERR("policy rejected: %s", problem);
		return false;
	}

	for (int i = 0; i < fw_nn::kObservationSize; i++) {
		if (!(fw_nn::policy::kObservationStd[i] > 0.f) || !PX4_ISFINITE(fw_nn::policy::kObservationMean[i])) {
			PX4_ERR("policy rejected: observation normalizer %d invalid", i);
			return false;
		}
	}

	if (!(fw_nn::policy::kPolicyRate > 0.f) || !(fw_nn::policy::kAirspeedErrorScale > 0.f)
	    || !(fw_nn::policy::kTrackErrorScale > 0.f) || !(fw_nn::policy::kDistanceScale > 0.f)
	    || !(fw_nn::policy::kBodyRateScale > 0.f) || !(fw_nn::policy::kInverseHeightMin > 0.f)) {
		PX4_ERR("policy rejected: training constants invalid");
		return false;
	}

	if (fw_nn::policy::kIsPlaceholder) {
		PX4_WARN("placeholder policy, the mode cannot be used until a trained policy is exported");
	}

	if (!_angular_velocity_sub.registerCallback()) {
		PX4_ERR("callback registration failed");
		return false;
	}

	UpdateParameters();

	// The first run registers the mode and arms the watchdog, so it must not wait
	// for a sensor that may never publish
	ScheduleNow();
	return true;
}

int64_t FixedWingNeuralNetworkControl::Now()
{
#ifdef __PX4_NUTTX
	return hrt_absolute_time();
#else
	// Wall clock, so the inference time is measured in lockstep simulation too
	return std::chrono::duration_cast<std::chrono::microseconds>
	       (std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

int32_t FixedWingNeuralNetworkControl::ElapsedMicroseconds(int64_t start)
{
	return static_cast<int32_t>(Now() - start);
}

void FixedWingNeuralNetworkControl::UpdateParameters()
{
	updateParams();

	_action_functions[0] = _param_fw_nn_act0_func.get();
	_action_functions[1] = _param_fw_nn_act1_func.get();
	_action_functions[2] = _param_fw_nn_act2_func.get();
	_action_functions[3] = _param_fw_nn_act3_func.get();
	_action_scales[0] = _param_fw_nn_act0_scl.get();
	_action_scales[1] = _param_fw_nn_act1_scl.get();
	_action_scales[2] = _param_fw_nn_act2_scl.get();
	_action_scales[3] = _param_fw_nn_act3_scl.get();

	_mixer.elevon_limit = fw_nn::policy::kElevonLimit;
	_mixer.elevon_trim[0] = fw_nn::policy::kElevonTrim[0];
	_mixer.elevon_trim[1] = fw_nn::policy::kElevonTrim[1];
	_mixer.throttle_trim = fw_nn::policy::kThrottleTrim;
	_mixer.differential_limit = fw_nn::policy::kDifferentialLimit;
	_mixer.elevon_min = math::radians(_param_fw_nn_el_min.get());
	_mixer.elevon_max = math::radians(_param_fw_nn_el_max.get());
	// The parameter minimum keeps the servo deflection away from zero
	_mixer.servo_deflection = math::radians(_param_fw_nn_sv_defl.get());

	_waypoint_config.radius = _param_fw_nn_wp_rad.get();
	_waypoint_config.altitude_tolerance = _param_fw_nn_wp_alt.get();
	_waypoint_config.miss_radius = _param_fw_nn_wp_miss.get();

	_envelope.enabled = _param_fw_nn_lim_en.get();
	_envelope.roll_max = math::radians(_param_fw_nn_lim_roll.get());
	_envelope.pitch_max = math::radians(_param_fw_nn_lim_pup.get());
	_envelope.pitch_min = -math::radians(_param_fw_nn_lim_pdn.get());

	if (!_use_neural) {
		LatchDebugParameters();
	}
}

void FixedWingNeuralNetworkControl::RegisterMode()
{
	register_ext_component_request_s request{};
	request.timestamp = hrt_absolute_time();
	strncpy(request.name, kModeName, sizeof(request.name) - 1);
	request.request_id = kModeRequestId;
	request.px4_ros2_api_version = register_ext_component_request_s::LATEST_PX4_ROS2_API_VERSION;
	request.register_arming_check = true;
	request.register_mode = true;
	_register_ext_component_request_pub.publish(request);
}

void FixedWingNeuralNetworkControl::UnregisterMode()
{
	unregister_ext_component_s unregister{};
	unregister.timestamp = hrt_absolute_time();
	strncpy(unregister.name, kModeName, sizeof(unregister.name) - 1);
	unregister.arming_check_id = _arming_check_id;
	unregister.mode_id = _mode_id;
	_unregister_ext_component_pub.publish(unregister);
}

void FixedWingNeuralNetworkControl::ConfigureMode()
{
	// The module drives the actuators itself, so the controllers and the control
	// allocation stop publishing while the mode is active
	setpoint_config_s setpoint_config{};
	setpoint_config.timestamp = hrt_absolute_time();
	setpoint_config.source_id = _mode_id;
	setpoint_config.type = setpoint_config_s::TYPE_DIRECT_ACTUATORS;
	setpoint_config.should_apply = true;
	_setpoint_config_pub.publish(setpoint_config);
}

void FixedWingNeuralNetworkControl::CheckModeRegistration()
{
	register_ext_component_reply_s reply;
	int tries = register_ext_component_reply_s::ORB_QUEUE_LENGTH;

	while (_register_ext_component_reply_sub.update(&reply) && --tries >= 0) {
		if ((reply.request_id == kModeRequestId) && reply.success) {
			_arming_check_id = reply.arming_check_id;
			_mode_id = reply.mode_id;
			PX4_INFO("mode registered, arming check id: %d, mode id: %d", _arming_check_id, _mode_id);
			break;
		}
	}
}

bool FixedWingNeuralNetworkControl::MissionReady() const
{
	if (_debug_line) {
		// The straight line debug flight needs no mission, global position or home
		return true;
	}

	// Waypoints are projected with the global reference of the local frame, and
	// altitudes relative to home need the home position
	return _mission_loaded && (_waypoint_count > 0) && _local_position.xy_global && _local_position.z_global
	       && _home_position.valid_alt && _home_position.valid_lpos;
}

void FixedWingNeuralNetworkControl::ReplyToArmingCheck(int8_t request_id)
{
	arming_check_reply_s reply{};
	reply.timestamp = hrt_absolute_time();
	reply.request_id = request_id;
	reply.registration_id = _arming_check_id;
	reply.health_component_index = arming_check_reply_s::HEALTH_COMPONENT_INDEX_NONE;
	reply.num_events = 0;
	reply.can_arm_and_run = !fw_nn::policy::kIsPlaceholder
				&& MissionReady()
				&& (_observation_fault == fw_nn::ObservationFault::None)
				&& !_output_fault
				&& !_takeover_fault
				// Not entered outside the envelope. Leaving it in the mode switches to
				// FW_NN_LIM_MODE instead, so the commander's failsafe does not race that switch.
				&& (_use_neural || !_outside_envelope);

	// Repeated so the reason is not lost on a link that came up later
	if (hrt_elapsed_time(&_last_unavailable_report) > kUnavailableReportInterval) {
		if (fw_nn::policy::kIsPlaceholder) {
			_last_unavailable_report = hrt_absolute_time();
			/* EVENT
			 * @description
			 * The firmware was built with the placeholder policy of fw_nn_control, which outputs zero.
			 * Export a trained policy with export_policy.py and rebuild.
			 */
			events::send(events::ID("fw_nn_control_placeholder_policy"), events::Log::Warning,
				     "Neural control: no trained policy, mode unavailable");

		} else if (!_use_neural && _outside_envelope) {
			_last_unavailable_report = hrt_absolute_time();
			/* EVENT
			 * @description
			 * The roll or pitch is outside the range set by FW_NN_LIM_ROLL, FW_NN_LIM_PUP and FW_NN_LIM_PDN.
			 */
			events::send(events::ID("fw_nn_control_outside_envelope"), events::Log::Warning,
				     "Neural control: attitude outside envelope, mode unavailable");

		} else if (!_debug_line && _mission_loaded && (_waypoint_count == 0)) {
			_last_unavailable_report = hrt_absolute_time();
			/* EVENT
			 * @description
			 * The mode flies the waypoints (NAV_WAYPOINT items) of the uploaded mission. Upload a mission with
			 * at least one waypoint.
			 */
			events::send(events::ID("fw_nn_control_no_waypoints"), events::Log::Warning,
				     "Neural control: mission has no waypoints, mode unavailable");
		}
	}

	reply.mode_req_angular_velocity = true;
	reply.mode_req_attitude = true;
	// The straight line debug flight uses no horizontal position, so it runs without GNSS
	reply.mode_req_local_position = !_debug_line;
	reply.mode_req_local_alt = true;
	reply.mode_req_global_position = !_debug_line;
	reply.mode_req_home_position = !_debug_line;
	// Not mode_req_mission: that is navigator's feasibility check for Mission mode, which
	// requires a landing on fixed-wing. MissionReady() checks what this mode needs.
	reply.mode_req_mission = false;
	reply.mode_req_prevent_arming = false;
	reply.mode_req_manual_control = _param_fw_nn_thr_man.get();
	_arming_check_reply_pub.publish(reply);
}

void FixedWingNeuralNetworkControl::CheckObservations()
{
	fw_nn::ObservationSnapshot snapshot{};
	snapshot.position_timestamp = _local_position.timestamp;
	snapshot.xy_valid = _local_position.xy_valid;
	snapshot.z_valid = _local_position.z_valid;
	snapshot.v_xy_valid = _local_position.v_xy_valid;
	snapshot.v_z_valid = _local_position.v_z_valid;
	snapshot.position[0] = _local_position.x;
	snapshot.position[1] = _local_position.y;
	snapshot.position[2] = _local_position.z;
	snapshot.velocity[0] = _local_position.vx;
	snapshot.velocity[1] = _local_position.vy;
	snapshot.velocity[2] = _local_position.vz;
	snapshot.attitude_timestamp = _attitude.timestamp;

	for (int i = 0; i < 4; i++) {
		snapshot.q[i] = _attitude.q[i];
	}

	snapshot.angular_velocity_timestamp = _angular_velocity.timestamp;

	for (int i = 0; i < 3; i++) {
		snapshot.angular_velocity[i] = _angular_velocity.xyz[i];
	}

	// A fake airspeed is always fresh, so the mode runs without an airspeed sensor or airflow
	snapshot.airspeed_timestamp = PX4_ISFINITE(_debug_airspeed) ? hrt_absolute_time() : _airspeed_validated.timestamp;
	snapshot.true_airspeed = TrueAirspeed();

	_observation_fault = fw_nn::check_observations(snapshot, hrt_absolute_time(), !_debug_line);
}

void FixedWingNeuralNetworkControl::CheckEnvelope()
{
	const matrix::Eulerf euler{matrix::Quatf(_attitude.q)};
	_outside_envelope = fw_nn::outside_envelope(euler.phi(), euler.theta(), _envelope);
}

void FixedWingNeuralNetworkControl::TakeOver()
{
	const matrix::Eulerf euler{matrix::Quatf(_attitude.q)};
	const int32_t mode = _param_fw_nn_lim_mode.get();

	/* EVENT
	 * @description
	 * The roll or pitch left the range set by FW_NN_LIM_ROLL, FW_NN_LIM_PUP and FW_NN_LIM_PDN.
	 * The flight mode set by FW_NN_LIM_MODE takes over.
	 */
	events::send<int16_t, int16_t>(events::ID("fw_nn_control_envelope_left"), events::Log::Critical,
				       "Neural control: attitude envelope left (roll {1} deg, pitch {2} deg), PX4 takes over",
				       (int16_t)math::degrees(euler.phi()), (int16_t)math::degrees(euler.theta()));

	switch (mode) {
	case 1:
		RequestMode(PX4_CUSTOM_MAIN_MODE_AUTO, PX4_CUSTOM_SUB_MODE_AUTO_RTL);
		break;

	case 2:
		RequestMode(PX4_CUSTOM_MAIN_MODE_POSCTL, 0);
		break;

	case 3:
		RequestMode(PX4_CUSTOM_MAIN_MODE_ALTCTL, 0);
		break;

	case 4:
		RequestMode(PX4_CUSTOM_MAIN_MODE_STABILIZED, 0);
		break;

	default:
		RequestMode(PX4_CUSTOM_MAIN_MODE_AUTO, PX4_CUSTOM_SUB_MODE_AUTO_LOITER);
		break;
	}

	_takeover_requested = hrt_absolute_time();
}

void FixedWingNeuralNetworkControl::UpdateMission()
{
	mission_s mission;

	if (_mission_sub.update(&mission)) {
		const bool changed = !_mission_loaded && !_mission_loading;
		const bool different = (mission.mission_id != _mission.mission_id) || (mission.count != _mission.count)
				       || (mission.mission_dataman_id != _mission.mission_dataman_id);
		_mission = mission;

		if (changed || different) {
			// A mission changed while flying it is reloaded and restarted on the next mode entry
			if (_mission_request_pending) {
				_dataman_client.abortCurrentOperation();
			}

			_mission_loading = true;
			_mission_loaded = false;
			_mission_request_pending = false;
			_load_index = 0;
			_load_airspeed = NAN;
			_waypoint_count = 0;
		}
	}

	if (_mission_loading) {
		LoadNextMissionItem();
	}
}

void FixedWingNeuralNetworkControl::LoadNextMissionItem()
{
	if (_mission_request_pending) {
		_dataman_client.update();
		bool success = false;

		if (!_dataman_client.lastOperationCompleted(success)) {
			return;
		}

		_mission_request_pending = false;

		if (!success) {
			// Retried on the next cycle
			return;
		}

		if (_mission_item.nav_cmd == NAV_CMD_DO_CHANGE_SPEED) {
			// params[1] is the speed, -1 for no change (type in params[0] is not distinguished, as in navigator)
			_load_airspeed = (_mission_item.params[1] > FLT_EPSILON) ? _mission_item.params[1] : NAN;

		} else if (_mission_item.nav_cmd == NAV_CMD_WAYPOINT) {
			if (_waypoint_count < kMaxWaypoints) {
				MissionWaypoint &waypoint = _waypoints[_waypoint_count++];
				waypoint.lat = _mission_item.lat;
				waypoint.lon = _mission_item.lon;
				waypoint.altitude = _mission_item.altitude;
				waypoint.altitude_is_relative = _mission_item.altitude_is_relative;
				waypoint.airspeed = _load_airspeed;
				waypoint.sequence = _load_index;

			} else if (_waypoint_count == kMaxWaypoints) {
				PX4_WARN("mission has more than %d waypoints, flying the first", kMaxWaypoints);
			}
		}

		_load_index++;
	}

	if (_load_index >= _mission.count) {
		_mission_loading = false;
		_mission_loaded = true;
		PX4_INFO("mission loaded: %d waypoints of %d items", _waypoint_count, _mission.count);
		return;
	}

	if (_dataman_client.readAsync(static_cast<dm_item_t>(_mission.mission_dataman_id), _load_index,
				      reinterpret_cast<uint8_t *>(&_mission_item), sizeof(mission_item_s))) {
		_mission_request_pending = true;
	}
}

bool FixedWingNeuralNetworkControl::WaypointLocal(int index, matrix::Vector3f &waypoint_ned)
{
	if ((index < 0) || (index >= _waypoint_count) || !_local_position.xy_global || !_local_position.z_global) {
		return false;
	}

	if (!_projection.isInitialized() || (_projection.getProjectionReferenceTimestamp() != _local_position.ref_timestamp)) {
		_projection.initReference(_local_position.ref_lat, _local_position.ref_lon, _local_position.ref_timestamp);
	}

	const MissionWaypoint &waypoint = _waypoints[index];
	const float altitude_amsl = waypoint.altitude_is_relative ? waypoint.altitude + _home_position.alt :
				    waypoint.altitude;
	float north = 0.f;
	float east = 0.f;
	_projection.project(waypoint.lat, waypoint.lon, north, east);
	waypoint_ned = matrix::Vector3f(north, east, -(altitude_amsl - _local_position.ref_alt));
	return waypoint_ned.isAllFinite();
}

float FixedWingNeuralNetworkControl::HeightAboveGround() const
{
	if (PX4_ISFINITE(_debug_height)) {
		return _debug_height;
	}

	if (_local_position.dist_bottom_valid && PX4_ISFINITE(_local_position.dist_bottom)) {
		return _local_position.dist_bottom;
	}

	// Without a distance sensor the ground is taken as flat at the home altitude, or without a
	// home (straight line debug flight) at the origin of the local frame, set on the ground at boot
	return (_home_position.valid_lpos ? _home_position.z : 0.f) - _local_position.z;
}

void FixedWingNeuralNetworkControl::StartMission()
{
	// Start at the waypoint the mission is set to (MISSION_SET_CURRENT), as in Mission mode
	_waypoint_index = 0;

	for (int i = 0; i < _waypoint_count; i++) {
		if (_waypoints[i].sequence >= _mission.current_seq) {
			_waypoint_index = i;
			break;
		}
	}

	// The first leg starts where the mode is entered, as the first leg of training starts at the launch point
	_leg_start_index = -1;
	_entry_position_ned = matrix::Vector3f(_local_position.x, _local_position.y, _local_position.z);
	_waypoint_approached = false;
	_mission_completed = false;
}

void FixedWingNeuralNetworkControl::LatchDebugParameters()
{
	_debug_line = _param_fw_nn_dbg_line.get();
	const float fake_airspeed = _param_fw_nn_dbg_aspd.get();
	_debug_airspeed = (_debug_line && (fake_airspeed >= 0.f)) ? fake_airspeed : NAN;
	const float fake_height = _param_fw_nn_dbg_hagl.get();
	_debug_height = (_debug_line && (fake_height >= 0.f)) ? fake_height : NAN;
}

float FixedWingNeuralNetworkControl::TrueAirspeed() const
{
	return PX4_ISFINITE(_debug_airspeed) ? _debug_airspeed : _airspeed_validated.true_airspeed_m_s;
}

void FixedWingNeuralNetworkControl::StartDebugLine()
{
	_debug_course = matrix::Eulerf(matrix::Quatf(_attitude.q)).psi();
	_debug_z = _local_position.z;
	_debug_z_reset_counter = _local_position.z_reset_counter;
	_mission_completed = false;

	/* EVENT
	 * @description
	 * FW_NN_DBG_LINE is set: the mode ignores the mission and holds the heading and altitude it was entered with.
	 */
	events::send<int16_t, float>(events::ID("fw_nn_control_debug_line"), events::Log::Warning,
				     "Neural control: straight line debug flight, heading {1} deg, altitude {2:.1m}",
				     (int16_t)math::degrees(matrix::wrap_2pi(_debug_course)), -_debug_z);

	if (PX4_ISFINITE(_debug_airspeed)) {
		/* EVENT
		 * @description
		 * FW_NN_DBG_ASPD is set: the policy is fed this airspeed instead of the measured one. For ground tests only.
		 */
		events::send<float>(events::ID("fw_nn_control_debug_airspeed"), events::Log::Critical,
				    "Neural control: fake airspeed {1:.1m/s}, do not fly", _debug_airspeed);
	}

	if (PX4_ISFINITE(_debug_height)) {
		/* EVENT
		 * @description
		 * FW_NN_DBG_HAGL is set: the policy is fed this height above ground instead of the estimated one. For ground tests only.
		 */
		events::send<float>(events::ID("fw_nn_control_debug_height"), events::Log::Critical,
				    "Neural control: fake height above ground {1:.1m}, do not fly", _debug_height);
	}

	if (_envelope.enabled && (_param_fw_nn_lim_mode.get() <= 2)) {
		/* EVENT
		 * @description
		 * Hold, Return and Position need a global position. Without GNSS set FW_NN_LIM_MODE to Altitude or Stabilized.
		 */
		events::send(events::ID("fw_nn_control_debug_line_takeover"), events::Log::Warning,
			     "Neural control: FW_NN_LIM_MODE needs a global position");
	}
}

bool FixedWingNeuralNetworkControl::DebugLineLeg(matrix::Vector3f &position_ned, matrix::Vector3f &leg_start_ned,
		matrix::Vector3f &waypoint_ned)
{
	// Follow the height resets of the estimator, so the line keeps its altitude above ground
	if (_local_position.z_reset_counter != _debug_z_reset_counter) {
		_debug_z += _local_position.delta_z;
		_debug_z_reset_counter = _local_position.z_reset_counter;
	}

	// The aircraft is always at the horizontal origin, on the line: only the heading error and the
	// height error to the line are observed, and the waypoint stays the same distance ahead
	position_ned = matrix::Vector3f(0.f, 0.f, _local_position.z);
	leg_start_ned = matrix::Vector3f(0.f, 0.f, _debug_z);
	waypoint_ned = matrix::Vector3f(kDebugLineDistance * cosf(_debug_course), kDebugLineDistance * sinf(_debug_course),
					_debug_z);
	return position_ned.isAllFinite() && waypoint_ned.isAllFinite();
}

void FixedWingNeuralNetworkControl::AdvanceWaypoint(fw_nn::WaypointEvent event)
{
	if (event == fw_nn::WaypointEvent::Missed) {
		/* EVENT
		 * @description
		 * The vehicle came within FW_NN_WP_MISS of the waypoint and left it without reaching it. The mode
		 * goes on to the next waypoint.
		 */
		events::send<int16_t>(events::ID("fw_nn_control_waypoint_missed"), events::Log::Warning,
				      "Neural control: waypoint {1} missed", _waypoints[_waypoint_index].sequence);

	} else {
		PX4_INFO("waypoint %d reached", _waypoints[_waypoint_index].sequence);
	}

	if (_waypoint_index + 1 < _waypoint_count) {
		// The next leg starts at the waypoint just reached or missed, as in a PX4 mission
		_leg_start_index = _waypoint_index;
		_waypoint_index++;
		return;
	}

	_mission_completed = true;
	/* EVENT
	 * @description
	 * The last waypoint of the mission was reached or missed. The vehicle switches to Hold.
	 */
	events::send(events::ID("fw_nn_control_mission_completed"), events::Log::Info,
		     "Neural control: mission completed");
	RequestMode(PX4_CUSTOM_MAIN_MODE_AUTO, PX4_CUSTOM_SUB_MODE_AUTO_LOITER);
}

void FixedWingNeuralNetworkControl::RequestMode(uint8_t main_mode, uint8_t sub_mode)
{
	vehicle_command_s command{};
	command.timestamp = hrt_absolute_time();
	command.command = vehicle_command_s::VEHICLE_CMD_DO_SET_MODE;
	command.param1 = 1.f; // custom mode
	command.param2 = main_mode;
	command.param3 = sub_mode;
	command.target_system = _vehicle_status.system_id;
	command.target_component = _vehicle_status.component_id;
	command.source_system = _vehicle_status.system_id;
	command.source_component = _vehicle_status.component_id;
	command.from_external = false;
	_vehicle_command_pub.publish(command);
}

void FixedWingNeuralNetworkControl::PublishCommands(const fw_nn::ActuatorCommands &commands,
		hrt_abstime timestamp_sample)
{
	actuator_servos_s servos{};
	servos.timestamp = hrt_absolute_time();
	servos.timestamp_sample = timestamp_sample;

	for (int i = 0; i < actuator_servos_s::NUM_CONTROLS; i++) {
		servos.control[i] = (i < fw_nn::kSides) ? commands.servo[i] : NAN;
	}

	actuator_motors_s motors{};
	motors.timestamp = servos.timestamp;
	motors.timestamp_sample = timestamp_sample;
	motors.reversible_flags = 0;

	// NAN is the disarmed value of the output, for dry tests with FW_NN_MOT_DIS
	const bool motors_enabled = !_param_fw_nn_mot_dis.get();

	for (int i = 0; i < actuator_motors_s::NUM_CONTROLS; i++) {
		motors.control[i] = (motors_enabled && (i < fw_nn::kSides)) ? commands.motor[i] : NAN;
	}

	_actuator_servos_pub.publish(servos);
	_actuator_motors_pub.publish(motors);
}

void FixedWingNeuralNetworkControl::HoldLastCommand()
{
	// The outputs keep the last command on their own, repeating it keeps the topics
	// and the lockstep simulators going while the commander leaves the mode. Only a
	// command from this session of the mode is repeated.
	if (_have_last_command) {
		PublishCommands(_last_commands, _angular_velocity.timestamp_sample);
	}
}

void FixedWingNeuralNetworkControl::Step()
{
	const int64_t start = Now();

	matrix::Vector3f position_ned;
	matrix::Vector3f leg_start_ned;
	matrix::Vector3f waypoint_ned;
	float waypoint_airspeed = NAN;

	if (_debug_line) {
		if (!DebugLineLeg(position_ned, leg_start_ned, waypoint_ned)) {
			HoldLastCommand();
			return;
		}

	} else {
		if (!WaypointLocal(_waypoint_index, waypoint_ned)) {
			HoldLastCommand();
			return;
		}

		position_ned = matrix::Vector3f(_local_position.x, _local_position.y, _local_position.z);

		// Sequence first, as training checks the waypoints before it observes the next step
		const fw_nn::WaypointEvent event = fw_nn::check_waypoint(position_ned, waypoint_ned, _waypoint_config,
						   _waypoint_approached);

		if (event != fw_nn::WaypointEvent::None) {
			AdvanceWaypoint(event);

			if (_mission_completed || !WaypointLocal(_waypoint_index, waypoint_ned)) {
				HoldLastCommand();
				return;
			}
		}

		leg_start_ned = _entry_position_ned;

		if ((_leg_start_index >= 0) && !WaypointLocal(_leg_start_index, leg_start_ned)) {
			HoldLastCommand();
			return;
		}

		waypoint_airspeed = _waypoints[_waypoint_index].airspeed;
	}

	fw_nn::ObservationInputs inputs{};
	inputs.position_ned = position_ned;
	inputs.velocity_ned = matrix::Vector3f(_local_position.vx, _local_position.vy, _local_position.vz);
	inputs.attitude = matrix::Quatf(_attitude.q);
	inputs.angular_velocity_frd = matrix::Vector3f(_angular_velocity.xyz);
	inputs.true_airspeed = TrueAirspeed();
	inputs.leg_start_ned = leg_start_ned;
	inputs.waypoint_ned = waypoint_ned;
	inputs.target_airspeed = PX4_ISFINITE(waypoint_airspeed) ? waypoint_airspeed : _param_fw_airspd_trim.get();
	inputs.height_above_ground = HeightAboveGround();

	const fw_nn::ObservationScales scales{
		fw_nn::policy::kAirspeedErrorScale,
		fw_nn::policy::kTrackErrorScale,
		fw_nn::policy::kTrackErrorCap,
		fw_nn::policy::kDistanceScale,
		fw_nn::policy::kDistanceCap,
		fw_nn::policy::kBodyRateScale,
		fw_nn::policy::kInverseHeightMin,
	};

	fw_nn::build_observation(inputs, scales, _observation);

	for (int i = 0; i < fw_nn::kObservationSize; i++) {
		_network_input[i] = (_observation[i] - fw_nn::policy::kObservationMean[i]) / fw_nn::policy::kObservationStd[i];
	}

	const int64_t inference_start = Now();
	fw_nn::mlp::forward(fw_nn::policy::kLayers, fw_nn::policy::kNumLayers, _network_input, _network_output,
			    _buffer_a, _buffer_b);
	const int32_t inference_time = ElapsedMicroseconds(inference_start);

	fw_nn::ActionRoles roles{};

	if (!fw_nn::all_finite(_network_output, fw_nn::kActionSize)
	    || !fw_nn::map_actions(_network_output, _action_functions, _action_scales, roles)) {
		// One bad channel would leave one elevon or motor unset. Repeat the last
		// command and let the commander leave the mode.
		_output_fault = true;
		/* EVENT
		 * @description
		 * The last command is repeated and the mode reports itself unable to run so the commander
		 * leaves it. The mode stays unavailable until another mode is selected.
		 */
		events::send(events::ID("fw_nn_control_output_not_finite"), events::Log::Error,
			     "Neural control: network output not finite, not running the network");
		HoldLastCommand();
		return;
	}

	const float manual = _param_fw_nn_thr_man.get() ? fw_nn::manual_collective(_manual_throttle_stick) : NAN;
	const fw_nn::ActuatorCommands commands = fw_nn::mix(roles, _mixer, manual);

	for (int i = 0; i < fw_nn::kActionSize; i++) {
		_previous_action[i] = _network_output[i];
	}

	_last_commands = commands;
	_have_last_command = true;
	PublishCommands(commands, _angular_velocity.timestamp_sample);

	fixed_wing_neural_control_s debug{};
	debug.timestamp = hrt_absolute_time();
	debug.timestamp_sample = _angular_velocity.timestamp_sample;
	debug.observation_size = fw_nn::kObservationSize;
	debug.action_size = fw_nn::kActionSize;
	debug.waypoint_index = _debug_line ? -1 : _waypoints[_waypoint_index].sequence;

	for (int i = 0; i < fixed_wing_neural_control_s::MAX_OBSERVATION_SIZE; i++) {
		debug.observation[i] = (i < fw_nn::kObservationSize) ? _observation[i] : NAN;
	}

	for (int i = 0; i < fixed_wing_neural_control_s::MAX_ACTION_SIZE; i++) {
		debug.action[i] = (i < fw_nn::kActionSize) ? _network_output[i] : NAN;
	}

	debug.inference_time = inference_time;
	debug.controller_time = ElapsedMicroseconds(start);
	_neural_control_pub.publish(debug);
}

void FixedWingNeuralNetworkControl::Run()
{
	if (should_exit()) {
		_angular_velocity_sub.unregisterCallback();
		ScheduleClear();

		if (_sent_mode_registration) {
			UnregisterMode();
		}

		exit_and_cleanup(desc);
		return;
	}

	// Runs are driven by angular velocity updates. This delayed run keeps the module
	// registering, checking the observations and answering the commander when they stop.
	ScheduleDelayed(fw_nn::kAngularVelocityWatchdog);

	if (!_sent_mode_registration) {
		RegisterMode();
		_sent_mode_registration = true;
		return;
	}

	if ((_mode_id == -1) || (_arming_check_id == -1)) {
		CheckModeRegistration();
		return;
	}

	perf_begin(_loop_perf);

	if (_parameter_update_sub.updated()) {
		parameter_update_s parameter_update;
		_parameter_update_sub.copy(&parameter_update);
		UpdateParameters();
	}

	manual_control_setpoint_s manual_control_setpoint;

	if (_manual_control_setpoint_sub.update(&manual_control_setpoint) && manual_control_setpoint.valid
	    && PX4_ISFINITE(manual_control_setpoint.throttle)) {
		_manual_throttle_stick = manual_control_setpoint.throttle;
	}

	// The observations are refreshed and checked on every cycle, in the mode or not,
	// so the arming check reply always describes the current state
	const bool angular_velocity_updated = _angular_velocity_sub.update(&_angular_velocity);
	_attitude_sub.update(&_attitude);
	_local_position_sub.update(&_local_position);
	_airspeed_validated_sub.update(&_airspeed_validated);
	_home_position_sub.update(&_home_position);
	CheckObservations();
	CheckEnvelope();

	if (!_use_neural) {
		// The mission is only reloaded outside the mode, a change in flight takes effect on the next entry
		UpdateMission();
	}

	arming_check_request_s arming_check_request;

	if (_arming_check_request_sub.update(&arming_check_request)) {
		ReplyToArmingCheck(arming_check_request.request_id);
	}

	if (_vehicle_status_sub.update(&_vehicle_status)) {
		const bool was_neural = _use_neural;
		_use_neural = (_vehicle_status.nav_state == _mode_id);

		if (!_use_neural) {
			LatchDebugParameters();
		}

		if (!was_neural && _use_neural) {
			ConfigureMode();

			if (_debug_line) {
				StartDebugLine();

			} else {
				StartMission();
			}

			if (_param_fw_nn_mot_dis.get()) {
				/* EVENT
				 * @description
				 * FW_NN_MOT_DIS is set for dry tests: the neural control drives the elevons only.
				 */
				events::send(events::ID("fw_nn_control_motors_disabled"), events::Log::Warning,
					     "Neural control: motors disabled (FW_NN_MOT_DIS)");
			}
		}
	}

	if (_vehicle_status.nav_state_user_intention != _mode_id) {
		// A network that misbehaved, or a takeover mode that was not entered, keeps the mode
		// unavailable until the user selects another mode. Clearing it on leaving would let the
		// commander return to the mode the user selected as soon as its failsafe action starts.
		_output_fault = false;
		_takeover_fault = false;
	}

	if (!_use_neural || fw_nn::policy::kIsPlaceholder || !MissionReady()) {
		_takeover_requested = 0;
		_reported_observation_fault = fw_nn::ObservationFault::None;
		_have_last_command = false;
		_last_step_sample = 0;
		perf_end(_loop_perf);
		return;
	}

	if (_observation_fault != fw_nn::ObservationFault::None) {
		if (_reported_observation_fault == fw_nn::ObservationFault::None) {
			/* EVENT
			 * @description
			 * The network is not run on observations that are missing, stale or not finite. The last
			 * command is repeated and the mode reports itself unable to run so the commander leaves it.
			 * Reason: 1 position invalid, 2 position stale, 3 position not finite, 4 attitude stale,
			 * 5 attitude not finite, 6 angular velocity stale, 7 angular velocity not finite,
			 * 8 airspeed stale, 9 airspeed not finite.
			 */
			events::send<uint8_t>(events::ID("fw_nn_control_observations_invalid"), events::Log::Error,
					      "Neural control: observations invalid ({1}), not running the network",
					      (uint8_t)_observation_fault);
			_reported_observation_fault = _observation_fault;
		}

		HoldLastCommand();
		perf_end(_loop_perf);
		return;
	}

	_reported_observation_fault = fw_nn::ObservationFault::None;

	// Outside the envelope a PX4 mode takes over. The policy keeps flying until the commander has
	// switched, then if that takes too long the mode reports itself unable to run, so the failsafe
	// leaves it.
	if (_takeover_requested == 0) {
		if (_outside_envelope) {
			TakeOver();
		}

	} else if (!_takeover_fault && (hrt_elapsed_time(&_takeover_requested) > kTakeoverTimeout)) {
		_takeover_fault = true;
		/* EVENT
		 * @description
		 * The commander did not switch to the mode set by FW_NN_LIM_MODE, for example because it needs a
		 * pilot or a global position. The mode reports itself unable to run so the failsafe leaves it.
		 */
		events::send(events::ID("fw_nn_control_takeover_rejected"), events::Log::Error,
			     "Neural control: takeover mode not entered, failsafe takes over");
	}

	if (_output_fault || _mission_completed) {
		HoldLastCommand();
		perf_end(_loop_perf);
		return;
	}

	// The policy runs at the rate it was trained at, on the angular velocity sample
	// that completes each period
	if (angular_velocity_updated) {
		const hrt_abstime period = static_cast<hrt_abstime>(1e6f / fw_nn::policy::kPolicyRate);

		if ((_last_step_sample == 0) || (_angular_velocity.timestamp_sample >= _last_step_sample + period)) {
			// Stay on the period grid, unless a gap of more than a period was skipped
			_last_step_sample = ((_last_step_sample != 0)
					     && (_angular_velocity.timestamp_sample < _last_step_sample + 2 * period))
					    ? _last_step_sample + period : _angular_velocity.timestamp_sample;
			Step();
		}
	}

	perf_end(_loop_perf);
}

int FixedWingNeuralNetworkControl::task_spawn(int argc, char *argv[])
{
	FixedWingNeuralNetworkControl *instance = new FixedWingNeuralNetworkControl();

	if (instance) {
		desc.object.store(instance);
		desc.task_id = task_id_is_work_queue;

		if (instance->init()) {
			return PX4_OK;
		}

		PX4_ERR("init failed");

	} else {
		PX4_ERR("alloc failed");
	}

	delete instance;
	desc.object.store(nullptr);
	desc.task_id = -1;

	return PX4_ERROR;
}

int FixedWingNeuralNetworkControl::custom_command(int argc, char *argv[])
{
	return print_usage("unknown command");
}

int FixedWingNeuralNetworkControl::print_status()
{
	if (_mode_id == -1) {
		PX4_INFO("mode not registered (request sent: %d)", _sent_mode_registration);

	} else {
		PX4_INFO("mode registered, mode id: %d, arming check id: %d, active: %d", _mode_id, _arming_check_id, _use_neural);
	}

	PX4_INFO("policy: %d observations, %d layers, %d actions, %.1f Hz%s", fw_nn::kObservationSize,
		 fw_nn::policy::kNumLayers, fw_nn::kActionSize, (double)fw_nn::policy::kPolicyRate,
		 fw_nn::policy::kIsPlaceholder ? ", placeholder" : "");

	for (int i = 0; i < fw_nn::kActionSize; i++) {
		PX4_INFO("action %d: role %d, scale %.2f", i, (int)_action_functions[i], (double)_action_scales[i]);
	}

	PX4_INFO("throttle from %s%s", _param_fw_nn_thr_man.get() ? "pilot" : "policy",
		 _param_fw_nn_mot_dis.get() ? ", motors disabled" : "");

	if (_envelope.enabled) {
		PX4_INFO("envelope: roll %.0f, pitch %.0f to %.0f deg, outside: %d, takeover: %s",
			 (double)math::degrees(_envelope.roll_max), (double)math::degrees(_envelope.pitch_min),
			 (double)math::degrees(_envelope.pitch_max), _outside_envelope,
			 _takeover_fault ? "rejected" : ((_takeover_requested != 0) ? "requested" : "no"));

	} else {
		PX4_INFO("envelope: disabled");
	}

	if (_debug_line) {
		PX4_INFO("straight line debug flight (FW_NN_DBG_LINE): heading %.0f deg, altitude %.1f m",
			 (double)math::degrees(matrix::wrap_2pi(_debug_course)), (double) - _debug_z);

		if (PX4_ISFINITE(_debug_airspeed)) {
			PX4_INFO("fake airspeed (FW_NN_DBG_ASPD): %.1f m/s", (double)_debug_airspeed);
		}

		if (PX4_ISFINITE(_debug_height)) {
			PX4_INFO("fake height above ground (FW_NN_DBG_HAGL): %.1f m", (double)_debug_height);
		}
	}

	PX4_INFO("mission: %s, %d waypoints, active %d%s", _mission_loading ? "loading" : (_mission_loaded ? "loaded" : "none"),
		 _waypoint_count, (_waypoint_index >= 0) ? (int)_waypoints[_waypoint_index].sequence : -1,
		 _mission_completed ? ", completed" : "");
	PX4_INFO("observation fault: %d, output fault: %d", (int)_observation_fault, _output_fault);
	perf_print_counter(_loop_perf);
	return 0;
}

int FixedWingNeuralNetworkControl::print_usage(const char *reason)
{
	if (reason) {
		PX4_ERR("%s", reason);
	}

	PRINT_MODULE_DESCRIPTION(
		R"DESCR_STR(
### Description
Fixed-wing neural network control.

Runs a small multilayer perceptron, exported from Isaac Lab training with export_policy.py,
registered as the flight mode "Neural Control". The policy flies the waypoints of the uploaded
mission along the legs between them: it observes its track errors to the active leg and the flight
state as in training, and its actions [aileron, elevator, throttle, yaw] go through the training
mixer to the elevons and motors. The first leg starts where the mode is entered.
Waypoints are sequenced as in training (FW_NN_WP_RAD, FW_NN_WP_ALT, FW_NN_WP_MISS); after the last
one the vehicle switches to Hold. With FW_NN_THR_MAN the pilot sets the throttle.
Outside the attitude envelope (FW_NN_LIM_*) a PX4 flight mode takes over. FW_NN_MOT_DIS keeps
the motors off for dry tests. FW_NN_DBG_LINE replaces the mission with a straight line on the entry
heading and altitude, without GNSS, to test the attitude control.

The observation layout is documented in observations.hpp, the action roles and mixer in actions.hpp.
)DESCR_STR");

	PRINT_MODULE_USAGE_NAME("fw_nn_control", "controller");
	PRINT_MODULE_USAGE_COMMAND("start");
	PRINT_MODULE_USAGE_DEFAULT_COMMANDS();

	return 0;
}

extern "C" __EXPORT int fw_nn_control_main(int argc, char *argv[])
{
	return ModuleBase::main(FixedWingNeuralNetworkControl::desc, argc, argv);
}
