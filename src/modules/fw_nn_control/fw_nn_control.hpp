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
 * @file fw_nn_control.hpp
 * Fixed-wing neural network control: a waypoint policy trained in Isaac Lab flies the
 * uploaded mission, from the vehicle state to the elevons and motors, registered as a
 * flight mode.
 */

#pragma once

#include <dataman_client/DatamanClient.hpp>
#include <lib/geo/geo.h>
#include <perf/perf_counter.h>
#include <px4_platform_common/defines.h>
#include <px4_platform_common/log.h>
#include <px4_platform_common/module.h>
#include <px4_platform_common/module_params.h>
#include <px4_platform_common/px4_config.h>
#include <px4_platform_common/px4_work_queue/ScheduledWorkItem.hpp>
#include <mathlib/mathlib.h>
#include <matrix/matrix/math.hpp>

#include "actions.hpp"
#include "checks.hpp"
#include "mlp.hpp"
#include "observations.hpp"
#include "policy.hpp"
#include "waypoints.hpp"

#include <modules/navigator/navigation.h>

#include <uORB/Publication.hpp>
#include <uORB/Subscription.hpp>
#include <uORB/SubscriptionCallback.hpp>
#include <uORB/SubscriptionInterval.hpp>

#include <uORB/topics/actuator_motors.h>
#include <uORB/topics/actuator_servos.h>
#include <uORB/topics/airspeed_validated.h>
#include <uORB/topics/arming_check_reply.h>
#include <uORB/topics/arming_check_request.h>
#include <uORB/topics/fixed_wing_neural_control.h>
#include <uORB/topics/home_position.h>
#include <uORB/topics/manual_control_setpoint.h>
#include <uORB/topics/mission.h>
#include <uORB/topics/parameter_update.h>
#include <uORB/topics/register_ext_component_reply.h>
#include <uORB/topics/register_ext_component_request.h>
#include <uORB/topics/setpoint_config.h>
#include <uORB/topics/unregister_ext_component.h>
#include <uORB/topics/vehicle_angular_velocity.h>
#include <uORB/topics/vehicle_attitude.h>
#include <uORB/topics/vehicle_command.h>
#include <uORB/topics/vehicle_local_position.h>
#include <uORB/topics/vehicle_status.h>

static_assert(fw_nn::policy::kInputSize == fw_nn::kObservationSize,
	      "policy.cpp takes a different observation size than observations.hpp builds, run export_policy.py again");
static_assert(fw_nn::policy::kOutputSize == fw_nn::kActionSize,
	      "policy.cpp outputs a different action size than actions.hpp maps, run export_policy.py again");
static_assert(fw_nn::kObservationSize <= fixed_wing_neural_control_s::MAX_OBSERVATION_SIZE, "debug topic too small");
static_assert(fw_nn::kActionSize <= fixed_wing_neural_control_s::MAX_ACTION_SIZE, "debug topic too small");
static_assert(fw_nn::kActionSize == 4, "FW_NN_ACT<n>_FUNC and FW_NN_ACT<n>_SCL have one instance per action");
static_assert(fw_nn::kSides <= actuator_servos_s::NUM_CONTROLS, "too many servos");
static_assert(fw_nn::kSides <= actuator_motors_s::NUM_CONTROLS, "too many motors");

using namespace time_literals;

class FixedWingNeuralNetworkControl : public ModuleBase, public ModuleParams, public px4::ScheduledWorkItem
{
public:
	static Descriptor desc;

	FixedWingNeuralNetworkControl();
	~FixedWingNeuralNetworkControl() override;

	/** @see ModuleBase */
	static int task_spawn(int argc, char *argv[]);

	/** @see ModuleBase */
	static int custom_command(int argc, char *argv[]);

	/** @see ModuleBase */
	static int print_usage(const char *reason = nullptr);

	/** @see ModuleBase */
	int print_status() override;

	bool init();

private:
	static constexpr int kMaxWaypoints = 64;

	struct MissionWaypoint {
		double lat; // [deg]
		double lon; // [deg]
		float altitude; // [m], AMSL or relative to home
		bool altitude_is_relative;
		float airspeed; // [m/s], NAN for the default
		uint16_t sequence; // mission item index
	};

	void Run() override;

	void RegisterMode();
	void UnregisterMode();
	void ConfigureMode();
	void CheckModeRegistration();
	void ReplyToArmingCheck(int8_t request_id);
	void CheckObservations();
	void CheckEnvelope();
	void TakeOver();
	void UpdateParameters();
	void UpdateMission();
	void LoadNextMissionItem();
	bool MissionReady() const;
	void StartDebugLine();
	void LatchDebugParameters();
	float TrueAirspeed() const;
	bool DebugLineLeg(matrix::Vector3f &position_ned, matrix::Vector3f &leg_start_ned, matrix::Vector3f &waypoint_ned);
	bool WaypointLocal(int index, matrix::Vector3f &waypoint_ned);
	float HeightAboveGround() const;
	void StartMission();
	void AdvanceWaypoint(fw_nn::WaypointEvent event);
	void RequestMode(uint8_t main_mode, uint8_t sub_mode);
	void Step();
	void PublishCommands(const fw_nn::ActuatorCommands &commands, hrt_abstime timestamp_sample);
	void HoldLastCommand();

	static int32_t ElapsedMicroseconds(int64_t start);
	static int64_t Now();

	// Subscriptions
	uORB::SubscriptionInterval _parameter_update_sub{ORB_ID(parameter_update), 1_s};
	uORB::Subscription _register_ext_component_reply_sub{ORB_ID(register_ext_component_reply)};
	uORB::Subscription _arming_check_request_sub{ORB_ID(arming_check_request)};
	uORB::Subscription _vehicle_status_sub{ORB_ID(vehicle_status)};
	uORB::Subscription _local_position_sub{ORB_ID(vehicle_local_position)};
	uORB::Subscription _attitude_sub{ORB_ID(vehicle_attitude)};
	uORB::Subscription _airspeed_validated_sub{ORB_ID(airspeed_validated)};
	uORB::Subscription _home_position_sub{ORB_ID(home_position)};
	uORB::Subscription _mission_sub{ORB_ID(mission)};
	uORB::Subscription _manual_control_setpoint_sub{ORB_ID(manual_control_setpoint)};
	uORB::SubscriptionCallbackWorkItem _angular_velocity_sub{this, ORB_ID(vehicle_angular_velocity)};

	// Publications
	uORB::Publication<actuator_motors_s> _actuator_motors_pub{ORB_ID(actuator_motors)};
	uORB::Publication<actuator_servos_s> _actuator_servos_pub{ORB_ID(actuator_servos)};
	uORB::Publication<fixed_wing_neural_control_s> _neural_control_pub{ORB_ID(fixed_wing_neural_control)};
	uORB::Publication<register_ext_component_request_s> _register_ext_component_request_pub{ORB_ID(register_ext_component_request)};
	uORB::Publication<unregister_ext_component_s> _unregister_ext_component_pub{ORB_ID(unregister_ext_component)};
	uORB::Publication<setpoint_config_s> _setpoint_config_pub{ORB_ID(setpoint_config)};
	uORB::Publication<arming_check_reply_s> _arming_check_reply_pub{ORB_ID(arming_check_reply)};
	uORB::Publication<vehicle_command_s> _vehicle_command_pub{ORB_ID(vehicle_command)};

	// Mode registration
	static constexpr uint8_t kModeRequestId{173}; // any value, identifies the reply to this module
	bool _sent_mode_registration{false};
	int8_t _arming_check_id{-1};
	int8_t _mode_id{-1};
	bool _use_neural{false};
	vehicle_status_s _vehicle_status{};

	// Why the network is not being run on the current observations, checked every
	// cycle so the arming check reply always describes the current state
	fw_nn::ObservationFault _observation_fault{fw_nn::ObservationFault::PositionInvalid};
	// The first fault of an outage, reported once
	fw_nn::ObservationFault _reported_observation_fault{fw_nn::ObservationFault::None};
	// A network that produced a non finite output is not trusted again until the user selects another mode
	bool _output_fault{false};
	hrt_abstime _last_unavailable_report{0};

	// Attitude envelope (FW_NN_LIM_*): whether the current attitude is outside it, checked every
	// cycle; when it was left in the mode and a PX4 mode was requested; and whether that request was
	// not followed in time, which reports the mode unable to run so the commander's failsafe takes over
	fw_nn::AttitudeEnvelope _envelope{};
	bool _outside_envelope{false};
	hrt_abstime _takeover_requested{0};
	bool _takeover_fault{false};

	// Latest observations
	vehicle_local_position_s _local_position{};
	vehicle_attitude_s _attitude{};
	vehicle_angular_velocity_s _angular_velocity{};
	airspeed_validated_s _airspeed_validated{};
	home_position_s _home_position{};
	MapProjection _projection{};

	// Mission, read from dataman without blocking, one item per cycle
	DatamanClient _dataman_client{};
	mission_s _mission{};
	mission_item_s _mission_item{};
	bool _mission_loading{false};
	bool _mission_request_pending{false};
	bool _mission_loaded{false};
	uint16_t _load_index{0};
	float _load_airspeed{NAN}; // airspeed set by the last DO_CHANGE_SPEED while loading
	MissionWaypoint _waypoints[kMaxWaypoints] {};
	int _waypoint_count{0};

	// Active waypoint, -1 for none, and the start of its leg: the waypoint before it, or for -1
	// the position the mode was entered at
	int _waypoint_index{-1};
	int _leg_start_index{-1};
	matrix::Vector3f _entry_position_ned{};
	bool _waypoint_approached{false};
	bool _mission_completed{false};

	// Straight line debug flight (FW_NN_DBG_LINE), latched outside the mode so a change applies on the
	// next entry: the course [rad, NED] and altitude (local z [m]) the mode was entered with
	bool _debug_line{false};
	float _debug_course{0.f};
	float _debug_z{0.f};
	uint8_t _debug_z_reset_counter{0};
	// Fake true airspeed of the straight line debug flight (FW_NN_DBG_ASPD) [m/s], NAN for the measured one
	float _debug_airspeed{NAN};
	// Fake height above ground of the straight line debug flight (FW_NN_DBG_HAGL) [m], NAN for the estimated one
	float _debug_height{NAN};

	// The network output of the last step, and the commands sent for it, repeated
	// while the commander leaves the mode after a fault
	float _previous_action[fw_nn::kActionSize] {};
	fw_nn::ActuatorCommands _last_commands{};
	bool _have_last_command{false};
	hrt_abstime _last_step_sample{0};

	// Action roles and mixer, from FW_NN_ACT<n>_FUNC, FW_NN_ACT<n>_SCL and the training constants
	int32_t _action_functions[fw_nn::kActionSize] {};
	float _action_scales[fw_nn::kActionSize] {};
	fw_nn::MixerConfig _mixer{};
	fw_nn::WaypointConfig _waypoint_config{};

	// Last valid throttle stick, used when FW_NN_THR_MAN is set
	float _manual_throttle_stick{-1.f};

	float _observation[fw_nn::kObservationSize] {};
	float _network_input[fw_nn::kObservationSize] {};
	float _network_output[fw_nn::kActionSize] {};
	float _buffer_a[fw_nn::policy::kMaxWidth] {};
	float _buffer_b[fw_nn::policy::kMaxWidth] {};

	perf_counter_t _loop_perf{perf_alloc(PC_ELAPSED, MODULE_NAME": cycle")};

	DEFINE_PARAMETERS(
		(ParamInt<px4::params::FW_NN_ACT0_FUNC>) _param_fw_nn_act0_func,
		(ParamInt<px4::params::FW_NN_ACT1_FUNC>) _param_fw_nn_act1_func,
		(ParamInt<px4::params::FW_NN_ACT2_FUNC>) _param_fw_nn_act2_func,
		(ParamInt<px4::params::FW_NN_ACT3_FUNC>) _param_fw_nn_act3_func,
		(ParamFloat<px4::params::FW_NN_ACT0_SCL>) _param_fw_nn_act0_scl,
		(ParamFloat<px4::params::FW_NN_ACT1_SCL>) _param_fw_nn_act1_scl,
		(ParamFloat<px4::params::FW_NN_ACT2_SCL>) _param_fw_nn_act2_scl,
		(ParamFloat<px4::params::FW_NN_ACT3_SCL>) _param_fw_nn_act3_scl,
		(ParamBool<px4::params::FW_NN_THR_MAN>) _param_fw_nn_thr_man,
		(ParamFloat<px4::params::FW_NN_SV_DEFL>) _param_fw_nn_sv_defl,
		(ParamFloat<px4::params::FW_NN_EL_MIN>) _param_fw_nn_el_min,
		(ParamFloat<px4::params::FW_NN_EL_MAX>) _param_fw_nn_el_max,
		(ParamFloat<px4::params::FW_NN_WP_RAD>) _param_fw_nn_wp_rad,
		(ParamFloat<px4::params::FW_NN_WP_ALT>) _param_fw_nn_wp_alt,
		(ParamFloat<px4::params::FW_NN_WP_MISS>) _param_fw_nn_wp_miss,
		(ParamBool<px4::params::FW_NN_LIM_EN>) _param_fw_nn_lim_en,
		(ParamFloat<px4::params::FW_NN_LIM_ROLL>) _param_fw_nn_lim_roll,
		(ParamFloat<px4::params::FW_NN_LIM_PUP>) _param_fw_nn_lim_pup,
		(ParamFloat<px4::params::FW_NN_LIM_PDN>) _param_fw_nn_lim_pdn,
		(ParamInt<px4::params::FW_NN_LIM_MODE>) _param_fw_nn_lim_mode,
		(ParamBool<px4::params::FW_NN_MOT_DIS>) _param_fw_nn_mot_dis,
		(ParamBool<px4::params::FW_NN_DBG_LINE>) _param_fw_nn_dbg_line,
		(ParamFloat<px4::params::FW_NN_DBG_ASPD>) _param_fw_nn_dbg_aspd,
		(ParamFloat<px4::params::FW_NN_DBG_HAGL>) _param_fw_nn_dbg_hagl,
		(ParamFloat<px4::params::FW_AIRSPD_TRIM>) _param_fw_airspd_trim
	)
};
