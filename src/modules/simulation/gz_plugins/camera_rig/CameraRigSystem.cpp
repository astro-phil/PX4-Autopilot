/****************************************************************************
 *
 *   Copyright (c) 2026 PX4 Development Team. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *	notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *	notice, this list of conditions and the following disclaimer in
 *	the documentation and/or other materials provided with the
 *	distribution.
 * 3. Neither the name PX4 nor the names of its contributors may be
 *	used to endorse or promote products derived from this software
 *	without specific prior written permission.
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

#include "CameraRigSystem.hpp"

#include <gz/common/Console.hh>
#include <gz/math/Pose3.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/SdfEntityCreator.hh>
#include <gz/sim/Util.hh>
#include <sdf/Root.hh>

using namespace custom;

GZ_ADD_PLUGIN(
	CameraRigSystem,
	gz::sim::System,
	CameraRigSystem::ISystemConfigure,
	CameraRigSystem::ISystemPreUpdate
)

namespace
{
// A massless-looking body without collision or visual, out of gravity, so it only moves
// where it is put
constexpr char kRigSdf[] = R"(
<sdf version="1.9">
  <model name="%s">
    <link name="anchor">
      <gravity>false</gravity>
      <inertial>
        <mass>0.001</mass>
        <inertia>
          <ixx>1e-6</ixx><iyy>1e-6</iyy><izz>1e-6</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>
        </inertia>
      </inertial>
    </link>
  </model>
</sdf>)";
} // namespace

void CameraRigSystem::Configure(const gz::sim::Entity &_entity, const std::shared_ptr<const sdf::Element> &_sdf,
				gz::sim::EntityComponentManager &_ecm, gz::sim::EventManager &_eventMgr)
{
	_model = gz::sim::Model(_entity);

	if (!_model.Valid(_ecm)) {
		gzerr << "CameraRigSystem must be attached to a model" << std::endl;
		return;
	}

	_event_manager = &_eventMgr;
	_rig_name = _model.Name(_ecm) + "_camera_rig";
}

void CameraRigSystem::CreateRig(gz::sim::EntityComponentManager &_ecm)
{
	char text[sizeof(kRigSdf) + 128];
	snprintf(text, sizeof(text), kRigSdf, _rig_name.c_str());

	sdf::Root root;
	const sdf::Errors errors = root.LoadSdfString(text);

	if (!errors.empty() || root.Model() == nullptr) {
		gzerr << "CameraRigSystem: could not create " << _rig_name << std::endl;
		_event_manager = nullptr; // do not try again
		return;
	}

	gz::sim::SdfEntityCreator creator(_ecm, *_event_manager);
	_rig = creator.CreateEntities(root.Model());
	creator.SetParent(_rig, gz::sim::worldEntity(_ecm));
}

void CameraRigSystem::PreUpdate(const gz::sim::UpdateInfo &_info, gz::sim::EntityComponentManager &_ecm)
{
	if (!_model.Valid(_ecm)) {
		return;
	}

	if (_rig == gz::sim::kNullEntity) {
		if (_event_manager != nullptr) {
			CreateRig(_ecm);
		}

		return;
	}

	// The vehicle's position and heading, without roll and pitch
	const gz::math::Pose3d vehicle = gz::sim::worldPose(_model.Entity(), _ecm);
	const gz::math::Pose3d anchor(vehicle.Pos(), gz::math::Quaterniond(0.0, 0.0, vehicle.Rot().Euler().Z()));
	gz::sim::Model(_rig).SetWorldPoseCmd(_ecm, anchor);
}
