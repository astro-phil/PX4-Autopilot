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
 * @file MlpTest.cpp
 * Unit tests for the multilayer perceptron inference and the compiled-in policy.
 *
 * to run, on a config that enables the module:
 *   cmake -DCMAKE_TESTING=ON build/px4_sitl_neural
 *   ninja -C build/px4_sitl_neural unit-Mlp
 */

#include <gtest/gtest.h>
#include <cmath>

#include "mlp.hpp"
#include "policy.hpp"

using namespace fw_nn;
using mlp::Activation;
using mlp::Layer;

TEST(Mlp, Activations)
{
	EXPECT_FLOAT_EQ(mlp::activate(-2.f, Activation::Identity), -2.f);
	EXPECT_FLOAT_EQ(mlp::activate(-2.f, Activation::Relu), 0.f);
	EXPECT_FLOAT_EQ(mlp::activate(3.f, Activation::Relu), 3.f);
	EXPECT_FLOAT_EQ(mlp::activate(0.5f, Activation::Tanh), tanhf(0.5f));
	EXPECT_FLOAT_EQ(mlp::activate(-1.f, Activation::Elu), expf(-1.f) - 1.f);
	EXPECT_FLOAT_EQ(mlp::activate(2.f, Activation::Elu), 2.f);
	EXPECT_FLOAT_EQ(mlp::activate(-2.f, Activation::LeakyRelu), -0.02f);
}

// 3 -> 2 (ELU) -> 2 (identity), weights in the torch.nn.Linear layout [outputs][inputs]
static const float kW0[6] = {1.f, -1.f, 0.5f,
			     -2.f, 0.f, 1.f
			     };
static const float kB0[2] = {0.1f, -0.2f};
static const float kW1[4] = {1.f, 2.f,
			     -1.f, 0.5f
			     };
static const float kB1[2] = {0.f, 1.f};
static const Layer kNet[2] = {{3, 2, kW0, kB0, Activation::Elu}, {2, 2, kW1, kB1, Activation::Identity}};

TEST(Mlp, ForwardMatchesHandComputation)
{
	const float x[3] = {0.5f, 1.f, -1.f};
	// layer 0: [0.5 - 1 - 0.5 + 0.1, -1 - 1 - 0.2] = [-0.9, -2.2], ELU
	const float h0 = expm1f(-0.9f);
	const float h1 = expm1f(-2.2f);
	float y[2];
	float a[4], b[4];
	ASSERT_EQ(mlp::layout_problem(kNet, 2, 3, 2, 4), nullptr);
	mlp::forward(kNet, 2, x, y, a, b);
	EXPECT_NEAR(y[0], h0 + 2.f * h1, 1e-6f);
	EXPECT_NEAR(y[1], -h0 + 0.5f * h1 + 1.f, 1e-6f);
}

TEST(Mlp, LayoutProblems)
{
	EXPECT_NE(mlp::layout_problem(kNet, 2, 4, 2, 4), nullptr); // input size
	EXPECT_NE(mlp::layout_problem(kNet, 2, 3, 3, 4), nullptr); // output size
	EXPECT_NE(mlp::layout_problem(kNet, 2, 3, 2, 1), nullptr); // scratch too small
	EXPECT_NE(mlp::layout_problem(kNet, 0, 3, 2, 4), nullptr); // no layers

	const Layer broken[2] = {{3, 2, kW0, kB0, Activation::Elu}, {3, 2, kW1, kB1, Activation::Identity}};
	EXPECT_NE(mlp::layout_problem(broken, 2, 3, 2, 4), nullptr); // chain mismatch

	const Layer missing[1] = {{3, 2, kW0, nullptr, Activation::Elu}};
	EXPECT_NE(mlp::layout_problem(missing, 1, 3, 2, 4), nullptr);
}

TEST(Mlp, CompiledPolicyRuns)
{
	ASSERT_EQ(mlp::layout_problem(policy::kLayers, policy::kNumLayers, policy::kInputSize, policy::kOutputSize,
				      policy::kMaxWidth), nullptr);

	float x[policy::kInputSize];

	for (int i = 0; i < policy::kInputSize; i++) {
		x[i] = 0.1f * (float)(i - 7);
	}

	float y[policy::kOutputSize];
	float a[policy::kMaxWidth], b[policy::kMaxWidth];
	mlp::forward(policy::kLayers, policy::kNumLayers, x, y, a, b);

	for (int i = 0; i < policy::kOutputSize; i++) {
		EXPECT_TRUE(std::isfinite(y[i]));

		if (policy::kIsPlaceholder) {
			EXPECT_FLOAT_EQ(y[i], 0.f);
		}
	}

	for (int i = 0; i < policy::kInputSize; i++) {
		EXPECT_GT(policy::kObservationStd[i], 0.f);
	}
}
