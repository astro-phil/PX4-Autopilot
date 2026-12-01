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
 * @file mlp.hpp
 * Inference of a small multilayer perceptron: dense layers with an activation
 * after each. Header only and free of module dependencies so it can be unit
 * tested directly. The weights come from policy.cpp, written by export_policy.py.
 */

#pragma once

#include <math.h>
#include <stdint.h>

namespace fw_nn
{
namespace mlp
{

enum class Activation : uint8_t {
	Identity = 0,
	Relu = 1,
	Tanh = 2,
	Elu = 3, // alpha 1, as torch.nn.ELU()
	LeakyRelu = 4, // negative slope 0.01, as torch.nn.LeakyReLU()
};

struct Layer {
	uint16_t inputs;
	uint16_t outputs;
	const float *weights; // [outputs][inputs], row major, the torch.nn.Linear layout
	const float *biases; // [outputs]
	Activation activation;
};

static constexpr float kLeakyReluSlope = 0.01f;

static inline float activate(float x, Activation activation)
{
	switch (activation) {
	case Activation::Relu: return (x > 0.f) ? x : 0.f;

	case Activation::Tanh: return tanhf(x);

	case Activation::Elu: return (x > 0.f) ? x : expm1f(x);

	case Activation::LeakyRelu: return (x > 0.f) ? x : kLeakyReluSlope * x;

	case Activation::Identity:
	default: return x;
	}
}

/**
 * Why the layers cannot be run as a network from input_size to output_size with
 * scratch buffers of buffer_size floats, or nullptr when they can.
 */
static inline const char *layout_problem(const Layer *layers, int num_layers, int input_size, int output_size,
		int buffer_size)
{
	if ((layers == nullptr) || (num_layers < 1)) {
		return "no layers";
	}

	if (layers[0].inputs != input_size) {
		return "first layer inputs differ from the observation size";
	}

	for (int i = 0; i < num_layers; i++) {
		if ((layers[i].weights == nullptr) || (layers[i].biases == nullptr)) {
			return "layer without weights or biases";
		}

		if ((layers[i].inputs < 1) || (layers[i].outputs < 1) || (layers[i].outputs > buffer_size)) {
			return "layer width out of range";
		}

		if ((i > 0) && (layers[i].inputs != layers[i - 1].outputs)) {
			return "layer inputs differ from the previous layer outputs";
		}
	}

	if (layers[num_layers - 1].outputs != output_size) {
		return "last layer outputs differ from the action size";
	}

	return nullptr;
}

/**
 * Run the network. The layers must have passed layout_problem() with the sizes of
 * input, output and the two scratch buffers. output may alias neither buffer.
 */
static inline void forward(const Layer *layers, int num_layers, const float *input, float *output,
			   float *buffer_a, float *buffer_b)
{
	const float *in = input;

	for (int l = 0; l < num_layers; l++) {
		const Layer &layer = layers[l];
		float *out = (l == num_layers - 1) ? output : ((l % 2 == 0) ? buffer_a : buffer_b);

		for (int o = 0; o < layer.outputs; o++) {
			const float *row = &layer.weights[o * layer.inputs];
			float sum = layer.biases[o];

			for (int i = 0; i < layer.inputs; i++) {
				sum += row[i] * in[i];
			}

			out[o] = activate(sum, layer.activation);
		}

		in = out;
	}
}

} // namespace mlp
} // namespace fw_nn
