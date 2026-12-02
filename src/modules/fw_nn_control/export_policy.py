#!/usr/bin/env python3
"""Write policy.hpp and policy.cpp for fw_nn_control from a trained multilayer perceptron.

Sources:
  --checkpoint model.pt   rsl_rl policy (needs torch), either:
                          - the TorchScript export of Isaac Lab's play.py (exported/policy.pt):
                            layers, activations and observation normalizer are read from the
                            module, and the export is checked against it numerically, or
                          - a training checkpoint (model_<n>.pt): the actor layers from the
                            model_state_dict (actor.<n>.* or actor.mlp.<n>.*), the empirical
                            observation normalizer if present, the hidden activation from
                            params/agent.yaml.
                          The training constants are read from params/env.yaml of the run
                          directory (next to the file or one folder up, as for exported/).
  --npz weights.npz       arrays w0, b0, w1, b1, ... (w as [outputs, inputs], the torch.nn.Linear
                          layout) and optionally obs_mean and obs_std.
  --placeholder           a network with zero output, so the module builds without a trained
                          policy. The module refuses its mode while it runs a placeholder.

The training constants (observation scales, mixer, policy rate) are those of the flying-wing
waypoint environment. Values missing from env.yaml, or all of them without --env-yaml or a run
directory, take the defaults below, which are the environment's defaults. The values used are
printed: check them against the training configuration.

Example:
  python3 export_policy.py --checkpoint logs/rsl_rl/flying_wing/2026-12-01_10-00-00/model_1500.pt
"""

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ACTIVATIONS = {'identity': 'Identity', 'relu': 'Relu', 'tanh': 'Tanh', 'elu': 'Elu', 'leaky_relu': 'LeakyRelu',
               'lrelu': 'LeakyRelu'}

# Must match kObservationSize in observations.hpp and kActionSize in actions.hpp
OBSERVATION_SIZE = 16
ACTION_SIZE = 4

# Training constants: (C++ name, env.yaml key, default, description). None in env.yaml disables a cap,
# written as -1.
CONSTANTS = [
    ('kAirspeedErrorScale', 'reward_airspeed_scale_mps', 2.0, 'airspeed error that normalizes the observation [m/s]'),
    ('kTrackErrorScale', 'obs_track_error_scale_m', 5.0, 'track error that normalizes the observations [m]'),
    ('kTrackErrorCap', 'obs_track_error_cap_m', 20.0, 'track error the observations saturate at [m], -1 none'),
    ('kDistanceScale', 'obs_distance_scale_m', 20.0, 'length that normalizes the along-track distance [m]'),
    ('kDistanceCap', 'obs_distance_cap_m', 80.0, 'along-track distance the observation saturates at [m], -1 none'),
    ('kBodyRateScale', 'obs_body_rate_scale_radps', 2.0, 'body rate that normalizes the observation [rad/s]'),
    ('kInverseHeightMin', 'ground_inverse_height_min_m', 0.1, 'height the inverse height is clamped to [m]'),
    ('kElevonLimit', 'elevon_limit_rad', 0.35, 'elevon deflection for a full-scale mixed command [rad]'),
    ('kThrottleTrim', 'throttle_trim', 0.0, 'throttle commanded by a zero throttle action'),
    ('kDifferentialLimit', 'differential_limit', 0.25, 'per-motor throttle offset at full yaw'),
]
DEFAULT_SURFACE_TRIM = {'servo_left': 0.0, 'servo_right': 0.0}
DEFAULT_POLICY_RATE = 20.0  # decimation 5 at sim dt 0.01 s

LICENSE = """/****************************************************************************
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
"""


def load_yaml(path):
    """Isaac Lab dumps configs with python tags (tuples, slices, ...): read them as plain data."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def construct_unknown(loader, suffix, node):
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        return loader.construct_scalar(node)

    Loader.add_multi_constructor('tag:yaml.org,2002:python/', construct_unknown)
    Loader.add_multi_constructor('!', construct_unknown)
    with open(path) as f:
        return yaml.load(f, Loader=Loader)


def training_constants(env):
    values, sources = {}, {}
    for name, key, default, _ in CONSTANTS:
        if env is not None and key in env:
            value = env[key]
            values[name] = -1.0 if value is None else float(value)
            sources[name] = 'env.yaml'
        else:
            values[name] = default
            sources[name] = 'default'
    trim = (env or {}).get('surface_trim_rad', DEFAULT_SURFACE_TRIM)
    values['kElevonTrim'] = [float(trim['servo_left']), float(trim['servo_right'])]
    sources['kElevonTrim'] = 'env.yaml' if env and 'surface_trim_rad' in env else 'default'
    try:
        values['kPolicyRate'] = 1.0 / (float(env['decimation']) * float(env['sim']['dt']))
        sources['kPolicyRate'] = 'env.yaml'
    except (TypeError, KeyError):
        values['kPolicyRate'] = DEFAULT_POLICY_RATE
        sources['kPolicyRate'] = 'default'
    if env is not None and env.get('observation_space') not in (None, OBSERVATION_SIZE):
        sys.exit(f'env.yaml has observation_space {env["observation_space"]}, the module builds {OBSERVATION_SIZE}')
    return values, sources


# rsl_rl EmpiricalNormalization: (x - mean) / (std + eps), eps 1e-2 unless changed
NORMALIZER_EPS = 1e-2
TORCH_ACTIVATIONS = {'ELU': 'elu', 'ReLU': 'relu', 'Tanh': 'tanh', 'LeakyReLU': 'leaky_relu', 'Identity': 'identity'}


def load_torchscript(module, torch):
    """Layers, per-layer activations and normalizer of a TorchScript policy, checked against the module."""
    state = {k: v.detach().cpu() for k, v in module.state_dict().items()}
    weights, biases, activations = [], [], []
    mean = std = None
    for name, sub in module.named_modules():
        kind = getattr(sub, 'original_name', type(sub).__name__)
        prefix = f'{name}.' if name else ''
        if kind == 'Linear':
            weights.append(state[prefix + 'weight'].numpy())
            biases.append(state[prefix + 'bias'].numpy())
            activations.append('identity')
        elif kind in TORCH_ACTIVATIONS and weights and kind != 'Identity':
            if activations[-1] != 'identity':
                sys.exit(f'two activations after layer {len(weights) - 1} ({name}) are not supported')
            if kind == 'ELU' and abs(float(getattr(sub, 'alpha', 1.0)) - 1.0) > 1e-6:
                sys.exit('ELU with alpha other than 1 is not supported')
            if kind == 'LeakyReLU' and abs(float(getattr(sub, 'negative_slope', 0.01)) - 0.01) > 1e-6:
                sys.exit('LeakyReLU with a negative slope other than 0.01 is not supported')
            activations[-1] = TORCH_ACTIVATIONS[kind]
        elif prefix + '_mean' in state and prefix + '_std' in state:
            if mean is not None:
                sys.exit('more than one observation normalizer in the module')
            eps = float(getattr(sub, 'eps', NORMALIZER_EPS))
            mean = state[prefix + '_mean'].numpy().reshape(-1)
            std = state[prefix + '_std'].numpy().reshape(-1) + eps
            print(f'observation normalizer {name}: eps {eps} added to the std')
    if not weights:
        sys.exit('no Linear layers in the TorchScript module')
    return weights, biases, activations, mean, std


def check_against_module(module, torch, weights, biases, activations, mean, std):
    """The exported network has to reproduce the module, or the structure is not what this script assumes."""
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 3.0, (256, weights[0].shape[1])).astype(np.float32)
    with torch.no_grad():
        expected = module(torch.from_numpy(x)).cpu().numpy()
    h = (x - (mean if mean is not None else 0.0)) / (std if std is not None else 1.0)
    functions = {'identity': lambda v: v, 'relu': lambda v: np.maximum(v, 0), 'tanh': np.tanh,
                 'elu': lambda v: np.where(v > 0, v, np.expm1(v)), 'leaky_relu': lambda v: np.where(v > 0, v, 0.01 * v)}
    for w, b, a in zip(weights, biases, activations):
        h = functions[a](h @ w.T + b)
    error = float(np.max(np.abs(h - expected)))
    scale = float(np.max(np.abs(expected))) + 1e-6
    if not np.isfinite(error) or error > 1e-4 * max(1.0, scale):
        sys.exit(f'the exported network differs from the TorchScript module by {error:.3g}: the module contains '
                 'something besides normalizer, Linear layers and activations (e.g. an output squashing), '
                 'which the C++ inference does not run')
    print(f'checked against the TorchScript module: max difference {error:.2e} on 256 random observations')


def load_checkpoint(path, normalizer_eps):
    import warnings

    import torch  # only needed for checkpoints

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            module = torch.jit.load(path, map_location='cpu')
        except RuntimeError:
            module = None
        if module is not None:
            weights, biases, activations, mean, std = load_torchscript(module, torch)
            check_against_module(module, torch, weights, biases, activations, mean, std)
            return weights, biases, activations, mean, std, 'TorchScript module'
        data = torch.load(path, map_location='cpu', weights_only=False)

    state = data.get('model_state_dict', data)
    weights, biases = [], []
    for prefix in ('actor.mlp.', 'actor.'):
        index = sorted({int(k[len(prefix):].split('.')[0]) for k in state
                        if k.startswith(prefix) and k.endswith('.weight') and k[len(prefix):].split('.')[0].isdigit()})
        if index:
            for i in index:
                weights.append(state[f'{prefix}{i}.weight'].numpy())
                biases.append(state[f'{prefix}{i}.bias'].numpy())
            break
    if not weights:
        sys.exit('no actor.<n>.weight or actor.mlp.<n>.weight keys in the checkpoint')

    mean = std = None
    norm = data.get('obs_norm_state_dict')
    if norm is not None:  # rsl_rl 2
        mean, std = norm['_mean'], norm['_std']
    else:
        for prefix in ('actor_obs_normalizer.', 'actor.obs_normalizer.'):  # rsl_rl 3
            if prefix + '_mean' in state:
                mean, std = state[prefix + '_mean'], state[prefix + '_std']
                break
    if mean is not None:
        mean = np.asarray(mean).reshape(-1)
        std = np.asarray(std).reshape(-1) + normalizer_eps
        print(f'observation normalizer: eps {normalizer_eps} added to the std (--normalizer-eps)')
    return weights, biases, None, mean, std, 'training checkpoint'


def load_npz(path):
    data = np.load(path)
    weights, biases = [], []
    while f'w{len(weights)}' in data:
        weights.append(data[f'w{len(weights)}'])
        biases.append(data[f'b{len(biases)}'])
    if not weights:
        sys.exit('no w0, b0 arrays in the npz file')
    mean = data['obs_mean'] if 'obs_mean' in data else None
    std = data['obs_std'] if 'obs_std' in data else None
    return weights, biases, mean, std


def placeholder(hidden):
    rng = np.random.default_rng(0)
    sizes = [OBSERVATION_SIZE] + hidden + [ACTION_SIZE]
    weights, biases = [], []
    for i in range(len(sizes) - 1):
        last = i == len(sizes) - 2
        w = np.zeros((sizes[i + 1], sizes[i])) if last else rng.normal(0, 1 / np.sqrt(sizes[i]), (sizes[i + 1], sizes[i]))
        weights.append(w)
        biases.append(np.zeros(sizes[i + 1]))
    return weights, biases, None, None


def literal(value):
    text = f'{float(value):.9g}'
    if '.' not in text and 'e' not in text:
        text += '.0'  # 0f is not a float literal, 0.0f is
    return text + 'f'


def floats(values, per_line=8):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    items = [literal(v) for v in values]
    # Each line starts with the index of its first element. Besides helping to find a
    # weight, the comment keeps astyle from indenting the list as a continuation of a
    # leading minus sign, so the generated files pass make check_format.
    lines = [f'/* {i} */ ' + ', '.join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return '\t' + ',\n\t'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', help='rsl_rl checkpoint (.pt)')
    source.add_argument('--npz', help='numpy archive with w0, b0, ... and optional obs_mean, obs_std')
    source.add_argument('--placeholder', action='store_true', help='zero output network')
    parser.add_argument('--env-yaml', help='training environment config, default params/env.yaml of the run')
    parser.add_argument('--agent-yaml', help='training agent config, default params/agent.yaml of the run')
    parser.add_argument('--activation', choices=sorted(ACTIVATIONS),
                        help='hidden layer activation, default from agent.yaml or elu')
    parser.add_argument('--normalizer-eps', type=float, default=NORMALIZER_EPS,
                        help='eps of the empirical normalizer of a training checkpoint, added to its std')
    parser.add_argument('--hidden', type=int, nargs='+', default=[32, 32], help='placeholder hidden layer widths')
    parser.add_argument('--out-dir', default=HERE, help='where to write policy.hpp and policy.cpp')
    args = parser.parse_args()

    run_params = None
    if args.checkpoint:
        # Training checkpoints are in the run directory, the play export in its exported/ folder
        folder = os.path.dirname(os.path.abspath(args.checkpoint))
        for candidate in (os.path.join(folder, 'params'), os.path.join(os.path.dirname(folder), 'params')):
            if os.path.isdir(candidate):
                run_params = candidate
                break
    env_yaml = args.env_yaml or (run_params and os.path.join(run_params, 'env.yaml'))
    agent_yaml = args.agent_yaml or (run_params and os.path.join(run_params, 'agent.yaml'))
    env = load_yaml(env_yaml) if env_yaml and os.path.exists(env_yaml) else None
    agent = load_yaml(agent_yaml) if agent_yaml and os.path.exists(agent_yaml) else None
    if args.env_yaml and env is None:
        sys.exit(f'{args.env_yaml} not found')

    activation = args.activation
    if activation is None:
        activation = str(((agent or {}).get('policy') or {}).get('activation', 'elu')).lower()
        if activation not in ACTIVATIONS:
            sys.exit(f'activation {activation!r} from agent.yaml is not supported, use one of {sorted(ACTIVATIONS)}')

    layer_activations = None
    activation_source = 'argument' if args.activation else 'agent.yaml' if agent else 'default'
    if args.checkpoint:
        weights, biases, layer_activations, mean, std, kind = load_checkpoint(args.checkpoint, args.normalizer_eps)
        origin = os.path.basename(args.checkpoint)
        if layer_activations is not None:
            activation_source = kind
            if args.activation:
                print('--activation ignored, the TorchScript module defines the activations')
    elif args.npz:
        weights, biases, mean, std = load_npz(args.npz)
        origin = os.path.basename(args.npz)
    else:
        weights, biases, mean, std = placeholder(args.hidden)
        origin = 'placeholder (zero output)'
    if layer_activations is None:
        layer_activations = [activation] * (len(weights) - 1) + ['identity']

    weights = [np.asarray(w, dtype=np.float32) for w in weights]
    biases = [np.asarray(b, dtype=np.float32).reshape(-1) for b in biases]
    for i, (w, b) in enumerate(zip(weights, biases)):
        if w.ndim != 2 or w.shape[0] != b.size:
            sys.exit(f'layer {i}: weight {w.shape} and bias {b.shape} do not match')
        if i > 0 and w.shape[1] != weights[i - 1].shape[0]:
            sys.exit(f'layer {i}: {w.shape[1]} inputs, previous layer has {weights[i - 1].shape[0]} outputs')
    if weights[0].shape[1] != OBSERVATION_SIZE:
        sys.exit(f'policy takes {weights[0].shape[1]} observations, the module builds {OBSERVATION_SIZE}: '
                 'change observations.hpp and OBSERVATION_SIZE together with the training environment')
    if weights[-1].shape[0] != ACTION_SIZE:
        sys.exit(f'policy outputs {weights[-1].shape[0]} actions, the module maps {ACTION_SIZE}: '
                 'change actions.hpp and ACTION_SIZE together with the training environment')
    if mean is None:
        mean, std = np.zeros(OBSERVATION_SIZE), np.ones(OBSERVATION_SIZE)
    mean, std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    if mean.size != OBSERVATION_SIZE or std.size != OBSERVATION_SIZE or not np.all(std > 0):
        sys.exit('observation normalizer must have one positive std per observation')

    constants, sources = training_constants(env)
    if env is None:
        print('WARNING: no env.yaml found, the training constants are the defaults of the flying-wing waypoint '
              'environment. Pass --env-yaml <run>/params/env.yaml if the policy was trained with other values.')
    if not math.isfinite(constants['kPolicyRate']) or constants['kPolicyRate'] <= 0:
        sys.exit('policy rate must be positive')
    print('training constants:')
    for name, value in constants.items():
        print(f'  {name:20s} {value}  ({sources[name]})')
    print(f'  {"activations":20s} {", ".join(layer_activations)}  ({activation_source})')

    n = len(weights)
    widths = [w.shape[0] for w in weights]
    note = f'Generated by export_policy.py from {origin}. Do not edit, run the script again.'
    constant_lines = [f'static constexpr float kPolicyRate = {literal(constants["kPolicyRate"])}; // [Hz] '
                      'rate the policy was trained at']
    for name, _, _, text in CONSTANTS:
        constant_lines.append(f'static constexpr float {name} = {literal(constants[name])}; // {text}')
    trim = ', '.join(literal(v) for v in constants['kElevonTrim'])
    constant_lines.append(f'static constexpr float kElevonTrim[2] = {{{trim}}}; // left, right, at zero action [rad]')
    constants_note = 'env.yaml' if env else 'defaults of the flying-wing waypoint environment'

    hpp = f"""{LICENSE}
/**
 * @file policy.hpp
 * {note}
 */

#pragma once

#include "mlp.hpp"

namespace fw_nn
{{
namespace policy
{{

static constexpr bool kIsPlaceholder = {'true' if args.placeholder else 'false'};
static constexpr int kInputSize = {OBSERVATION_SIZE};
static constexpr int kOutputSize = {ACTION_SIZE};
static constexpr int kNumLayers = {n};
static constexpr int kMaxWidth = {max(widths)};

extern const mlp::Layer kLayers[kNumLayers];

// The network is fed (observation - kObservationMean) / kObservationStd
extern const float kObservationMean[kInputSize];
extern const float kObservationStd[kInputSize];

// Training environment ({constants_note})
""" + '\n'.join(constant_lines) + """

} // namespace policy
} // namespace fw_nn
"""

    cpp = [f"""{LICENSE}
/**
 * @file policy.cpp
 * {note}
 */

#include "policy.hpp"

namespace fw_nn
{{
namespace policy
{{
namespace
{{
"""]
    for i, (w, b) in enumerate(zip(weights, biases)):
        cpp.append(f'const float kWeights{i}[{w.size}] = {{\n{floats(w)}}};\n\n')
        cpp.append(f'const float kBiases{i}[{b.size}] = {{\n{floats(b)}}};\n\n')
    cpp.append('} // namespace\n\nconst mlp::Layer kLayers[kNumLayers] = {\n')
    for i, w in enumerate(weights):
        a = ACTIVATIONS[layer_activations[i]]
        cpp.append(f'\t{{{w.shape[1]}, {w.shape[0]}, kWeights{i}, kBiases{i}, mlp::Activation::{a}}},\n')
    cpp.append('};\n\n')
    cpp.append(f'const float kObservationMean[kInputSize] = {{\n{floats(mean)}}};\n\n')
    cpp.append(f'const float kObservationStd[kInputSize] = {{\n{floats(std)}}};\n\n')
    cpp.append('} // namespace policy\n} // namespace fw_nn\n')

    with open(os.path.join(args.out_dir, 'policy.hpp'), 'w') as f:
        f.write(hpp)
    with open(os.path.join(args.out_dir, 'policy.cpp'), 'w') as f:
        f.write(''.join(cpp))
    print(f'wrote policy.hpp and policy.cpp: {OBSERVATION_SIZE} -> {" -> ".join(map(str, widths))} ({origin})')


if __name__ == '__main__':
    main()
