# Fixed-wing neural control
#
# Debugging topic for the fixed-wing neural controller: the observation and action vectors of the policy and the time it takes to run
# Publisher: fw_nn_control
# Subscriber: logger

uint64 timestamp # [us] Time since system start
uint64 timestamp_sample # [us] Sampling timestamp of the angular velocity the step ran on

uint8 MAX_OBSERVATION_SIZE = 32
uint8 MAX_ACTION_SIZE = 8

float32[32] observation # Observation vector fed to the policy, before normalization. Unused elements are NaN
float32[8] action # Network output, before clamping. Unused elements are NaN
uint8 observation_size # Number of used elements in observation
uint8 action_size # Number of used elements in action

int16 waypoint_index # Mission item index of the active waypoint

int32 controller_time # [us] Time spent from input to output
int32 inference_time # [us] Time spent for NN inference
