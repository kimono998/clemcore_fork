# Protect shared models across OpenEnv sessions

Each OpenEnv session has its own game state, but sessions share a loaded model because a separate copy for each session can exhaust GPU memory. The October integration serialized calls to each shared model to protect its state. This also makes a slow request delay every other session using that model.

Loading and closing games also require a lock because those operations modify Python's shared import state. This is independent of model inference.

This records the decision referenced by clemcore commits `241b69d` and `53e8972`.
