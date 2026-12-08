"""Open the single-rail model (model_rail.xml) in the MuJoCo viewer, with physics running.

    python view_rail.py

Starts in the park pose (arm hanging straight, arm's plane along the rail: base count ~530). The Control panel on the
right moves the bot:  drive_x = rail speed (m/s),  a1..a5 = arm joints (servo ids 0..4),
claw = gripper (0 closed .. 0.542 open = 38 mm, like the real one).  To return to park: Simulation panel > Load key (key 0)
or Reset (park is all zeros).
"""
import os
import mujoco
import mujoco.viewer

here = os.path.dirname(os.path.abspath(__file__))
model = mujoco.MjModel.from_xml_path(os.path.join(here, "model_rail.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)   # park; with ctrl at 0 the base servo would swing to its limit
mujoco.viewer.launch(model, data)
