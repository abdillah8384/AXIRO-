"""Menulis simulations_3d/axiro_humanoid.xml: model humanoid AXIRO (MIT) untuk mesin MuJoCo.
Ukuran diambil dari robot contoh 07 (tools/humanoid_body.py): paha 0.40 m, betis 0.40 m, pergelangan 0.08 m di atas telapak.
Pose satu kaki dihitung di sini: telapak kiri datar di lantai dan pusat massa tepat di atasnya.   python tools/humanoid_model.py"""
import os, sys
import numpy as np
def side(s, y):
    leg = f'''
      <body name="thigh_{s}" pos="0 {0.1*y} 0">
        <joint name="hip_roll_{s}" axis="{y} 0 0" range="-25 45" damping="4"/>
        <joint name="hip_yaw_{s}" axis="0 0 {y}" range="-40 40" damping="4"/>
        <joint name="hip_pitch_{s}" axis="0 1 0" range="-120 40" damping="4"/>
        <geom type="capsule" fromto="0 0 -.05 0 0 -.35" size=".06" mass="6"/>
        <body name="shin_{s}" pos="0 0 -.4">
          <joint name="knee_{s}" axis="0 1 0" range="0 140" damping="2"/>
          <geom type="capsule" fromto="0 0 -.05 0 0 -.33" size=".045" mass="3.2"/>
          <body name="foot_{s}" pos="0 0 -.4">
            <joint name="ankle_pitch_{s}" axis="0 1 0" range="-50 40" damping="1"/>
            <joint name="ankle_roll_{s}" axis="{y} 0 0" range="-25 25" damping="1"/>
            <geom name="sole_{s}" type="box" pos=".04 0 -.069" size=".125 .049 .011" mass=".9"/>
          </body>
        </body>
      </body>'''
    arm = f'''
          <body name="upper_arm_{s}" pos="0 {0.205*y} .09">
            <joint name="shoulder_pitch_{s}" axis="0 1 0" range="-170 60"/>
            <joint name="shoulder_roll_{s}" axis="{y} 0 0" range="-10 150"/>
            <geom type="capsule" fromto="0 {0.015*y} -.05 0 {0.015*y} -.22" size=".042" mass="1.9"/>
            <body name="forearm_{s}" pos="0 {0.015*y} -.27">
              <joint name="elbow_{s}" axis="0 1 0" range="-140 5"/>
              <geom type="capsule" fromto="0 0 -.04 0 0 -.21" size=".034" mass="1.2"/>
              <body name="hand_{s}" pos="0 0 -.27"><geom type="sphere" size=".04" mass=".4"/></body>
            </body>
          </body>'''
    return leg, arm
def motor(j, g): return f'    <motor name="{j}" joint="{j}" gear="{g}"/>\n'
def xml(key=''):
    (lr, ar), (ll, al) = side('r', -1), side('l', 1)
    act = ''.join(motor(f'waist_{j}', 100) for j in ('yaw', 'pitch', 'roll'))
    for s in 'rl':
        for j, g in (('hip_roll', 120), ('hip_yaw', 60), ('hip_pitch', 160), ('knee', 160), ('ankle_pitch', 80), ('ankle_roll', 50)): act += motor(f'{j}_{s}', g)
    for s in 'rl':
        for j, g in (('shoulder_pitch', 40), ('shoulder_roll', 40), ('elbow', 40)): act += motor(f'{j}_{s}', g)
    return f'''<!-- AXIRO humanoid, 27 degrees of freedom, 21 motors. MIT License, Copyright (c) 2026 Muhammad Abdillah.
     Written by tools/humanoid_model.py from the dimensions of the AXIRO robot (examples 07 and 08). -->
<mujoco model="AXIRO humanoid">
  <option timestep="0.004" integrator="implicitfast"/>
  <default>
    <joint type="hinge" limited="true" damping="1" armature=".02"/>
    <geom condim="3" friction=".9" solref=".01 1" rgba=".9 .92 .95 1"/>
    <motor ctrllimited="true" ctrlrange="-1 1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 .05"/>
    <body name="pelvis" pos="0 0 .88">
      <freejoint name="root"/>
      <geom type="capsule" fromto="0 -.05 0 0 .05 0" size=".075" mass="8"/>{lr}{ll}
      <body name="waist" pos="0 0 .12">
        <joint name="waist_yaw" axis="0 0 1" range="-45 45" damping="4"/>
        <joint name="waist_pitch" axis="0 1 0" range="-30 70" damping="4"/>
        <joint name="waist_roll" axis="1 0 0" range="-35 35" damping="4"/>
        <geom type="capsule" fromto="0 -.02 0 0 .02 0" size=".07" mass="3"/>
        <body name="chest" pos="0 0 .21">
          <geom type="box" size=".09 .15 .13" mass="15"/>
          <body name="head" pos="0 0 .295"><geom type="sphere" size=".1" mass="3.6"/></body>{ar}{al}
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="pelvis" body2="chest"/>
    <exclude body1="waist" body2="thigh_r"/>
    <exclude body1="waist" body2="thigh_l"/>
  </contact>
  <actuator>
{act}  </actuator>
{key}</mujoco>
'''
def pose():
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml()); d = mujoco.MjData(m); q = m.qpos0.copy()
    J = lambda n: m.jnt_qposadr[m.joint(n).id]
    for n, v in dict(knee_l=.35, hip_pitch_l=-.2, ankle_pitch_l=-.15, hip_roll_r=.22, hip_pitch_r=-.75, knee_r=1.35, ankle_pitch_r=.2, shoulder_pitch_r=.15, shoulder_pitch_l=-.25, shoulder_roll_r=.55, shoulder_roll_l=.45, elbow_r=-.6, elbow_l=-.7).items(): q[J(n)] = v
    foot, root = m.body('foot_l').id, m.body('pelvis').id
    use = list(range(6)) + [m.jnt_dofadr[m.joint(n).id] for n in ('hip_roll_l', 'hip_pitch_l', 'ankle_pitch_l', 'ankle_roll_l', 'waist_roll', 'waist_pitch', 'hip_yaw_l')]
    w = np.array([1, 1, 1, .15, .15, .05, 1, 1, 1, 1, .3, .3, .05])
    for _ in range(300):
        d.qpos[:] = q; mujoco.mj_forward(m, d); a, b, c = (np.zeros((3, m.nv)) for _ in range(3))
        mujoco.mj_jacBody(m, d, a, b, foot); mujoco.mj_jacSubtreeCom(m, d, c, root); R = d.xmat[foot].reshape(3, 3)
        tilt = 0.5 * sum(np.cross(R[:, i], np.eye(3)[:, i]) for i in range(3))
        e = np.r_[np.array([0, .1, .08]) - d.xpos[foot], tilt, (d.xpos[foot] + [.035, 0, 0] - d.subtree_com[root])[:2]]
        A = np.vstack([a, b, c[:2]])[:, use]; dq = np.zeros(m.nv); dq[use] = w * (np.linalg.pinv(A * w) @ e); mujoco.mj_integratePos(m, q, .5 * dq, 1)
    assert np.abs(e).max() < 1e-9, e
    for j in range(1, m.njnt): lo, hi = m.jnt_range[j]; v = q[m.jnt_qposadr[j]]; assert lo < v < hi, (m.joint(j).name, v)
    return q, m
if __name__ == '__main__':
    q, m = pose(); out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'simulations_3d', 'axiro_humanoid.xml')
    open(out, 'w', newline='\n').write(xml('  <keyframe>\n    <key name="stand_on_left_leg" qpos="' + ' '.join(f'{x:.9g}' for x in q) + '"/>\n  </keyframe>\n'))
    print(out, 'mass', m.body_subtreemass[0], 'nv', m.nv, 'nu', m.nu)
