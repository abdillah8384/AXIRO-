# AXIRO 3D Engineering Simulations (`simulations_3d/`)

This folder contains standalone, editable `.axr` scripts for AXIRO's built-in 3D simulation engine (`axiro-scene`).
You can open this folder directly in **AXIRO Studio -> 3D Sim -> Simulations Folder** (or click **Open Folder...** to switch to your own folder of engineering designs), edit any dynamics/controller/geometry script, or add your own `.axr` files.

## Included Engineering Systems

| File | System | Control / Physics |
|---|---|---|
| `01_damped_pendulum.axr` | Damped Simple Pendulum | Nonlinear ODE + live Length & Damping sliders |
| `02_ball_on_plate_pid_lqr_mpc.axr` | Ball-on-Plate (4 Viewports) | Side-by-side No Control vs PID vs LQR vs MPC with observer |
| `03_inverted_pendulum_cart.axr` | Inverted Pendulum on a Cart | Full nonlinear cart-pole + LQR stabilization + disturbances |
| `04_rotary_inverted_pendulum.axr` | Rotary Inverted Pendulum (Furuta) | Coupled 3D rotary arm & vertical pendulum + LQR control |
| `05_quadcopter_3d.axr` | 3D Quadcopter Flight Control | 6-DOF rigid-body quadcopter tracking a 3D figure-8 trajectory |
| `06_double_pendulum_chaos.axr` | Double Pendulum | Exact coupled Lagrangian nonlinear chaotic dynamics |
| `07_humanoid_balance_lqr_lqg.axr` | Humanoid Balance | Three-link nonlinear dynamics, LQR vs LQG |
| `08_humanoid_walking_lqg.axr` | Humanoid Walking | Footstep and ZMP plan, LQG tracking, leg inverse kinematics |
| `09_humanoid_mujoco_lqr.axr` | Full Humanoid on One Leg | 27 DoF and contacts by MuJoCo, LQR, whole-body movement (AXIRO version of the MuJoCo.jl example) |
| `10_quadrotor_design_optimization.axr` | Quadrotor Design | Sizing by optimization, then flight of the resulting design in MuJoCo |
| `11_transformer_design_fem.axr` | Transformer Design | 2D leakage-field FEM in every design iteration |

Examples 09 and 10 need MuJoCo; the first run installs it with `install_solver("mujoco")`.

## Designing Your Own 3D Engineering Simulation

1. Duplicate any `.axr` file in this folder (for example, `07_robot_arm_2dof.axr` or `08_satellite_attitude.axr`).
2. Define your 3D bodies inside `scene "Title" ... end` using `box`, `ball`, `tube`, `cone`, `ring`, `path`, `ground`, `view`, `camera`, `chart`, and `run`.
3. Update positions, orientations, links, readouts, and charts inside `while running(t) ... end` using `move`, `turn`, `link`, `paint`, `show`, `trace`, and `knob`.
4. Click **Refresh** in AXIRO Studio's **Simulations Folder** to run and iterate immediately.

## CLI Usage

```powershell
axiro sim simulations_3d/05_quadcopter_3d.axr --out quadcopter.gif
```
