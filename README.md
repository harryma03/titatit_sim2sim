## MuJoCo ONNX Deployment

Run the exported ONNX policy in MuJoCo:

```bash
python -m pip install -r deploy_mujoco/requirements.txt
python deploy_mujoco/play_onnx.py --config deploy_mujoco/configs/titatit_onnx.yaml
```

Quick headless check:

```bash
python deploy_mujoco/play_onnx.py --no-viewer --duration 1.0 --cmd 1.0 0.0 0.0
```

Keyboard commands in the viewer:

- `W/S`: increase/decrease `vx`
- `A/D`: increase/decrease `vy`
- `Q/E`: increase/decrease yaw rate
- `X` or `R`: zero command

Optional video recording:

```bash
python deploy_mujoco/play_onnx.py --save-video
```

The default config uses `titatit_arm.onnx` and the simplified MuJoCo scene under
`resources/titati/mujoco/`.
