# Final 3D Gaussian Splatting Result

## Experiment Setting

- Scene: truck
- Dataset: Tanks and Temples truck
- Platform: Google Colab Pro
- GPU: NVIDIA A100 / G4
- Iteration: 15000
- Evaluation split: test
- Number of test views: 32

## Final Metrics at 15000 Iterations

- PSNR: 23.100359
- SSIM: 0.839782
- LPIPS: 0.200779

## Included Results

- `results.json`: final metric summary
- `metrics.log`: metric evaluation log
- `render.log`: rendering log
- `train_log.txt`: training log
- `renders/`: rendered novel-view images
- `gt/`: ground-truth images

## Note

This folder contains the final 15000-iteration experiment result used for submission.
Large intermediate files such as point cloud model files and TensorBoard event logs were excluded to reduce submission size.
