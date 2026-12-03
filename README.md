# Embodied Intelligence for Spectrum Map Construction in Low-Altitude Wireless Networks

Hongtao Liang, Yiyao Wan, Jiahuan Ji, Lingda Meng, Fuhui Zhou, Qihui Wu

Nanjing University of Aeronautics and Astronautics

[Paper](https://arxiv.org/abs/2611.32799) | [Project page](https://lht-research.github.io/ecdnet/)

<p align="center">
  <img src="assets/teaser.gif" width="900" alt="Closed-loop spectrum map construction by ECDNet">
  <br>
  <sub>Ground truth with the UAV route (left), ECDNet estimate at the current step (middle), and RMSE against the flight step (right).</sub>
</p>

ECDNet is an embodied cognition and decision network for UAV spectrum map construction in low-altitude wireless networks. Perception, cognition, and execution are coupled in a closed loop. A physics-informed estimator with distance-aware convolutions reconstructs the four-band spectrum map from sparse readings, and a semantic bridge passes global map features to the exploration policy, which selects the next sensing action.

<p align="center">
  <img src="assets/framework.png" width="900" alt="Framework of ECDNet">
</p>

## Highlights

- Spectrum map construction and UAV flight decisions are coupled in one closed loop, and the four-band map is refined after every reading along the route selected online by the policy.
- Under the non-revisiting spiral protocol, the lowest RMSE and the highest SSIM among all compared methods are attained by ECDNet at all six operating points. At a sampling rate of 4.00%, an RMSE of 2.787 dBm is attained, which is 47.8% lower than that of the strongest baseline.
- With 1.00% of the grid sampled, a lower RMSE is attained by ECDNet than by U-Net with 4.00% of the grid sampled, which corresponds to 75% fewer sampled locations.
- The complete model loop runs onboard a Jetson Orin NX in 37.33 ms within a 100 ms control period, and the closed loop is demonstrated in campus and forest field tests.

## Getting started

```bash
pip install -r requirements.txt
python scripts/download_weights.py
python scripts/demo.py
```

Python 3.10 or later is required. A GPU is optional, and on a CPU the demo runs all 12 demonstration scenes in a few minutes. The experiments in the paper used PyTorch 2.0.1, and the released code has been verified with PyTorch 2.7.1.

## Dataset

The simulation training and validation maps used in the paper are publicly available. See [DATASET.md](DATASET.md) for the download link and the data format.

## Citation

```bibtex
@article{liang2026embodied,
  title   = {Embodied Intelligence for Spectrum Map Construction in Low-Altitude Wireless Networks},
  author  = {Liang, Hongtao and Wan, Yiyao and Ji, Jiahuan and Meng, Lingda and Zhou, Fuhui and Wu, Qihui},
  journal = {arXiv preprint arXiv:2611.32799},
  year    = {2026}
}
```

## License

See [LICENSE](LICENSE) and [LICENSE-DATA](LICENSE-DATA).
