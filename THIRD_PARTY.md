# Sources and attribution

- **MedMNIST v2 / MedMNIST 3.0.2 data:** Yang et al., *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8. The download command obtains BloodMNIST and PathMNIST from https://zenodo.org/records/10519652. Dataset terms and source acknowledgments remain with the upstream datasets; images are not redistributed here.
- **BloodMNIST source:** Acevedo et al., *A dataset of microscopic peripheral blood cell images for development of automatic recognition systems*, Data in Brief 30, 105474 (2020). https://doi.org/10.1016/j.dib.2020.105474.
- **PathMNIST source:** Kather et al., *100,000 histological images of human colorectal cancer and healthy tissue*. https://doi.org/10.5281/zenodo.1214456.
- **Opacus:** Yousefpour et al., *Opacus: User-Friendly Differential Privacy Library in PyTorch* (2021). https://arxiv.org/abs/2109.12298. Installed as a dependency for Poisson sampled Gaussian RDP calculations.
- **Poisson sampled Gaussian accounting:** Mironov, Talwar and Zhang, *Rényi Differential Privacy of the Sampled Gaussian Mechanism* (2019). https://arxiv.org/abs/1908.10530.
- **VRF:** RFC 9381, *Verifiable Random Functions*. https://www.rfc-editor.org/rfc/rfc9381. The implementation uses ECVRF-EDWARDS25519-SHA512-TAI; tests use Appendix B.3 vectors.
- **Proof-of-Learning:** Jia et al., *Proof-of-Learning: Definitions and Practice*, IEEE Symposium on Security and Privacy (2021). https://arxiv.org/abs/2103.05633. PoL_Lite implements checkpoint-distance selection in the common replay pipeline.
- **Balanced softmax:** Ren et al., *Balanced Meta-Softmax for Long-Tailed Visual Recognition*, NeurIPS (2020). https://arxiv.org/abs/2007.10740. The trainer uses the balanced-softmax log-prior adjustment.
- **Pivotal sampling:** Deville and Tillé, *Unequal Probability Sampling Without Replacement Through a Splitting Method*, Biometrika 85(1), 89–101 (1998). https://doi.org/10.1093/biomet/85.1.89.

PyTorch, NumPy, SciPy, scikit-learn, Opacus, Web3.py, eth-tester, PyEVM, py-solc-x and pytest retain their upstream licenses. No upstream source trees or installed dependency copies are bundled. `FLBudget.sol` retains its MIT SPDX declaration. Other project files have no project-wide license declaration.
