<div align="center">


# ACRE-MVC

### Adversarial Contrastive Multi-View Clustering via Representation Enhancement Guided by Reconstruction

**Lihao Yang, Yong Wang, Yazhou Ren, Yourui Huang, Guifu Lu, Xinwang Liu, Tianming Ni**

**Pattern Recognition, 2027**

[![Paper](https://img.shields.io/badge/Paper-Pattern%20Recognition-blue)](https://doi.org/10.1016/j.patcog.2026.115019)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.patcog.2026.115019-orange)](https://doi.org/10.1016/j.patcog.2026.115019)
[![GitHub stars](https://img.shields.io/github/stars/anhuiyanglihao/ACRE_MVC?style=flat)](https://github.com/anhuiyanglihao/ACRE_MVC/stargazers)

</div>

This repository contains the official implementation of **ACRE-MVC**, a deep multi-view clustering framework that integrates reconstruction-guided representation enhancement with adversarial contrastive learning.

## Overview

Existing deep multi-view clustering methods can be sensitive to unreliable input views and may provide insufficient discrimination when contrastive learning relies on easy in-batch negatives.

ACRE-MVC addresses these limitations by constructing an additional latent view from the original view representations. Reconstruction errors guide the adaptive fusion process, while adversarially generated negative samples encourage more discriminative embeddings. Cluster-level distribution alignment further promotes semantic agreement across views.



## Key Contributions

- **Reconstruction-Guided Representation Enhancement:** Uses reconstruction errors as a proxy for latent feature fidelity to adaptively combine information across views.
- **Enhanced Latent View:** Jointly learns from the original views and an additional latent view through reconstruction and contrastive objectives.
- **Adversarial Contrastive Learning:** Generates view-dependent hard negatives to improve the separation of learned representations.
- **Cluster Distribution Alignment:** Encourages consistent cluster assignments across different views.

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/anhuiyanglihao/ACRE_MVC.git
cd ACRE_MVC
```



## Citation

If you find our work useful in your research, please consider citing our paper:

```bibtex
@article{yang2027acre,
  title   = {Adversarial contrastive multi-view clustering via representation enhancement guided by reconstruction},
  author  = {Yang, Lihao and Wang, Yong and Ren, Yazhou and Huang, Yourui and Lu, Guifu and Liu, Xinwang and Ni, Tianming},
  journal = {Pattern Recognition},
  volume  = {183},
  pages   = {115019},
  year    = {2027},
  doi     = {10.1016/j.patcog.2026.115019}
}
```

