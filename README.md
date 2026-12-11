## 
<h1 align="center"><span style="color:#5088B8">Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead</h1>

<div align="center">
<a href="https://jessica-bader.github.io/">Jessica Bader*</a>,
<a href="https://mateuszpach.github.io/">Mateusz Pach*</a>,
<a href="https://sergebelongie.github.io/">Serge Belongie</a>,
<a href="https://bartoszzielinski.github.io/">Bartosz Zieliński</a>,
  <a href="https://dawrym.github.io/">Dawid Rymarczyk</a>,
<br>
<span style="font-size:13px"> * denotes co-first authorship </span>
<br>
<br>

[![arXiv](https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg)](https://arxiv.org/abs/2612.17284)
[![AoT-CF](https://img.shields.io/badge/HuggingFace-AoTCF-ffd21e.svg)](https://huggingface.co/datasets/Jessica-bader/AoT-CF)
[![AoT-CF](https://img.shields.io/badge/HuggingFace-COCOCHAOS-ffd21e.svg)](https://huggingface.co/datasets/Jessica-bader/COCOCHAOS)
</div>

<h3 align="center">Abstract</h3>

<p align="justify">
     Telling whether a video plays forward or backward, the Arrow of Time (AoT), is a natural test of temporal understanding in video and world models. We revisit evaluations of AoT and reveal that asymmetric video codec artifacts persist in videos and their embeddings, providing shortcuts to solving the AoT. To investigate reliance on these cues, we introduce two complementary approaches: COCOCHAOS measures sensitivity to video codec information, and AoT Codec-Free evaluates performance when video codec cues are unavailable. Using two common evaluation paradigms, probing and violation of expectation, we find that AoT assessment is sensitive to video codec artifacts, suggesting that some performance previously attributed to semantic AoT understanding may instead arise from video codec shortcuts.
</p>
<br>
<div align="center">
    <img src="assets/teaser.png" alt="Method" width="400">
</div>


## Code
This repository contains code for replicating the experiments in the paper "Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead".



# Citation
```bibtex
@article{bader2026videoandworldmodels,
  title={Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead}, 
  author={Jessica Bader and Mateusz Pach and Serge Belongie and Bartosz Zieli\'{n}ski and Dawid Rymarczyk},
  journal={arXiv},
  year={2026}
}
```
