# Learning to Cooperate with Emergent Reputation and Consequence Reasoning

Tianyu Ren, Xuan Yao, Yujie He, Xiao-Jun Zeng, Fernando P. Santos · AAAI 2027 · [arXiv](https://arxiv.org/abs/2612.12999)

![LERC framework](assets/framework.png)

## Installation

```bash
conda create -n lerc python=3.11
conda activate lerc
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 pytorch-cuda=12.4 "mkl=2023.1.0" "intel-openmp=2023.1.0" -c pytorch -c nvidia

pip install -e ./meltingpot
pip install -e ./stable_baselines3
pip install -e .
```

## Training

The scripts use the hyperparameters reported in the paper.

```bash
cd lerc/scripts/train_scripts
./train_md.sh     # matrix game
./train_coin.sh   # coin game
./train_mp.sh     # Commons Harvest Open
```

Add `--use_wandb` to log to Weights & Biases. Runs are saved to `lerc/results/`.

## Evaluation

Set `policy_root` and `policy_episode` in the script, then run:

```bash
./eval_coin_checkpoint.sh
./eval_harvest_checkpoint.sh
```

## Baselines

Baseline methods follow their original papers: IPPO (Schulman et al., 2017), LR2 (Ren et al., AAMAS 2025), AdAlign (Duque et al., ICLR 2025), LOLA (Foerster et al., AAMAS 2018) and COMA (Foerster et al., AAAI 2018).

## Citation

```bibtex
@inproceedings{ren2027learning,
  title     = {Learning to Cooperate with Emergent Reputation and Consequence Reasoning},
  author    = {Ren, Tianyu and Yao, Xuan and He, Yujie and Zeng, Xiao-Jun and Santos, Fernando P.},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT. `meltingpot/` (Apache 2.0) and `stable_baselines3/` (MIT) keep their own licenses.
