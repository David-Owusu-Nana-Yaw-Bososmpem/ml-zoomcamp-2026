# Homework 8: Neural Networks and Deep Learning

## Contents
- `train.py`: complete reproducible PyTorch training and evaluation script.
- `data.zip`: the supplied fixed dataset archive (SHA-256 verified).
- `history_baseline.json`: metrics from the 10-epoch baseline phase.
- `history_augmented.json`: metrics from the 10-epoch augmentation phase.
- `answers.json`: the calculated homework answers.
- `hair_model_final.pt`: trained model checkpoint after the augmented phase.
- `training.log`: epoch-by-epoch CPU training output.
- `requirements-cpu.txt`: requested reference CPU package versions.

## Dataset verification
Expected SHA-256:
`9e53453e3017502f22860cb08558f0cdb343e102fb61feab75960616185e7d67`

The included `data.zip` matches this checksum.

## Numeric answers
| Question | Result |
|---|---:|
| Q1 | `nn.BCEWithLogitsLoss()` |
| Q2 | `20,073,473` trainable parameters |
| Q3 | `0.81` |
| Q4 | `0.139` |
| Q5 | `0.611` |
| Q6 | `0.70` |

The values above are calculated directly from the included history JSON files using the requested median, population standard deviation (`ddof=0`), and means.

## Run the assignment
Use Python 3.11 and install the pinned CPU requirements:

```bash
python -m pip install -r requirements-cpu.txt
unzip -q data.zip
python train.py --data-dir data --output-dir .
```

The script uses the fixed train/test directories, class mapping, seed 42, batch size 20, one persistent training DataLoader generator, the specified model, SGD optimizer, and an unchanged evaluation dataset/loader during both phases.

## Runtime note
The training run that generated the included histories was executed on CPU in the available environment, which had:
- Python 3.13.5
- PyTorch 2.10.0+cpu
- torchvision 0.25.0+cpu
- NumPy 2.3.5
- Pillow 12.3.0

The homework's requested reference environment is Python 3.11 with PyTorch 2.9.0+cpu, torchvision 0.24.0+cpu, NumPy 2.3.3, and Pillow 11.3.0. Those pinned versions are listed in `requirements-cpu.txt`. The included metrics are the actual run results from the environment above, not claimed to be generated with the pinned reference wheels.

## Learning in public
Suggested LinkedIn post (add your repository link before publishing):

> Completed Module 8 of Machine Learning Zoomcamp 2026. I trained a curly-versus-straight hair image classifier in PyTorch, recorded baseline metrics, and compared them with a second training phase using random rotation, resized cropping, and horizontal flips. I also kept the held-out evaluation pipeline unchanged to make the comparison reproducible.
>
> #mlzoomcamp @Alexey Grigorev

Publish the post yourself, tag Alexey Grigorev or DataTalksClub, and submit the resulting post URL with your homework.
