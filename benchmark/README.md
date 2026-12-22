# Benchmark Test Set

Reference images used by the Hyperion paper for style-transfer benchmarking.

```text
benchmark/
├── sty/             # 40 style references (00.png ... 39.png) + manifest.json
└── cnt/             # 20 content references (00.png ... 19.png)
```

## Splits

| Split | Styles | Contents | Pairs |
|---|---|---|---|
| I2I (paper) | `00,10,14,20,27,28,33,38` (8) | `00,04,08,12,17` (5) | 40 |
| T2I (paper) | all 40 except `04` (39) | — | 39 × prompts |

The I2I subset follows the paper protocol. T2I excludes style `04`; add other
prompts on top of the 39 styles as needed.

## CSD weights

CSD / SCH use the weights released in
[`haofanwang/CSD_Score`](https://github.com/haofanwang/CSD_Score). From the repository root:

```bash
git clone https://github.com/haofanwang/CSD_Score.git third_party/CSD_Score
# Download ViT-L-14.pt and checkpoint.pth into third_party/CSD_Score/models/
# links: https://github.com/haofanwang/CSD_Score#download
pip install git+https://github.com/openai/CLIP.git "timm==0.6.12"
```

## Output naming

The batch evaluator expects generated files named with the style/content IDs:

```text
I2I:  cnt00_sty27.png   (template: cnt{cnt}_sty{sty}.png)
T2I:  sty27.png         (template: sty{sty}.png)
```

## Evaluate

```bash
# I2I, own metrics only (STM / Texture Energy / Orientation Coherence)
python scripts/eval_benchmark.py \
    --set i2i \
    --pred_dir outputs/i2i \
    --save_csv results/i2i_benchmark.csv

# I2I with CSD + CLIP + SCH (weights from https://github.com/haofanwang/CSD_Score)
python scripts/eval_benchmark.py \
    --set i2i \
    --pred_dir outputs/i2i \
    --csd_repo third_party/CSD_Score \
    --clip \
    --save_csv results/i2i_benchmark_full.csv
```

`scripts/eval_benchmark.py --help` lists all optional metrics and flags.
`--clip` needs `open-clip-torch` and `--dino`/`--gram` need `timm`/`torchvision`
(already in `requirements.txt`); `--lpips` needs `lpips` (also in `requirements.txt`).

## T2I paper protocol (39 styles × 6 prompts)

| id | prompt |
|---|---|
| `p0` | A cat sitting on a wooden table |
| `p1` | A sports car on a mountain road |
| `p2` | A field of sunflowers at sunset |
| `p3` | A dog running in a park |
| `p4` | A snowy mountain peak at dawn |
| `p5` | Portrait of a young woman |

Generate `outputs/<id>/sty<NN>.png` for each prompt, then score each prompt separately
and average the rows for the full 234-pair table:

```bash
python scripts/eval_benchmark.py \
    --set t2i \
    --pred_dir outputs/p0 \
    --prompt "A cat sitting on a wooden table" \
    --clip \
    --save_csv results/t2i_p0.csv
```

## Notes

- `sty/manifest.json` records the style ID, category, and a short description
  for each style reference.
- CSD weights (``ViT-L-14.pt`` and ``checkpoint.pth``) come from
  [`haofanwang/CSD_Score`](https://github.com/haofanwang/CSD_Score) and are loaded with
  ``--csd_repo third_party/CSD_Score``.
- Keep the original filenames when reporting numbers: the paper's tables and
  the evaluator both key on these IDs.
- Images are provided for reproducibility of the reported benchmark. Check the
  original asset licenses before redistributing them in another work.
