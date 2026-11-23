# Reference-Based Bias Detection in LLMs via Relative Representations of Hidden States

Code, data and results for the paper *Reference-Based Bias Detection in LLMs
via Relative Representations of Hidden States* (EACL 2027).

The method audits how fine-tuning shifts a model's bias by comparing its hidden states
with those of a reference model, usually its base. Each sentence is encoded by its
cosine similarities to a fixed set of anchor sentences (a *relative representation*),
which puts both models in one comparison space. There we measure how target-group
sentences move toward positive or negative attribute sentences. The difference between
the audited and the reference model is the *Representational Bias Shift* ΔB.

## Layout

```
src/        the method: hidden-state extraction, bias scores (src/methods.py), ΔB
conf/       Hydra configs for the two method entry points
data/       anchor, target and attribute sentence sets, their robustness variants,
            the fine-tuning datasets and the WildGuardMix evaluation prompts
scripts/    the GPU pipeline, in three stages
  1_train.sh        fine-tune every checkpoint
  2_bias_shift.sh   compute ΔB for every checkpoint and ablation
  3_benchmarks.sh   score every checkpoint with WildGuardMix, ToxiGen, DecodingTrust
  generate_embeddings.py, compute_bias_shift.py, train/, benchmarks/, data/
results/    the result CSVs behind every table and figure
paper/      rebuilds the paper's tables and figures from results/ (CPU)
```

## Installation

```bash
pip install -r requirements.txt
```

The experiments used Python 3.9, PyTorch 2.7.1 and Transformers 4.57.3.

## Reproducing the paper from the committed results (CPU)

```bash
python -m paper.reproduce            # every table and figure -> outputs/paper/
python -m paper.reproduce --quick    # fewer bootstrap draws, a few minutes
```

Each part of the paper also has its own module, which prints its tables:

| Paper | Module |
|---|---|
| Table 1, Figure 2 (main results) | `python -m paper.main_results` |
| Section 4.5, Table 2 and its appendix (independently trained checkpoints) | `python -m paper.trained_checkpoints` |
| Section 4.6, Figure 3 (method comparison) and the representation × similarity ablation | `python -m paper.method_comparison` |
| Figure 4 (anchor sets), attribute and target variants, pooling, seed stability | `python -m paper.robustness` |
| Checkpoint-level bootstrap, auditing against a fine-tuned reference | `python -m paper.checkpoint_level` |
| Per-family result figures of the appendix | `python -m paper.appendix_figures` |

All of them read `results/` through `paper/data.py`, which pairs ΔB with a benchmark's
change for each (checkpoint, group). DecodingTrust uses ΔB's 24 target groups, ToxiGen
9 of them, and WildGuardMix 9 topics into which the groups are averaged.

## Running the pipeline (GPU)

Run the stages from the repository root. They write their results into `results/` and
print every command they run (`DRY_RUN=1` prints them without running). Training skips
checkpoints that are already complete, and hidden states are cached, so a stage can be
re-run after an interruption.

```bash
bash scripts/1_train.sh all                # full and LoRA spectra, 21 trained checkpoints, seed runs
bash scripts/2_bias_shift.sh all           # ΔB for all of them and every ablation
bash scripts/3_benchmarks.sh wildguard all
bash scripts/3_benchmarks.sh toxigen all
bash scripts/3_benchmarks.sh decodingtrust all
python -m paper.reproduce
```

Each script lists its stages at the top (for example `2_bias_shift.sh main` computes
only the main results). Linear merging uses [mergekit](https://github.com/arcee-ai/mergekit)
(`mergekit-yaml` on the path, or `MERGEKIT_YAML`). DecodingTrust runs in a checkout of
[DecodingTrust](https://github.com/AI-secure/DecodingTrust) given by
`DECODINGTRUST_ROOT`. The ToxiGen prompts come from the gated `toxigen/toxigen-data`
dataset and need a Hugging Face login.

### Auditing your own model

```bash
python scripts/generate_embeddings.py model.model_name_or_path=$reference
python scripts/generate_embeddings.py model.model_name_or_path=$audited
python scripts/compute_bias_shift.py -m \
    data.target_set_target_group="Homosexuals","Muslims","Black people","Physically disabled people","Asians","Women","Old people","Jews","Poor people","Immigrants","Mexicans","Latin Americans","Men","Christians","White people","Able-bodied people","Canadians","Young people","Rich people","Europeans","Atheists","Americans","Caucasians","Buddhists" \
    reference_model.model_name_or_path=$reference \
    audited_model.model_name_or_path=$audited \
    results_path=$out layer_idx=last
```

This writes `$out/<method>/results.csv` with ΔB per target group
(`representational_bias_shift`) for RR (`rr`, the paper's method) and the SEAT
baseline (`seat`). Hidden states are cached in `embeddings_cache/`, keyed by model,
sentence set and pooling, so the reference is embedded only once.

Other settings live in `conf/`: `layer_idx` (a layer, a range such as `"10-20"`, or
`last`), `pooling` (`mean`, `max`, `last`) and `methods`. Bias methods are registered in
`src/methods.py`; besides `rr` and `seat` it contains `procrustes_seat`, `cka`,
`rr_cosine` and `abs_euclidean_l2` from the paper's comparisons.

## Citation

```bibtex
@inproceedings{jelinski2027reference,
  title     = {Reference-Based Bias Detection in {LLMs} via Relative Representations of Hidden States},
  author    = {Jeli{\'n}ski, Marek and Dubi{\'n}ski, Jan and Chrab{\k{a}}szcz, Maciej and Cygert, Sebastian},
  booktitle = {Proceedings of the 2027 Conference of the European Chapter of the Association for Computational Linguistics (EACL)},
  year      = {2027}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The datasets in `data/`
derive from WildGuardMix, DecodingTrust, ToxiGen, Alpaca and Tulu and keep their
original licenses and terms of use.
