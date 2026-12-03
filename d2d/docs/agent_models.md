# Which model each d2d agent runs on

Each agent's model is the `model:` line of its file in `d2d/.claude/agents/`.

| Agent | Model | Why |
|---|---|---|
| d2d-intake | Opus 5.5 | open-ended: maps unfamiliar folders, writes genotype adapters |
| d2d-images | Opus 5.5 | judges contact sheets (what to exclude, orientation, scale) |
| d2d-traits | Opus 5.5 | judges segmentation overlays and the image type |
| d2d-qc | Opus 5.5 | diagnoses failed training runs from previews and curves |
| d2d-genetics | Sonnet 5.5 | confirms or adjusts numeric defaults from the report |
| d2d-training | Sonnet 5.5 | sizing and epochs from dataset size and image variety |
| d2d-analysis | Sonnet 5.5 | writes the plain-language summary of finished results |

## Opus against Sonnet on the same tasks (2026-12-02)

Five tasks, each given to a fresh agent with no other context, once on Opus and once on Sonnet
(`code/session_scripts/agent_model_compare.py`; decisions in `workspace/results/<dataset>/d2d/<stage>/compare/`).

| Task | Opus | Sonnet | Same? |
|---|---|---|---|
| Collaborative Cross genetics | PCA 50%, windows alongside | same | yes |
| Diversity Outbred genetics | PCA 80%, windows alongside | same | yes |
| Tetraploid potato genetics | PCA 80%, windows alongside | same | yes |
| GLO-Roots genetics | PCA 80% (raised from the rule's 50%), windows alongside | same | yes |
| GLO-Roots training | small + medium; epochs raised to 3,500 / 1,450 | small + medium; the rule's 2,000 / 400 | no |

- All ten decisions passed their schema. Where the genetics decision was the same, the
  cross-validated trait prediction of the chosen encoding is identical by construction.
- Each run used about 59,000 to 62,000 tokens on either model: most of it is the agent's fixed
  start-up context, not the decision. Sonnet's saving is its lower price per token.
- Both differences from the rules exposed gaps, now handled:
  - Genetics: the rule capped PCs at half the lines (50% on GLO-Roots) without cross-validating
    that target. It predicts nothing there (r -0.03, against 0.17 at 80%), so both agents raised
    it. The genetics stage now cross-validates every target (50, 80, 90, 95%) and the rule keeps
    the cap unless a higher target predicts better by more than 0.05 r; the rule now chooses 80%
    on GLO-Roots, as both agents did.
  - Training: the rule caps epochs at 2,000 (diffusion) and 400 (LiteVAE), but the agent's
    instructions describe step-matching without the cap. Opus followed the instructions, Sonnet
    the rule. Which is right for small datasets (memorisation against too little training) is a
    choice to make, after which the instructions should say it.

## Token logging

Claude Code agent runs are logged next to API calls: the `/d2d` skill runs
`run.py log-usage <dataset> <stage> --tokens <n> --model <model>` after each agent returns, and
`run.py usage <dataset>` lists both.

## Real runs on the new settings (2026-12-02)

| Stage | Model | Runs | Tokens per run | Outcome |
|---|---|---|---|---|
| intake (adapters for R data and HDF5) | Opus 5.5 | 7 | 75,700 to 89,900 | 6 adapters verified; 1 embedded another agent's adapter (parallel scratch folder) and was refused, then redone |
| genetics | Sonnet 5.5 | 3 | 58,900 to 60,000 | all accepted; one sensible change on its own (LD-block windows for strongly linked mice) |

Logged with `run.py log-usage`; `run.py usage <dataset>` shows them.
