# Study guide

What was done in this project and why, in an order you can learn it from. Numbers and their sources are in [RESULTS.md](../RESULTS.md); day-by-day notes, including everything that broke, are in [LEARNING_LOG.md](../LEARNING_LOG.md). Section 7 lists the claims that turned out wrong. Section 8 is what's still running.

Everything here is preliminary: 3-5 trials per setting, one training seed per run.

## 1. The question

Take a public pretrained single-cell model and fine-tune it on a small group of donors. Can someone with the model tell which donors were in that group? How does the answer change with how many parameters you train, and with whether you train at all (in-context learning)?

Two threat models, kept separate throughout:
- **Seen cells:** the attacker has the exact cells used in training. High AUC means the model memorized cells.
- **Unseen cells:** the attacker has *other* cells from the same donor. High AUC means the model learned the donor, which is the more worrying result.

## 2. Vocabulary

- **Checkpoint:** saved weights of a pretrained model. We use Geneformer V1-10M, scGPT whole-human, and OLMo-2 1B.
- **Fine-tuning:** continue training from a checkpoint on new data, usually at a low learning rate so the pretrained knowledge survives.
- **Freezing:** train only some matrices. "Head" trains the output layer, "last2" the last two transformer layers, "full" everything.
- **LoRA:** freeze W (m x n) and train a low-rank update, `W + B A`, with B (m x r) and A (r x n). That is r(m+n) parameters instead of mn. B starts at zero, so training starts at exactly the pretrained model. `src/lora.py` is 30 lines; PEFT is the HuggingFace version of the same thing.
- **Continued pretraining:** fine-tune on the model's original objective (here masked genes, hidden bins, or next token).
- **Instruction tuning (SFT):** train on prompt-and-answer pairs, with loss only on the answer tokens.
- **In-context learning (ICL):** put labeled examples in the input. No weights change.
- **Early stopping:** stop when validation loss stops improving. It changes the training length, so it can look like a privacy effect.

## 3. How the attack works

1. Score each cell by how unusually low the fine-tuned model's loss on it is. Average over a donor's cells. AUC compares members with holdout donors.
2. **Calibrated attack:** compare against the public base model's loss, using the same masks. Cheap, but any shift that fine-tuning causes for *everyone* is noise.
3. **Shadow models / LiRA:** train several models the same way on *other* donors. Compare the target's loss with theirs. This removes "what any fine-tuned model does to this cell", which is exactly what the calibrated attack leaves in.
4. **Matched null (round 3):** treat each shadow as if it were the target. It saw neither members nor holdouts, so its AUC should be about 0.5. It has the target's config, cohort size and stopping rule, which our earlier null did not.

**Why the stronger attack mattered:** at 20 donors the calibrated attack gives unseen AUC 0.45-0.67; shadows give 0.72-0.81. A weak attack finding nothing is not evidence of privacy.

## 4. Controls, and what each one caught

| Control | Purpose | What it caught |
|---|---|---|
| Positive (few donors, many epochs) | Does the attack work at all? | scGPT diverging at lr 5e-4; scGPT with deterministic ties failing |
| Null (trained on unrelated donors) | Does the score favor members for another reason? | Cell-type composition bias in Phase 5; batch effects |
| "Model that saw neither group" | Is a release-date split confounded? | The AIDA v2 pretraining test, which was batch, not membership |
| Equal learning rates | Is LoRA vs freezing a rate effect? | Yes, partly |
| Fixed epochs | Is it the model or the stopping rule? | scGPT's low leakage was the stopping rule |

## 5. Round 3 experiments

**scGPT tie noise.** Many genes have the same count. Our tokenizer spreads such ties across bins at random, with noise fixed per cell, so a model could memorize the noise rather than the biology. We redraw the noise (about 79% of OneK1K tokens change) and re-run the attack on the trained model. Scores that stay high mean it memorized real content.

**Shadow attack at 20 to 200 donors.** Tests whether donor-level leakage fades with cohort size. AIDA can't go to 200, because no donors remain outside its 200-donor split to train shadows on.

**Olmo on cell sentences.** The state-of-the-art piece:
- **Cell sentence:** a cell's 50 most expressed genes, in rank order, as text (the Cell2Sentence idea).
- **Model:** OLMo-2 1B, an open language model from Ai2, adapted with LoRA r=16.
- **Arms:** instruction tuning on real gene names; the same with names swapped by a fixed permutation; continued pretraining on all tokens; plus zero-shot and few-shot prompting.
- **Why permute names:** a cell sentence still carries the same information, but the words no longer mean what the model learned in pretraining. The gap between real and permuted estimates what *language grounding* contributes.
- **Why few-shot:** the gap between few-shot and fine-tuned is what training bought over in-context learning. The comparison is uneven: few-shot sees at most 14 examples because of the context window, while fine-tuning sees thousands.
- **Privacy:** does the fine-tuned language model leak its donors, and does it leak more when trained on every token (more memorization targets) than on the answers alone?

### Round 3 results so far (details in RESULTS.md)
- **scGPT:** memorizes real content. Redrawn noise keeps seen AUC at 0.91-1.00.
- **50, 100 and 200 donors:** unseen-cell AUC is 0.65-0.71 at 50, 0.59-0.64 at 100, and 0.57 at 200 (OneK1K only), vs a null of 0.50. Donor-level leakage shrinks with cohort size but is still detectable at 200. Seen cells stay at 0.99-1.00 for full and last2 at every size.
- **20 donors:** with nulls trained the same way (about 0.51), unseen-cell AUC is 0.72-0.81. Donor-level leakage is real here.
- **Olmo:**
  - **Instruction tuning works:** AIDA F1 0.41-0.46, accuracy about 0.67.
  - **Real gene names barely beat permuted names** (+0.01-0.05).
  - **It leaks its donors under a shadow attack:** seen 1.00, unseen up to 0.87.
  - **Fine-tuning vs prompting (fair re-run):** with random examples, prompting is near chance. With the 8 most similar training cells as examples, it reaches accuracy 0.45-0.50, but a plain vote over those same 8 cells does better (0.53-0.56). Fine-tuning reaches 0.68-0.73. So training bought about +0.2 F1, mainly because it can learn from thousands of cells instead of 8.
  - **Interview answer in one line:** "Prompting a 1B model was a worse nearest-neighbor classifier; fine-tuning with LoRA added about 0.2 F1, at the cost of the weights memorizing donors, which I measured with shadow-model attacks." 

## 6. Questions to be able to answer aloud

1. Why fine-tune instead of prompting? (Section 5, few-shot vs fine-tuned, and what each costs in privacy.)
2. What does rank mean, and how was it chosen?
3. How do you know the attack isn't picking up batch? (Stratified AUC, matched nulls, AIDA v2 as a failed example.)
4. Does language help, or is it the statistics of the gene list? (Real vs permuted.)
5. Why did you change your mind about scGPT? (Section 7.)
6. What would you do differently? (Run shadow attacks and positive controls for every tokenization before any sweep.)

Hands-on, in `learn/` when you want it: SVD of a full fine-tuning update (is it already low rank?), and LoRA parameter counts by hand.

## 7. Claims that were wrong

See "Corrections log" in RESULTS.md. Short version: donor-level leakage does not obviously fade by 50 donors; scGPT "barely leaking" was early stopping; the scGPT binning "bug" is unproven; LoRA equals freezing only at equal rates; scGPT pretraining overlap is very likely but unverified; null and cell-type corrections were chosen post hoc, so they are exploratory.

## 8. Status

`tmux attach -t scfm_round3`, progress in `logs/chain.status`. Nothing is running. Round 3 finished 2026-12-06.

## 9. What this project does not cover

Donor-level differential privacy (DP-LoRA), Olmo 3 7B or QLoRA, tissue other than blood except a coarse HFRA check, brain data, and spatial data.
