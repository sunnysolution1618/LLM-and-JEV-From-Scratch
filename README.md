# Day 1 · Follow one word through a full GPT block

How does the same word **love** lead to *you* in one sentence and *me* in another? Follow one row, from its starting numbers to its next-word probabilities. The [worked notebook](day1.ipynb) includes saved outputs, arithmetic to type yourself, and an answer key.

[Read the illustrated guide](slow-motion.pdf) · [Print the two-page worksheet](worksheet.pdf)

![GPT1 data flow from the two input words through attention, both residual additions, the MLP and final word scores](figures/transformer.png)

## Start here

Open **[day1.ipynb](day1.ipynb)**. Work through steps 1–3 first. Cover the answers and calculate the starting row for `love` with a pen. Check that you get `[1, 1, -1, -1]`. At this point it is the same in both sentences.

Next, work through steps 4–7 and find the first place where the two messages at `love` differ. The worksheet has space for your numbers. Use the same step numbers in the guide if you need help.

| Walkthrough | What to calculate | Original Day 1 code |
|---|---|---|
| 1 | IDs, inputs, shifted targets | Steps 1–5, corpus and batches |
| 2–3 | Word row + position, first LayerNorm | Step 7, `GPT1.forward` and `Block.ln1` |
| 4–7 | Q, K, V, two heads, causal mask, softmax, value mix | Step 6, `CausalSelfAttention` |
| 8–10 | Output projection, residuals, second LayerNorm, MLP, GELU | Steps 6–7, `Block.forward` |
| 11–12 | Final LayerNorm, shared word table, word probabilities | Steps 7 and 9 |
| 13–16 | Cross-entropy, gradients, AdamW, generation, save and reload | Steps 7–10 |
| 17 | Recorded six-block TinyStories check | Full Day 1 checkpoint |
| 18 | Optional comparison with the JEV answer menu | Day 10 readout |

## Run on a CPU

Download this folder together with `figures/`, [gpt.py](gpt.py) and [example.py](example.py). In an existing course environment, open the notebook in VS Code or Jupyter and select the course Python kernel. For a fresh environment, open a terminal in this folder and run the following with Python 3.10.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab day1.ipynb
```

On Windows, use `py -3.10 -m venv .venv` and activate with `.venv\Scripts\activate.bat` in Command Prompt. In Jupyter, select **Restart Kernel and Run All Cells**. The main notebook uses no downloaded corpus, external weights or GPU. Use the blank practice cells to type your working. For a headless check, use `python -m jupyter nbconvert --execute --to notebook day1.ipynb --output checked.ipynb`.

## What should happen?

| Prompt | Top answer before training | Probability |
|---|---|---:|
| i love | you | 84.21% |
| you love | me | 94.45% |

The code compares the expanded calculation against the attention module, the full block and all logits of `GPT1.forward`. It checks the loss and the gradients of the output scores. On the four training positions the mean loss goes from **0.227607** to about **0.02784** after 20 updates. Loading the temporary checkpoint and choosing the highest score twice gives `i love you` and `you love me`. Minor last-digit differences are fine.

## What changed from the original?

The four model classes come from `notebooks/d01_gpt_from_scratch.ipynb` in the full course. This exercise configures them with one complete block, two heads, four numbers per token and 16 MLP units. It uses two sentences, word IDs, explicit starting weights, double precision for the hand calculation, a fixed learning rate and greedy generation. The starting weights already favor the desired completions. The training result measures fitting these examples. It cannot establish general language ability.

**Optional full-size check.** The original 6-block, 8-head model uses 256 numbers per token and a 4,096-piece BPE vocabulary. Step 17 records a real run. If you have the original `gpt_d01.pt` and `tokenizer.json`, install `tokenizers==0.23.2` and run `python check_day1.py /path/to/runs/d01`. The script compares explicit attention with the original forward pass. In the original project it finds `runs/d01` automatically. The public package leaves out the checkpoint and corpus.

The optional JEV example illustrates the final choice among allowed answers using sample scores. It does not train a vision model.
