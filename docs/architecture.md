# How the 512-byte state works

[English overview](../README.en.md) · [中文说明](../README.md) · [Model source](../tranquillitatis/model.py)

## Data path

A chunk of integer IDs has shape **B × T**. The model returns vocabulary scores **B × T × 8192** and the next state **B × 128**. Setting `last_only=True` projects only the last position. Every input token still updates the recurrent state.

| Execution order | Checkpoint layer | FP32 state slice | ReLU² hidden width |
|---|---:|---:|---:|
| 1 | 0 | 0–31 | 409 |
| 2 | 2 | 32–63 | 408 |
| 3 | 1 | 64–127 | 409 |

A state's columns belong to its checkpoint and this layout. A second stream starts from its own zero state. Batch rows never share a recurrent update. The padding ID is 0. It keeps the previous state and should be excluded from objectives.

## Recurrence

For a block with C channels, LayerNorm followed by a linear projection gives a 128-dimensional content vector and C logits each for retention and reading. Apply tanh to the content, split it into 128/C groups, sum over groups and divide by the square root of their count. Denote this write vector by w. The recurrence is

$$
a_t = \sigma(d_t),\qquad
s_t = a_t \odot s_{t-1} + (1-a_t)\odot w_t .
$$

The output uses the **previous** state, normalized by root mean square and multiplied by the sigmoid read gate. A linear map adds that signal to the residual stream. A pre-normalized feed-forward block with a squared ReLU then adds a second residual. The last executed block normalizes the read state in four bands of 16. It adds 1.8 to the retention logits, adds 3.25 times a token cue to the write and adds 4.25 times the gated read directly to the first 64 residual channels.

The initial embedding includes half the change in the first 64 coordinates of the corresponding output row relative to its frozen initialization. That initialization slice travels with the checkpoint as **anchor**. The last block's cue uses the RMS-normalized current output slice. For token prior p, its multiplier is

$$
2\sigma\left(2 - \left[p-0.2\max(p-1.5,0)\right]\right).
$$

The output has a direct linear map plus a rank-four SiLU branch. Their input is 2.2 times the RMS-normalized final residual. A shared vocabulary prior is added to the scores. The prior is fixed at inference. In training it is refreshed after each step from cumulative target counts.

## Prefix scan and verification

Two consecutive diagonal affine maps compose as

$$
(a_2,b_2)\circ(a_1,b_1)=(a_2\odot a_1, b_2+a_2\odot b_1).
$$

The reference doubles its span at each scan round. With fixed width, this implementation takes O(T log T) work per chunk. The serial path takes O(T) work. The scan uses temporary per-position arrays. A fixed chunk size bounds the inference workspace as the total prefix grows. Only the state travels to the next chunk.

The tests exercise independent numerical properties. Reusing the exact carry and operation order should give identical results on the same CPU runtime. Regrouping arithmetic through different chunk boundaries can introduce roundoff, so the serial/scan and chunk comparisons use tolerances. The 512-byte count is for one FP32 carry. The tokenizer, parameters, anchor, prior, token buffers, output scores and framework memory are shared or temporary resources outside that count.

## Limits

Identical continuation after restoring a state establishes the interface contract. It says nothing about how much of a prefix can be reconstructed, whether a historical fact can be answered correctly, or whether an arbitrary prompt can be compressed losslessly. In training, computation graphs can retain history even when the current forward state is small. Detach the carry at truncation boundaries when using truncated backpropagation.
