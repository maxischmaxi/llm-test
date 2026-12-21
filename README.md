# llm-test

A tiny language model built from scratch in [Odin](https://odin-lang.org), one
step at a time, to learn how LLMs work. No libraries, no autograd: every
forward and backward pass is written by hand.

## Roadmap

| Stage | What                                               | Status |
| ----- | -------------------------------------------------- | ------ |
| 0     | rng, byte vocabulary, flat arrays                  | done   |
| 1     | bigram by counting                                 | done   |
| 2     | bigram as a neural network, gradient check, sgd    | done   |
| 3     | mlp with a context window                          | done   |
| 4     | single attention head                              |        |
| 5     | mini transformer, adam                             |        |
| 6     | save weights, performance, bpe                     |        |

## Quick start

Training text: any plain text file, e.g. tiny shakespeare as `input.txt`.

```sh
make run BUILD=release ARGS='-s 42 -d 32 -p "ROMEO:" -i input.txt'
```

| Option            | Meaning                                              |
| ----------------- | ---------------------------------------------------- |
| `-s, --seed`      | random seed, any number except 0                     |
| `-d, --dimension` | numbers per token embedding, 16-64 recommended       |
| `-p, --prompt`    | text the model continues, quote it if it has spaces  |
| `-i, --input`     | training text file, or the training text itself      |
| `--stage`         | only run stage 1, 2 or 3, default: all stages        |

Use the release build for training, the debug build runs with the address
sanitizer and is about 20 times slower. A full run takes about two minutes,
most of it is stage 3. Every stage starts with the same seed, so
`--stage 3` gives the same result as stage 3 in a full run.

Results with the command above (tiny shakespeare, 90/10 split):

|                   | train  | val    |
| ----------------- | ------ | ------ |
| counting bigram   | 2.4688 | 2.4876 |
| network bigram    | 2.4965 | 2.5056 |
| mlp, 8 characters | 1.6680 | 1.8245 |

## Targets

| Target         | What it does                                           |
| -------------- | ------------------------------------------------------ |
| `make`         | debug build -> `build/debug/llm-test`                  |
| `make release` | optimized build -> `build/release/llm-test`            |
| `make run`     | build and run, arguments via `ARGS='...'`              |
| `make test`    | run all tests in `tests/`                              |
| `make check`   | type check with all strict flags, no binary            |
| `make format`  | format everything with odinfmt (`odinfmt.json`)        |
| `make clean`   | remove `build/`                                        |

| Variable   | Default        | Description                                           |
| ---------- | -------------- | ----------------------------------------------------- |
| `BUILD`    | `debug`        | `debug` or `release`                                  |
| `ODIN`     | `odin`         | path to the compiler                                  |
| `SANITIZE` | `1`            | `0` disables the address sanitizer in debug builds    |
| `DEFINES`  |                | compile time overrides, see below                     |
| `ARGS`     |                | arguments for `make run`                              |

Hyperparameters are `#config` constants in `src/main.odin` and can be changed
without editing code:

```sh
make run BUILD=release DEFINES="-define:TRAIN_STEPS=2000 -define:LEARNING_RATE=1.0" ARGS='...'
```

| Constant            | Default | Stage | Meaning                                       |
| ------------------- | ------- | ----- | --------------------------------------------- |
| `BATCH_SIZE`        | 128     | 2     | examples per training step                    |
| `TRAIN_STEPS`       | 10000   | 2     | training steps                                |
| `LEARNING_RATE`     | 0.5     | 2     | step size of gradient descent                 |
| `CONTEXT_SIZE`      | 8       | 3     | characters the mlp sees before the prediction |
| `HIDDEN_SIZE`       | 128     | 3     | neurons in the hidden layer                   |
| `MLP_BATCH_SIZE`    | 64      | 3     | examples per training step                    |
| `MLP_STEPS`         | 20000   | 3     | training steps                                |
| `MLP_LEARNING_RATE` | 0.3     | 3     | step size at the start                        |
| `LR_DECAY_AT`       | 0.75    | 3     | share of steps after which lr drops to 1/10   |

## Layout

```
src/
  main.odin        program flow and hyperparameters, one procedure per stage
  args.odin        command line options
  data.odin        random training windows, prompt -> context window
  input.odin       --input as file path or literal text
  vocabulary.odin  byte level tokenizer, VOCAB_SIZE = 256
  random.odin      xorshift32 rng
  softmax.odin     logits -> probabilities
  bigram.odin      stage 1: count, smooth, normalize, loss, sampling
  model.odin       stage 2: embeddings -> linear -> softmax, forward/backward/step
  mlp.odin         stage 3: context window -> embeddings -> tanh layer -> softmax
  gradcheck.odin   compares backprop with finite differences, for both models
tests/
  test_softmax.odin
  test_model.odin  stage 2: initial loss, grad check, overfit, eval
  test_mlp.odin    stage 3: init, saturation, grad check, context beats bigram
  test_data.odin   window bounds, prompt padding, sliding window
```

## Editor

`ols.json` and `odinfmt.json` configure [ols](https://github.com/DanielGavin/ols),
the odin language server, with the same strict checks as the build.
