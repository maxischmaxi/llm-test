package llm

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"

// hyperparameters, override at compile time with -define:NAME=value

// stage 2
BATCH_SIZE :: #config(BATCH_SIZE, 128)
TRAIN_STEPS :: #config(TRAIN_STEPS, 10_000)
LEARNING_RATE :: #config(LEARNING_RATE, 0.5)

// stage 3
CONTEXT_SIZE :: #config(CONTEXT_SIZE, 8)
HIDDEN_SIZE :: #config(HIDDEN_SIZE, 128)
MLP_BATCH_SIZE :: #config(MLP_BATCH_SIZE, 64)
MLP_STEPS :: #config(MLP_STEPS, 20_000)
MLP_LEARNING_RATE :: #config(MLP_LEARNING_RATE, 0.3)
LR_DECAY_AT :: #config(LR_DECAY_AT, 0.75) // share of steps after which lr drops to a tenth
VAL_WINDOWS :: 4096 // val windows for the loss printed during training

LOG_EVERY :: 500
SAMPLE_LENGTH :: 500

main :: proc() {
	// reports memory that was allocated but never freed
	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	context.allocator = mem.tracking_allocator(&track)

	ok := run()

	for _, leak in track.allocation_map {
		fmt.eprintf("%v leaked %v bytes\n", leak.location, leak.size)
	}
	mem.tracking_allocator_destroy(&track)

	if !ok {
		os.exit(1)
	}
}

run :: proc() -> bool {
	args, args_ok := parse_args(os.args[1:])
	if !args_ok {
		fmt.eprintln(USAGE)
		return false
	}

	tokens, tokens_ok := load_tokens(args.input)
	if !tokens_ok {
		return false
	}
	defer delete(tokens)

	n_train := len(tokens) * 9 / 10
	if n_train < 2 {
		fmt.eprintln("input too short, need at least 2 training tokens")
		return false
	}
	// views into tokens, nothing is copied
	train := tokens[:n_train]
	val := tokens[n_train:]

	// the counting bigram is cheap and is the baseline the later stages
	// compare with, so it is always built
	counts := new(Bigram_Table)
	defer free(counts)
	bigram_count(counts, train)
	bigram_smooth(counts, 0.01)

	bigram := new(Bigram_Table)
	defer free(bigram)
	bigram_normalize(bigram, counts)
	if !bigram_check(bigram) {
		return false
	}

	// every stage starts with the same seed, so a stage gives the same
	// result no matter if the stages before it ran or not
	if wants_stage(args, 1) {
		run_stage1(bigram, train, val, args.seed)
	}
	if wants_stage(args, 2) {
		run_stage2(args, bigram, train, val) or_return
	}
	if wants_stage(args, 3) {
		run_stage3(args, bigram, train, val) or_return
	}
	return true
}

// --- stage 1: counting bigram -----------------------------------------------

run_stage1 :: proc(bigram: ^Bigram_Table, train, val: []int, seed: u32) {
	seed := seed

	fmt.println("=== stage 1: counting bigram ===")
	fmt.printf("train loss: %.4f\n", bigram_loss(bigram, train))
	fmt.printf("val loss:   %.4f\n", bigram_loss(bigram, val))

	sample: [SAMPLE_LENGTH]u8
	current := char_to_token('\n')
	for n in 0 ..< SAMPLE_LENGTH {
		next := sample_next(bigram[current], &seed)
		sample[n] = token_to_char(next)
		current = next
	}
	fmt.println(string(sample[:]))
}

// --- stage 2: bigram as neural network --------------------------------------

run_stage2 :: proc(args: Args, bigram: ^Bigram_Table, train, val: []int) -> bool {
	seed := args.seed

	fmt.println("\n=== stage 2: neural network bigram ===")

	model := model_init(args.dimension, &seed)
	defer model_destroy(&model)

	positions: [BATCH_SIZE]int
	random_positions(positions[:], len(train), &seed)
	fmt.printf(
		"initial loss: %.4f (expected ~%.4f)\n",
		model_batch_loss(&model, train, positions[:]),
		math.ln(f64(VOCAB_SIZE)),
	)

	// compare backprop with finite differences before training
	gc := model_grad_check(&model, train, positions[:], 20, &seed)
	fmt.printf(
		"grad check (max rel error, < 1e-2 is ok): weights %.2e  bias %.2e  embeddings %.2e\n",
		gc.weights,
		gc.bias,
		gc.embeddings,
	)
	if gc.weights > 1e-2 || gc.bias > 1e-2 || gc.embeddings > 1e-2 {
		fmt.eprintln("grad check failed, backward is wrong")
		return false
	}

	loss_sum: f64
	for step in 1 ..= TRAIN_STEPS {
		random_positions(positions[:], len(train), &seed)
		loss_sum += model_forward_backward(&model, train, positions[:])
		model_step(&model, LEARNING_RATE)

		// mean over the last LOG_EVERY batches, a single batch is too noisy
		if step % LOG_EVERY == 0 {
			// no width like %5d, odin pads numbers with zeros
			fmt.printf("step %d  loss %.4f\n", step, loss_sum / LOG_EVERY)
			loss_sum = 0
		}
	}

	// train loss only on the last part of the training data (same size as
	// val), a full pass over all training tokens would take too long
	train_tail := train[max(0, len(train) - len(val)):]
	fmt.println("          train    val")
	fmt.printf(
		"bigram    %.4f   %.4f\n",
		bigram_loss(bigram, train_tail),
		bigram_loss(bigram, val),
	)
	fmt.printf("network   %.4f   %.4f\n", model_eval(&model, train_tail), model_eval(&model, val))

	// continue the prompt, a bigram only looks at the last character
	current := char_to_token('\n')
	if len(args.prompt) > 0 {
		current = char_to_token(args.prompt[len(args.prompt) - 1])
	}
	sample: [SAMPLE_LENGTH]u8
	for n in 0 ..< SAMPLE_LENGTH {
		next := sample_next(model_forward(&model, current), &seed)
		sample[n] = token_to_char(next)
		current = next
	}
	fmt.printf("%s%s\n", args.prompt, string(sample[:]))
	return true
}

// --- stage 3: mlp with a context window -------------------------------------

run_stage3 :: proc(args: Args, bigram: ^Bigram_Table, train, val: []int) -> bool {
	seed := args.seed

	fmt.println("\n=== stage 3: mlp with context window ===")
	if len(train) <= CONTEXT_SIZE || len(val) <= CONTEXT_SIZE {
		fmt.eprintf(
			"input too short: train has %d and val %d tokens, both need more than CONTEXT_SIZE (%d)\n",
			len(train),
			len(val),
			CONTEXT_SIZE,
		)
		return false
	}

	m := mlp_init(CONTEXT_SIZE, args.dimension, HIDDEN_SIZE, &seed)
	defer mlp_destroy(&m)
	fmt.printf(
		"context %d  dimension %d  hidden %d  params %d\n",
		m.n_ctx,
		m.dim,
		m.hidden,
		mlp_param_count(&m),
	)

	positions: [MLP_BATCH_SIZE]int
	random_windows(positions[:], len(train), CONTEXT_SIZE, &seed)
	fmt.printf(
		"initial loss: %.4f (expected ~%.4f)\n",
		mlp_batch_loss(&m, train, positions[:]),
		math.ln(f64(VOCAB_SIZE)),
	)

	// too many neurons at -1 or 1 means the init is too large
	fmt.printf(
		"saturated neurons (|h| > 0.97, should be < 5%%): %.1f%%\n",
		100 * mlp_saturation(&m, train, positions[:]),
	)

	gc := mlp_grad_check(&m, train, positions[:], 20, &seed)
	fmt.printf(
		"grad check (max rel error, < 1e-2 is ok): emb %.2e  w1 %.2e  b1 %.2e  w2 %.2e  b2 %.2e\n",
		gc.embeddings,
		gc.w1,
		gc.b1,
		gc.w2,
		gc.b2,
	)
	if mlp_grad_check_max(gc) > 1e-2 {
		fmt.eprintln("grad check failed, backward is wrong")
		return false
	}

	// fixed val windows, so the val loss during training is comparable
	// between log lines
	val_positions := make([]int, VAL_WINDOWS)
	defer delete(val_positions)
	random_windows(val_positions, len(val), CONTEXT_SIZE, &seed)

	loss_sum: f64
	for step in 1 ..= MLP_STEPS {
		lr := learning_rate(step, MLP_STEPS, MLP_LEARNING_RATE, LR_DECAY_AT)
		random_windows(positions[:], len(train), CONTEXT_SIZE, &seed)
		loss_sum += mlp_forward_backward(&m, train, positions[:])
		mlp_step(&m, lr)

		// train: mean over the last LOG_EVERY batches. val: always the same
		// windows. train falling while val rises means overfitting
		if step % LOG_EVERY == 0 {
			fmt.printf(
				"step %d  lr %.3f  train %.4f  val %.4f\n",
				step,
				lr,
				loss_sum / LOG_EVERY,
				mlp_batch_loss(&m, val, val_positions),
			)
			loss_sum = 0
		}
	}

	fmt.printf(
		"saturated neurons after training: %.1f%% (higher is normal, only the init must be low)\n",
		100 * mlp_saturation(&m, train, positions[:]),
	)

	train_tail := train[max(0, len(train) - len(val)):]
	fmt.println("          train    val")
	fmt.printf(
		"bigram    %.4f   %.4f\n",
		bigram_loss(bigram, train_tail),
		bigram_loss(bigram, val),
	)
	fmt.printf("mlp       %.4f   %.4f\n", mlp_eval(&m, train_tail), mlp_eval(&m, val))

	// continue the prompt: the window holds the last CONTEXT_SIZE characters
	// and slides one step further with every new character
	window: [CONTEXT_SIZE]int
	context_from_prompt(window[:], args.prompt)
	sample: [SAMPLE_LENGTH]u8
	for n in 0 ..< SAMPLE_LENGTH {
		next := sample_next(mlp_forward(&m, window[:]), &seed)
		sample[n] = token_to_char(next)
		push_token(window[:], next)
	}
	fmt.printf("%s%s\n", args.prompt, string(sample[:]))
	return true
}

