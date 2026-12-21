package tests

import llm "../src"
import "core:math"
import "core:testing"

DIM :: 8
BATCH :: 16
TEXT :: "first citizen:\nbefore we proceed any further, hear me speak.\nall:\nspeak, speak.\n"

all_zero :: proc(values: []f32) -> bool {
	for v in values {
		if v != 0 {
			return false
		}
	}
	return true
}

// small random weights -> nearly uniform probs -> loss close to ln(256)
@(test)
initial_loss_is_uniform :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	positions: [BATCH]int
	llm.random_positions(positions[:], len(tokens), &seed)
	m := llm.model_init(DIM, &seed)
	defer llm.model_destroy(&m)

	loss := llm.model_batch_loss(&m, tokens, positions[:])
	testing.expect(t, abs(loss - math.ln(f64(llm.VOCAB_SIZE))) < 0.2)
}

@(test)
zero_grad_clears_gradients :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	positions: [BATCH]int
	llm.random_positions(positions[:], len(tokens), &seed)
	m := llm.model_init(DIM, &seed)
	defer llm.model_destroy(&m)

	llm.model_forward_backward(&m, tokens, positions[:])
	testing.expect(t, !all_zero(m.d_bias))

	llm.model_zero_grad(&m)
	testing.expect(t, all_zero(m.d_embeddings))
	testing.expect(t, all_zero(m.d_weights))
	testing.expect(t, all_zero(m.d_bias))
}

// backprop must match the numeric derivative
@(test)
grad_check_passes :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	positions: [BATCH]int
	llm.random_positions(positions[:], len(tokens), &seed)
	m := llm.model_init(DIM, &seed)
	defer llm.model_destroy(&m)

	r := llm.model_grad_check(&m, tokens, positions[:], 50, &seed)
	testing.expectf(t, r.weights < 1e-2, "weights error %v", r.weights)
	testing.expectf(t, r.bias < 1e-2, "bias error %v", r.bias)
	testing.expectf(t, r.embeddings < 1e-2, "embeddings error %v", r.embeddings)
}

// a test that never fails is no test: a broken gradient must be detected
@(test)
grad_check_detects_bug :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	positions: [BATCH]int
	llm.random_positions(positions[:], len(tokens), &seed)
	m := llm.model_init(DIM, &seed)
	defer llm.model_destroy(&m)

	llm.model_forward_backward(&m, tokens, positions[:])

	target := tokens[positions[0] + 1]
	m.d_bias[target] *= 2

	err := llm.grad_check_one(&m, m.bias, m.d_bias, target, tokens, positions[:])
	testing.expectf(t, err > 0.1, "error %v", err)
}

// "abcabc..." is fully predictable, training must push the loss towards 0
@(test)
overfit_abc :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens: [256]int
	for i in 0 ..< len(tokens) {
		tokens[i] = 'a' + i % 3
	}
	m := llm.model_init(DIM, &seed)
	defer llm.model_destroy(&m)

	positions: [BATCH]int
	llm.random_positions(positions[:], len(tokens), &seed)
	before := llm.model_batch_loss(&m, tokens[:], positions[:])

	for _ in 0 ..< 300 {
		llm.random_positions(positions[:], len(tokens), &seed)
		llm.model_forward_backward(&m, tokens[:], positions[:])
		llm.model_step(&m, 0.5)
	}

	after := llm.model_eval(&m, tokens[:])
	testing.expectf(t, before > 5.0, "before %v", before)
	testing.expectf(t, after < 0.1, "after %v", after)
}

// eval over a range must equal the batch loss over the same positions
@(test)
eval_matches_batch_loss :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	m := llm.model_init(DIM, &seed)
	defer llm.model_destroy(&m)

	positions: [BATCH]int
	for i in 0 ..< BATCH {
		positions[i] = i
	}

	eval := llm.model_eval(&m, tokens[:BATCH + 1])
	batch := llm.model_batch_loss(&m, tokens, positions[:])
	testing.expectf(t, abs(eval - batch) < 1e-9, "eval %v, batch %v", eval, batch)
}
