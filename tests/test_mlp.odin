package tests

import llm "../src"
import "core:math"
import "core:testing"

MLP_CTX :: 4
MLP_DIM :: 8
MLP_HIDDEN :: 32
MLP_BATCH :: 16

// after "xa" comes "b", after "ya" comes "c". a bigram only sees the "a" and
// can't know which one follows, a model with 2 or more characters of context can
CONTEXT_TEXT :: "xab yac "

repeat_text :: proc(text: string, n: int) -> []int {
	tokens := make([]int, len(text) * n)
	for i in 0 ..< len(tokens) {
		tokens[i] = llm.char_to_token(text[i % len(text)])
	}
	return tokens
}

// small output weights -> nearly uniform probs -> loss close to ln(256)
@(test)
mlp_initial_loss_is_uniform :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	m := llm.mlp_init(MLP_CTX, MLP_DIM, MLP_HIDDEN, &seed)
	defer llm.mlp_destroy(&m)
	positions: [MLP_BATCH]int
	llm.random_windows(positions[:], len(tokens), MLP_CTX, &seed)

	loss := llm.mlp_batch_loss(&m, tokens, positions[:])
	testing.expectf(t, abs(loss - math.ln(f64(llm.VOCAB_SIZE))) < 0.2, "loss %v", loss)
}

// the scaled init must keep tanh away from -1 and 1
@(test)
mlp_init_is_not_saturated :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	m := llm.mlp_init(MLP_CTX, MLP_DIM, MLP_HIDDEN, &seed)
	defer llm.mlp_destroy(&m)
	positions: [MLP_BATCH]int
	llm.random_windows(positions[:], len(tokens), MLP_CTX, &seed)

	saturation := llm.mlp_saturation(&m, tokens, positions[:])
	testing.expectf(t, saturation < 0.05, "saturation %v", saturation)
}

@(test)
mlp_zero_grad_clears_gradients :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	m := llm.mlp_init(MLP_CTX, MLP_DIM, MLP_HIDDEN, &seed)
	defer llm.mlp_destroy(&m)
	positions: [MLP_BATCH]int
	llm.random_windows(positions[:], len(tokens), MLP_CTX, &seed)

	llm.mlp_forward_backward(&m, tokens, positions[:])
	testing.expect(t, !all_zero(m.d_w1))
	testing.expect(t, !all_zero(m.d_b2))

	llm.mlp_zero_grad(&m)
	testing.expect(t, all_zero(m.d_embeddings))
	testing.expect(t, all_zero(m.d_w1))
	testing.expect(t, all_zero(m.d_b1))
	testing.expect(t, all_zero(m.d_w2))
	testing.expect(t, all_zero(m.d_b2))
}

// backprop through all layers must match the numeric derivative
@(test)
mlp_grad_check_passes :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	m := llm.mlp_init(MLP_CTX, MLP_DIM, MLP_HIDDEN, &seed)
	defer llm.mlp_destroy(&m)
	positions: [MLP_BATCH]int
	llm.random_windows(positions[:], len(tokens), MLP_CTX, &seed)

	r := llm.mlp_grad_check(&m, tokens, positions[:], 50, &seed)
	testing.expectf(t, r.embeddings < 1e-2, "embeddings error %v", r.embeddings)
	testing.expectf(t, r.w1 < 1e-2, "w1 error %v", r.w1)
	testing.expectf(t, r.b1 < 1e-2, "b1 error %v", r.b1)
	testing.expectf(t, r.w2 < 1e-2, "w2 error %v", r.w2)
	testing.expectf(t, r.b2 < 1e-2, "b2 error %v", r.b2)
}

// a gradient with the wrong sign in the hidden layer must be detected
@(test)
mlp_grad_check_detects_bug :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	m := llm.mlp_init(MLP_CTX, MLP_DIM, MLP_HIDDEN, &seed)
	defer llm.mlp_destroy(&m)
	positions: [MLP_BATCH]int
	llm.random_windows(positions[:], len(tokens), MLP_CTX, &seed)

	llm.mlp_forward_backward(&m, tokens, positions[:])

	// the largest gradient, so it is clearly above the noise floor
	idx := 0
	for g, i in m.d_b1 {
		if abs(g) > abs(m.d_b1[idx]) {
			idx = i
		}
	}
	m.d_b1[idx] = -m.d_b1[idx]

	err := llm.grad_check_one(&m, m.b1, m.d_b1, idx, tokens, positions[:])
	testing.expectf(t, err > 0.1, "error %v", err)
}

// x is the concatenation in window order, so "ab" and "ba" must differ
@(test)
mlp_window_order_matters :: proc(t: ^testing.T) {
	seed: u32 = 42
	m := llm.mlp_init(2, MLP_DIM, MLP_HIDDEN, &seed)
	defer llm.mlp_destroy(&m)

	ab := llm.mlp_forward(&m, {'a', 'b'})
	ba := llm.mlp_forward(&m, {'b', 'a'})

	diff: f32
	for j in 0 ..< llm.VOCAB_SIZE {
		diff += abs(ab[j] - ba[j])
	}
	testing.expectf(t, diff > 1e-4, "diff %v", diff)
}

// the mlp learns what a bigram can't: which letter follows "a" depends on
// the letter before it
@(test)
mlp_beats_bigram_with_context :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := repeat_text(CONTEXT_TEXT, 32)
	defer delete(tokens)

	counts := new(llm.Bigram_Table)
	defer free(counts)
	probs := new(llm.Bigram_Table)
	defer free(probs)
	llm.bigram_count(counts, tokens)
	llm.bigram_smooth(counts, 0.01)
	llm.bigram_normalize(probs, counts)
	bigram := llm.bigram_loss(probs, tokens)

	m := llm.mlp_init(2, MLP_DIM, MLP_HIDDEN, &seed)
	defer llm.mlp_destroy(&m)
	positions: [MLP_BATCH]int
	for _ in 0 ..< 1000 {
		llm.random_windows(positions[:], len(tokens), 2, &seed)
		llm.mlp_forward_backward(&m, tokens, positions[:])
		llm.mlp_step(&m, 0.5)
	}
	mlp := llm.mlp_eval(&m, tokens)

	// 2 of 8 targets are a coin flip for the bigram: at best 2/8 * ln(2)
	testing.expectf(t, bigram > 0.17, "bigram %v", bigram)
	testing.expectf(t, mlp < 0.05, "mlp %v", mlp)
}

// eval over a range must equal the batch loss over the same windows
@(test)
mlp_eval_matches_batch_loss :: proc(t: ^testing.T) {
	seed: u32 = 42
	tokens := llm.tokenize(TEXT)
	defer delete(tokens)
	m := llm.mlp_init(MLP_CTX, MLP_DIM, MLP_HIDDEN, &seed)
	defer llm.mlp_destroy(&m)

	positions: [MLP_BATCH]int
	for i in 0 ..< MLP_BATCH {
		positions[i] = i
	}

	eval := llm.mlp_eval(&m, tokens[:MLP_BATCH + MLP_CTX])
	batch := llm.mlp_batch_loss(&m, tokens, positions[:])
	testing.expectf(t, abs(eval - batch) < 1e-9, "eval %v, batch %v", eval, batch)
}

@(test)
learning_rate_decays_once :: proc(t: ^testing.T) {
	testing.expect(t, llm.learning_rate(1, 100, 0.5, 0.75) == 0.5)
	testing.expect(t, llm.learning_rate(75, 100, 0.5, 0.75) == 0.5)
	testing.expect(t, abs(llm.learning_rate(76, 100, 0.5, 0.75) - 0.05) < 1e-6)
	testing.expect(t, abs(llm.learning_rate(100, 100, 0.5, 0.75) - 0.05) < 1e-6)
}
