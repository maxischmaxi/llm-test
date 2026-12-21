package llm

import "core:math"
import "core:mem"

// bigram as a neural network:
// token -> embeddings[token] -> x * weights + bias -> softmax -> probs
Model :: struct {
	dim:          int,

	// params
	embeddings:   []f32, // VOCAB_SIZE * dim, row a = embedding of token a
	weights:      []f32, // dim * VOCAB_SIZE, row k = input k, column j = output j
	bias:         []f32, // VOCAB_SIZE

	// gradients, same shapes as the params
	d_embeddings: []f32,
	d_weights:    []f32,
	d_bias:       []f32,
}

// free the result with model_destroy()
model_init :: proc(dim: int, seed: ^u32) -> Model {
	m: Model
	m.dim = dim
	// make() fills everything with 0
	m.embeddings = make([]f32, VOCAB_SIZE * dim)
	m.weights = make([]f32, dim * VOCAB_SIZE)
	m.bias = make([]f32, VOCAB_SIZE)
	m.d_embeddings = make([]f32, VOCAB_SIZE * dim)
	m.d_weights = make([]f32, dim * VOCAB_SIZE)
	m.d_bias = make([]f32, VOCAB_SIZE)

	for i in 0 ..< len(m.embeddings) {
		m.embeddings[i] = random_float(seed)
	}
	// small weights -> logits near 0 -> uniform start distribution
	for i in 0 ..< len(m.weights) {
		m.weights[i] = random_float(seed) * 0.1
	}
	return m
}

model_destroy :: proc(m: ^Model) {
	delete(m.embeddings)
	delete(m.weights)
	delete(m.bias)
	delete(m.d_embeddings)
	delete(m.d_weights)
	delete(m.d_bias)
	m^ = {}
}

model_zero_grad :: proc(m: ^Model) {
	mem.zero_slice(m.d_embeddings)
	mem.zero_slice(m.d_weights)
	mem.zero_slice(m.d_bias)
}

// probabilities for the token that follows `token`
model_forward :: proc(m: ^Model, token: int) -> [VOCAB_SIZE]f32 {
	x := m.embeddings[token * m.dim:(token + 1) * m.dim]

	logits: [VOCAB_SIZE]f32
	for j in 0 ..< VOCAB_SIZE {
		z := m.bias[j]
		for k in 0 ..< m.dim {
			z += x[k] * m.weights[k * VOCAB_SIZE + j]
		}
		logits[j] = z
	}

	return softmax(logits)
}

// adds the gradients of one (token, target) pair, probs must come from
// model_forward for the same token
model_backward :: proc(m: ^Model, token, target: int, probs: [VOCAB_SIZE]f32, batch_size: int) {
	inv_b := 1 / f32(batch_size)

	// softmax + cross entropy: dlogits = probs - one_hot(target)
	dlogits: [VOCAB_SIZE]f32
	for j in 0 ..< VOCAB_SIZE {
		dlogits[j] = probs[j] * inv_b
	}
	dlogits[target] -= inv_b

	for j in 0 ..< VOCAB_SIZE {
		m.d_bias[j] += dlogits[j]
	}

	x := m.embeddings[token * m.dim:(token + 1) * m.dim]
	// dx is a view into d_embeddings, so the embedding gradient lands directly
	dx := m.d_embeddings[token * m.dim:(token + 1) * m.dim]

	for k in 0 ..< m.dim {
		acc: f32
		for j in 0 ..< VOCAB_SIZE {
			idx := k * VOCAB_SIZE + j
			m.d_weights[idx] += x[k] * dlogits[j]
			acc += m.weights[idx] * dlogits[j]
		}
		dx[k] += acc
	}
}

// one step of gradient descent: every param moves against its gradient
model_step :: proc(m: ^Model, lr: f32) {
	for i in 0 ..< len(m.embeddings) {
		m.embeddings[i] -= lr * m.d_embeddings[i]
	}
	for i in 0 ..< len(m.weights) {
		m.weights[i] -= lr * m.d_weights[i]
	}
	for i in 0 ..< len(m.bias) {
		m.bias[i] -= lr * m.d_bias[i]
	}
}

// mean loss over the pairs (tokens[p], tokens[p + 1]) for every p in positions
model_batch_loss :: proc(m: ^Model, tokens: []int, positions: []int) -> f64 {
	sum: f64
	for p in positions {
		probs := model_forward(m, tokens[p])
		sum += -math.ln(f64(probs[tokens[p + 1]]))
	}
	return sum / f64(len(positions))
}

// zero_grad + forward + backward for a whole batch, returns the mean loss
model_forward_backward :: proc(m: ^Model, tokens: []int, positions: []int) -> f64 {
	model_zero_grad(m)

	sum: f64
	for p in positions {
		a := tokens[p]
		y := tokens[p + 1]
		probs := model_forward(m, a)
		sum += -math.ln(f64(probs[y]))
		model_backward(m, a, y, probs, len(positions))
	}
	return sum / f64(len(positions))
}

// mean loss over all pairs (tokens[i], tokens[i + 1])
model_eval :: proc(m: ^Model, tokens: []int) -> f64 {
	if len(tokens) < 2 {
		return 0
	}
	sum: f64
	for i in 0 ..< len(tokens) - 1 {
		probs := model_forward(m, tokens[i])
		sum += -math.ln(f64(probs[tokens[i + 1]]))
	}
	return sum / f64(len(tokens) - 1)
}
