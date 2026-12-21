package llm

import "core:math"
import "core:mem"

// stage 3: mlp language model (bengio et al. 2003)
//
// last n_ctx tokens -> look up their embeddings -> concatenate them to x
// -> h = tanh(x * w1 + b1) -> logits = h * w2 + b2 -> softmax -> probs
Mlp :: struct {
	n_ctx:        int, // context window: how many previous tokens the model sees
	dim:          int, // numbers per token embedding
	hidden:       int, // neurons in the hidden layer

	// params
	embeddings:   []f32, // VOCAB_SIZE * dim, one table shared by all window positions
	w1:           []f32, // (n_ctx * dim) * hidden, row k = input k, column j = neuron j
	b1:           []f32, // hidden
	w2:           []f32, // hidden * VOCAB_SIZE, row k = neuron k, column j = token j
	b2:           []f32, // VOCAB_SIZE

	// gradients, same shapes as the params
	d_embeddings: []f32,
	d_w1:         []f32,
	d_b1:         []f32,
	d_w2:         []f32,
	d_b2:         []f32,

	// values of the last forward pass, backward needs them
	x:            []f32, // n_ctx * dim, concatenated embeddings of the window
	h:            []f32, // hidden, output of tanh

	// scratch for backward
	dh:           []f32, // hidden, gradient of h
	dpre:         []f32, // hidden, gradient before tanh
	dx:           []f32, // n_ctx * dim, gradient of x
}

// free the result with mlp_destroy()
mlp_init :: proc(n_ctx, dim, hidden: int, seed: ^u32) -> Mlp {
	m: Mlp
	m.n_ctx = n_ctx
	m.dim = dim
	m.hidden = hidden
	n_in := n_ctx * dim

	// make() fills everything with 0
	m.embeddings = make([]f32, VOCAB_SIZE * dim)
	m.w1 = make([]f32, n_in * hidden)
	m.b1 = make([]f32, hidden)
	m.w2 = make([]f32, hidden * VOCAB_SIZE)
	m.b2 = make([]f32, VOCAB_SIZE)

	m.d_embeddings = make([]f32, VOCAB_SIZE * dim)
	m.d_w1 = make([]f32, n_in * hidden)
	m.d_b1 = make([]f32, hidden)
	m.d_w2 = make([]f32, hidden * VOCAB_SIZE)
	m.d_b2 = make([]f32, VOCAB_SIZE)

	m.x = make([]f32, n_in)
	m.h = make([]f32, hidden)
	m.dh = make([]f32, hidden)
	m.dpre = make([]f32, hidden)
	m.dx = make([]f32, n_in)

	for i in 0 ..< len(m.embeddings) {
		m.embeddings[i] = random_float(seed)
	}

	// every neuron sums up n_in products. with weights in [-1, 1] that sum
	// gets large, tanh would sit at -1 or 1 and pass almost no gradient.
	// scaling by 1 / sqrt(n_in) keeps the sum roughly within -1..1
	scale := 1 / math.sqrt(f32(n_in))
	for i in 0 ..< len(m.w1) {
		m.w1[i] = random_float(seed) * scale
	}

	// small output weights -> logits near 0 -> uniform start distribution
	for i in 0 ..< len(m.w2) {
		m.w2[i] = random_float(seed) * 0.1
	}
	return m
}

mlp_destroy :: proc(m: ^Mlp) {
	delete(m.embeddings)
	delete(m.w1)
	delete(m.b1)
	delete(m.w2)
	delete(m.b2)
	delete(m.d_embeddings)
	delete(m.d_w1)
	delete(m.d_b1)
	delete(m.d_w2)
	delete(m.d_b2)
	delete(m.x)
	delete(m.h)
	delete(m.dh)
	delete(m.dpre)
	delete(m.dx)
	m^ = {}
}

mlp_param_count :: proc(m: ^Mlp) -> int {
	return len(m.embeddings) + len(m.w1) + len(m.b1) + len(m.w2) + len(m.b2)
}

mlp_zero_grad :: proc(m: ^Mlp) {
	mem.zero_slice(m.d_embeddings)
	mem.zero_slice(m.d_w1)
	mem.zero_slice(m.d_b1)
	mem.zero_slice(m.d_w2)
	mem.zero_slice(m.d_b2)
}

// probabilities for the token that follows the window (len(window) = n_ctx,
// oldest token first). also stores x and h for mlp_backward
mlp_forward :: proc(m: ^Mlp, window: []int) -> [VOCAB_SIZE]f32 {
	d := m.dim

	// 1. look up the embeddings and put them one after another into x
	for i in 0 ..< m.n_ctx {
		token := window[i]
		copy(m.x[i * d:(i + 1) * d], m.embeddings[token * d:(token + 1) * d])
	}

	// 2. hidden layer: h = tanh(x * w1 + b1)
	// the loops run over k first and over j inside. that's the same sum as
	// "for every j, sum over k", but it walks through w1 row by row, in the
	// order the numbers lie in memory, which is a lot faster
	copy(m.h, m.b1)
	for k in 0 ..< len(m.x) {
		xk := m.x[k]
		row := m.w1[k * m.hidden:(k + 1) * m.hidden]
		for j in 0 ..< m.hidden {
			m.h[j] += xk * row[j]
		}
	}
	for j in 0 ..< m.hidden {
		m.h[j] = math.tanh(m.h[j])
	}

	// 3. output layer: logits = h * w2 + b2, same loop order
	logits: [VOCAB_SIZE]f32
	copy(logits[:], m.b2)
	for k in 0 ..< m.hidden {
		hk := m.h[k]
		row := m.w2[k * VOCAB_SIZE:(k + 1) * VOCAB_SIZE]
		for j in 0 ..< VOCAB_SIZE {
			logits[j] += hk * row[j]
		}
	}

	return softmax(logits)
}

// adds the gradients of one (window, target) example. must run right after
// mlp_forward for the same window, because it uses the stored x and h
mlp_backward :: proc(
	m: ^Mlp,
	window: []int,
	target: int,
	probs: [VOCAB_SIZE]f32,
	batch_size: int,
) {
	inv_b := 1 / f32(batch_size)

	// softmax + cross entropy: dlogits = (probs - one_hot(target)) / batch_size
	dlogits: [VOCAB_SIZE]f32
	for j in 0 ..< VOCAB_SIZE {
		dlogits[j] = probs[j] * inv_b
	}
	dlogits[target] -= inv_b

	// output layer, same rules as in stage 2:
	// d_b2 += dlogits, d_w2 += h^T * dlogits, dh = dlogits * w2^T
	for j in 0 ..< VOCAB_SIZE {
		m.d_b2[j] += dlogits[j]
	}
	for k in 0 ..< m.hidden {
		hk := m.h[k]
		row := m.w2[k * VOCAB_SIZE:(k + 1) * VOCAB_SIZE]
		d_row := m.d_w2[k * VOCAB_SIZE:(k + 1) * VOCAB_SIZE]
		acc: f32
		for j in 0 ..< VOCAB_SIZE {
			d_row[j] += hk * dlogits[j]
			acc += row[j] * dlogits[j]
		}
		m.dh[k] = acc
	}

	// tanh: the derivative of tanh(z) is 1 - tanh(z)^2, and h already holds
	// tanh(z). near -1 or 1 this is almost 0 and blocks the gradient
	for j in 0 ..< m.hidden {
		m.dpre[j] = m.dh[j] * (1 - m.h[j] * m.h[j])
	}

	// hidden layer, same rules again, with x as input and dpre as gradient:
	// d_b1 += dpre, d_w1 += x^T * dpre, dx = dpre * w1^T
	for j in 0 ..< m.hidden {
		m.d_b1[j] += m.dpre[j]
	}
	for k in 0 ..< len(m.x) {
		xk := m.x[k]
		row := m.w1[k * m.hidden:(k + 1) * m.hidden]
		d_row := m.d_w1[k * m.hidden:(k + 1) * m.hidden]
		acc: f32
		for j in 0 ..< m.hidden {
			d_row[j] += xk * m.dpre[j]
			acc += row[j] * m.dpre[j]
		}
		m.dx[k] = acc
	}

	// concatenation backwards: cut dx into n_ctx pieces of dim numbers, piece
	// i belongs to the token at window position i. += because the same token
	// can appear several times in the window and in the batch
	d := m.dim
	for i in 0 ..< m.n_ctx {
		token := window[i]
		d_emb := m.d_embeddings[token * d:(token + 1) * d]
		for k in 0 ..< d {
			d_emb[k] += m.dx[i * d + k]
		}
	}
}

// one step of gradient descent: every param moves against its gradient
mlp_step :: proc(m: ^Mlp, lr: f32) {
	sgd(m.embeddings, m.d_embeddings, lr)
	sgd(m.w1, m.d_w1, lr)
	sgd(m.b1, m.d_b1, lr)
	sgd(m.w2, m.d_w2, lr)
	sgd(m.b2, m.d_b2, lr)
}

sgd :: proc(params, grads: []f32, lr: f32) {
	for i in 0 ..< len(params) {
		params[i] -= lr * grads[i]
	}
}

// mean loss over the windows tokens[p:p + n_ctx] -> tokens[p + n_ctx]
mlp_batch_loss :: proc(m: ^Mlp, tokens: []int, positions: []int) -> f64 {
	sum: f64
	for p in positions {
		probs := mlp_forward(m, tokens[p:p + m.n_ctx])
		sum += -math.ln(f64(probs[tokens[p + m.n_ctx]]))
	}
	return sum / f64(len(positions))
}

// zero_grad + forward + backward for a whole batch, returns the mean loss
mlp_forward_backward :: proc(m: ^Mlp, tokens: []int, positions: []int) -> f64 {
	mlp_zero_grad(m)

	sum: f64
	for p in positions {
		window := tokens[p:p + m.n_ctx]
		target := tokens[p + m.n_ctx]
		probs := mlp_forward(m, window)
		sum += -math.ln(f64(probs[target]))
		mlp_backward(m, window, target, probs, len(positions))
	}
	return sum / f64(len(positions))
}

// mean loss over every window of tokens. the first n_ctx tokens are only
// used as context, they never are a target
mlp_eval :: proc(m: ^Mlp, tokens: []int) -> f64 {
	n := len(tokens) - m.n_ctx
	if n < 1 {
		return 0
	}
	sum: f64
	for p in 0 ..< n {
		probs := mlp_forward(m, tokens[p:p + m.n_ctx])
		sum += -math.ln(f64(probs[tokens[p + m.n_ctx]]))
	}
	return sum / f64(n)
}

// share of hidden values with |h| > 0.97 over the given windows. those
// neurons are saturated: tanh is flat there and lets almost no gradient through
mlp_saturation :: proc(m: ^Mlp, tokens: []int, positions: []int) -> f64 {
	saturated := 0
	for p in positions {
		mlp_forward(m, tokens[p:p + m.n_ctx])
		for v in m.h {
			if abs(v) > 0.97 {
				saturated += 1
			}
		}
	}
	return f64(saturated) / f64(len(positions) * m.hidden)
}

// full learning rate at first, a tenth of it after decay_at (share of all
// steps). big steps get close fast, small steps settle into the minimum
learning_rate :: proc(step, total_steps: int, base: f32, decay_at: f64) -> f32 {
	if f64(step) > f64(total_steps) * decay_at {
		return base * 0.1
	}
	return base
}
