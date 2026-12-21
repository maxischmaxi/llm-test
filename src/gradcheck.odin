package llm

// largest relative error per parameter group
Grad_Check_Result :: struct {
	weights:    f64,
	bias:       f64,
	embeddings: f64,
}

Mlp_Grad_Check_Result :: struct {
	embeddings: f64,
	w1:         f64,
	b1:         f64,
	w2:         f64,
	b2:         f64,
}

// a proc group picks the right procedure by the argument types, so
// grad_check_one below works for every model that is listed here
batch_loss :: proc {
	model_batch_loss,
	mlp_batch_loss,
}

// compares one analytic gradient grad[idx] with the numeric derivative
// (loss(p + eps) - loss(p - eps)) / (2 * eps), returns the relative error.
// param is a view into the model, so changing it changes the model.
// $M makes the procedure generic: m can point to a Model or an Mlp
grad_check_one :: proc(m: ^$M, param, grad: []f32, idx: int, tokens, positions: []int) -> f64 {
	// f32 only has ~7 digits, a smaller eps drowns in rounding noise
	EPS :: f32(1e-2)
	old := param[idx]

	param[idx] = old + EPS
	loss_plus := batch_loss(m, tokens, positions)

	param[idx] = old - EPS
	loss_minus := batch_loss(m, tokens, positions)

	param[idx] = old

	numeric := (loss_plus - loss_minus) / (2 * f64(EPS))
	analytic := f64(grad[idx])

	// rounding makes the numeric value off by up to ~1e-6, so tiny gradients
	// (~1e-6) can't be compared relatively. the floor turns the check into an
	// absolute one for them
	denom := max(abs(numeric) + abs(analytic), 1e-3)
	return abs(numeric - analytic) / denom
}

// runs forward + backward on the given batch, then checks n_samples random
// entries of every parameter group
model_grad_check :: proc(
	m: ^Model,
	tokens, positions: []int,
	n_samples: int,
	seed: ^u32,
) -> Grad_Check_Result {
	r: Grad_Check_Result

	model_forward_backward(m, tokens, positions)

	for _ in 0 ..< n_samples {
		i_w := random_index(seed, len(m.weights))
		i_b := random_index(seed, VOCAB_SIZE)

		// embedding rows of tokens outside the batch have a zero gradient,
		// so pick a row that is used in the batch
		pos := positions[random_index(seed, len(positions))]
		i_e := tokens[pos] * m.dim + random_index(seed, m.dim)

		r.weights = max(
			r.weights,
			grad_check_one(m, m.weights, m.d_weights, i_w, tokens, positions),
		)
		r.bias = max(r.bias, grad_check_one(m, m.bias, m.d_bias, i_b, tokens, positions))
		r.embeddings = max(
			r.embeddings,
			grad_check_one(m, m.embeddings, m.d_embeddings, i_e, tokens, positions),
		)
	}
	return r
}

// same for the mlp, with its five parameter groups
mlp_grad_check :: proc(
	m: ^Mlp,
	tokens, positions: []int,
	n_samples: int,
	seed: ^u32,
) -> Mlp_Grad_Check_Result {
	r: Mlp_Grad_Check_Result

	mlp_forward_backward(m, tokens, positions)

	for _ in 0 ..< n_samples {
		// a token from some window of the batch, so its embedding row is used
		pos := positions[random_index(seed, len(positions))]
		token := tokens[pos + random_index(seed, m.n_ctx)]
		i_e := token * m.dim + random_index(seed, m.dim)

		i_w1 := random_index(seed, len(m.w1))
		i_b1 := random_index(seed, len(m.b1))
		i_w2 := random_index(seed, len(m.w2))
		i_b2 := random_index(seed, len(m.b2))

		r.embeddings = max(
			r.embeddings,
			grad_check_one(m, m.embeddings, m.d_embeddings, i_e, tokens, positions),
		)
		r.w1 = max(r.w1, grad_check_one(m, m.w1, m.d_w1, i_w1, tokens, positions))
		r.b1 = max(r.b1, grad_check_one(m, m.b1, m.d_b1, i_b1, tokens, positions))
		r.w2 = max(r.w2, grad_check_one(m, m.w2, m.d_w2, i_w2, tokens, positions))
		r.b2 = max(r.b2, grad_check_one(m, m.b2, m.d_b2, i_b2, tokens, positions))
	}
	return r
}

mlp_grad_check_max :: proc(r: Mlp_Grad_Check_Result) -> f64 {
	return max(r.embeddings, r.w1, r.b1, r.w2, r.b2)
}
