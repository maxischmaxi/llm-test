package llm

import "core:math"

// turns raw scores (logits) into probabilities: all positive, sum = 1
softmax :: proc(logits: [VOCAB_SIZE]f32) -> [VOCAB_SIZE]f32 {
	// subtracting the max changes nothing mathematically, but keeps exp()
	// from overflowing to inf for large logits
	max_logit := logits[0]
	for i in 1 ..< VOCAB_SIZE {
		max_logit = max(max_logit, logits[i])
	}

	probs: [VOCAB_SIZE]f32
	sum: f64
	for j in 0 ..< VOCAB_SIZE {
		probs[j] = math.exp(logits[j] - max_logit)
		sum += f64(probs[j])
	}
	for j in 0 ..< VOCAB_SIZE {
		probs[j] /= f32(sum)
	}
	return probs
}
