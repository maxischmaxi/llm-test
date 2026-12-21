package tests

import llm "../src"
import "core:math"
import "core:testing"

near :: proc(a, b, tolerance: f32) -> bool {
	return abs(a - b) < tolerance
}

sum_of :: proc(probs: [llm.VOCAB_SIZE]f32) -> f64 {
	sum: f64
	for p in probs {
		sum += f64(p)
	}
	return sum
}

has_nan :: proc(probs: [llm.VOCAB_SIZE]f32) -> bool {
	for p in probs {
		if math.is_nan(p) {
			return true
		}
	}
	return false
}

// all logits equal -> uniform distribution
@(test)
softmax_uniform :: proc(t: ^testing.T) {
	logits: [llm.VOCAB_SIZE]f32
	probs := llm.softmax(logits)

	testing.expect(t, near(probs[0], 1.0 / llm.VOCAB_SIZE, 1e-6))
	testing.expect(t, near(probs[255], 1.0 / llm.VOCAB_SIZE, 1e-6))
	testing.expect(t, abs(sum_of(probs) - 1) < 1e-5)
}

// one clear favorite takes almost everything
@(test)
softmax_favorite :: proc(t: ^testing.T) {
	logits: [llm.VOCAB_SIZE]f32
	logits['A'] = 10
	probs := llm.softmax(logits)

	// e^10 / (e^10 + 255) = 0.98856
	testing.expect(t, near(probs['A'], 0.98856, 1e-4))
	testing.expect(t, probs['B'] < 1e-4)
	testing.expect(t, abs(sum_of(probs) - 1) < 1e-5)
}

// huge logits must not overflow to inf / nan thanks to "- max"
@(test)
softmax_large :: proc(t: ^testing.T) {
	logits: [llm.VOCAB_SIZE]f32
	logits['A'] = 1000
	logits['B'] = 1000
	probs := llm.softmax(logits)

	testing.expect(t, !has_nan(probs))
	testing.expect(t, near(probs['A'], 0.5, 1e-6))
	testing.expect(t, near(probs['B'], 0.5, 1e-6))
	testing.expect(t, probs['C'] == 0)
}

// all very negative: without "- max" every exp would be 0 and the sum would be 0
@(test)
softmax_negative :: proc(t: ^testing.T) {
	logits: [llm.VOCAB_SIZE]f32
	for j in 0 ..< llm.VOCAB_SIZE {
		logits[j] = -500
	}
	logits['\n'] = -499
	probs := llm.softmax(logits)

	testing.expect(t, !has_nan(probs))
	testing.expect(t, abs(sum_of(probs) - 1) < 1e-5)

	newline_is_max := true
	for j in 0 ..< llm.VOCAB_SIZE {
		if j != '\n' && probs[j] >= probs['\n'] {
			newline_is_max = false
		}
	}
	testing.expect(t, newline_is_max)
}
