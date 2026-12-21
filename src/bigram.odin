package llm

import "core:fmt"
import "core:math"

// row a = current token, column b = next token
Bigram_Table :: [VOCAB_SIZE][VOCAB_SIZE]f32

// counts every pair (a, b) of neighbouring tokens
bigram_count :: proc(counts: ^Bigram_Table, tokens: []int) {
	for i in 0 ..< len(tokens) - 1 {
		a := tokens[i]
		b := tokens[i + 1]
		counts[a][b] += 1
	}
}

// adds alpha to every count, so no pair has probability 0 (-log(0) = inf)
bigram_smooth :: proc(counts: ^Bigram_Table, alpha: f32) {
	for a in 0 ..< VOCAB_SIZE {
		for b in 0 ..< VOCAB_SIZE {
			counts[a][b] += alpha
		}
	}
}

// divides every row by its sum, so each row becomes a probability distribution
bigram_normalize :: proc(probs: ^Bigram_Table, counts: ^Bigram_Table) {
	for a in 0 ..< VOCAB_SIZE {
		sum: f64
		for b in 0 ..< VOCAB_SIZE {
			sum += f64(counts[a][b])
		}
		for b in 0 ..< VOCAB_SIZE {
			probs[a][b] = f32(f64(counts[a][b]) / sum)
		}
	}
}

// every row must sum to 1
bigram_check :: proc(probs: ^Bigram_Table) -> bool {
	for a in 0 ..< VOCAB_SIZE {
		sum: f64
		for b in 0 ..< VOCAB_SIZE {
			sum += f64(probs[a][b])
		}
		if abs(sum - 1) > 1e-4 {
			fmt.eprintf("check failed, row %d sums to %f instead of 1.0\n", a, sum)
			return false
		}
	}
	return true
}

// mean of -log(p) over all pairs (tokens[i], tokens[i + 1])
bigram_loss :: proc(probs: ^Bigram_Table, tokens: []int) -> f64 {
	if len(tokens) < 2 {
		return 0
	}
	sum: f64
	for i in 0 ..< len(tokens) - 1 {
		p := probs[tokens[i]][tokens[i + 1]]
		sum += -math.ln(f64(p))
	}
	return sum / f64(len(tokens) - 1)
}

// draws the next token: add up the probabilities of the row until the
// running sum passes a random number in [0, 1)
sample_next :: proc(row: [VOCAB_SIZE]f32, seed: ^u32) -> int {
	r := random_unit(seed)
	cumulative: f32
	for b in 0 ..< VOCAB_SIZE {
		cumulative += row[b]
		if r < cumulative {
			return b
		}
	}
	// rounding can leave the total slightly below 1
	return VOCAB_SIZE - 1
}
