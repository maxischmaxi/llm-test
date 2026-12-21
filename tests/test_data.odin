package tests

import llm "../src"
import "core:testing"

// every window plus its target must fit into the data
@(test)
windows_stay_in_bounds :: proc(t: ^testing.T) {
	seed: u32 = 42
	N_TOKENS :: 20
	N_CTX :: 8
	positions: [1000]int
	llm.random_windows(positions[:], N_TOKENS, N_CTX, &seed)

	last_seen := false
	for p in positions {
		testing.expectf(t, p >= 0 && p + N_CTX < N_TOKENS, "position %v", p)
		last_seen ||= p == N_TOKENS - N_CTX - 1
	}
	// the last valid window must be reachable too
	testing.expect(t, last_seen)
}

// a short prompt is padded with '\n' on the left
@(test)
context_pads_short_prompt :: proc(t: ^testing.T) {
	window: [5]int
	llm.context_from_prompt(window[:], "ab")
	testing.expect(t, window == {'\n', '\n', '\n', 'a', 'b'})
}

// a long prompt only keeps its last characters
@(test)
context_keeps_end_of_long_prompt :: proc(t: ^testing.T) {
	window: [3]int
	llm.context_from_prompt(window[:], "hello")
	testing.expect(t, window == {'l', 'l', 'o'})
}

@(test)
context_from_empty_prompt :: proc(t: ^testing.T) {
	window: [3]int
	llm.context_from_prompt(window[:], "")
	testing.expect(t, window == {'\n', '\n', '\n'})
}

// the oldest token drops out, the new one comes in at the end
@(test)
push_token_slides_window :: proc(t: ^testing.T) {
	window := [4]int{1, 2, 3, 4}
	llm.push_token(window[:], 5)
	testing.expect(t, window == {2, 3, 4, 5})
}
