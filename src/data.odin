package llm

// how training examples and contexts are cut out of the token stream

// random start positions p for training pairs (tokens[p], tokens[p + 1])
random_positions :: proc(positions: []int, n_tokens: int, seed: ^u32) {
	random_windows(positions, n_tokens, 1, seed)
}

// random start positions p for windows tokens[p:p + n_ctx] with the target
// tokens[p + n_ctx], so p + n_ctx must stay inside the data
random_windows :: proc(positions: []int, n_tokens, n_ctx: int, seed: ^u32) {
	for i in 0 ..< len(positions) {
		positions[i] = random_index(seed, n_tokens - n_ctx)
	}
}

// fills the window with the last len(window) bytes of the prompt. a shorter
// prompt is padded on the left with '\n', which starts most lines of the
// training text, so the padding looks like the start of a new line
context_from_prompt :: proc(window: []int, prompt: string) {
	n := len(window)
	for i in 0 ..< n {
		// aligned to the end: the last window slot gets the last prompt byte
		j := len(prompt) - n + i
		if j >= 0 {
			window[i] = char_to_token(prompt[j])
		} else {
			window[i] = char_to_token('\n')
		}
	}
}

// drops the oldest token and appends the new one at the end
push_token :: proc(window: []int, token: int) {
	// copy handles overlapping memory correctly
	copy(window, window[1:])
	window[len(window) - 1] = token
}
