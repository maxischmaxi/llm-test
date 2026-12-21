package llm

// xorshift32: tiny pseudo random generator. the same seed gives the same
// numbers, so every run is reproducible. the seed must not be 0
random_u32 :: proc(seed: ^u32) -> u32 {
	state := seed^
	state ~= state << 13
	state ~= state >> 17
	state ~= state << 5
	seed^ = state
	return state
}

// uniform in [-1, 1]
random_float :: proc(seed: ^u32) -> f32 {
	return f32(random_u32(seed)) / f32(max(u32)) * 2 - 1
}

// uniform in [0, 1), top 24 bits because f32 has 24 bits of precision
random_unit :: proc(seed: ^u32) -> f32 {
	return f32(random_u32(seed) >> 8) / 16777216.0
}

// uniform in [0, n)
random_index :: proc(seed: ^u32, n: int) -> int {
	return int(random_u32(seed)) % n
}
