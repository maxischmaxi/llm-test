package llm

// byte-level vocabulary: every possible byte is a token, so any utf-8 text
// (all languages, emoji, ...) can be encoded without unknown characters
VOCAB_SIZE :: 256

// u8 is unsigned, so bytes >= 128 map to 128..255
char_to_token :: proc(c: u8) -> int {
	return int(c)
}

token_to_char :: proc(token: int) -> u8 {
	if token < 0 || token >= VOCAB_SIZE {
		return 0
	}
	return u8(token)
}

// one token per byte, free the result with delete()
tokenize :: proc(text: string) -> []int {
	tokens := make([]int, len(text))
	// text[i] is a byte, `for c in text` would decode utf-8 runes instead
	for i in 0 ..< len(text) {
		tokens[i] = char_to_token(text[i])
	}
	return tokens
}
