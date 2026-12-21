package llm

import "core:fmt"
import "core:os"
import "core:strings"

// --input is either a path to a text file or the training text itself.
// free the result with delete()
load_tokens :: proc(input: string) -> (tokens: []int, ok: bool) {
	if !looks_like_path(input) {
		return tokenize(input), true
	}
	if !os.is_file(input) {
		fmt.eprintf("cannot find input: %s\n", input)
		return nil, false
	}

	data, err := os.read_entire_file(input, context.allocator)
	if err != nil {
		fmt.eprintf("failed to read input %s: %v\n", input, err)
		return nil, false
	}
	defer delete(data)

	return tokenize(string(data)), true
}

// a path has no whitespace and contains a '/' or ends with an extension like
// ".txt". so "input.txt" and "data/x" are paths, "hello world" is text
looks_like_path :: proc(text: string) -> bool {
	for c in text {
		if strings.is_space(c) {
			return false
		}
	}
	if strings.contains_rune(text, '/') {
		return true
	}

	dot := strings.last_index_byte(text, '.')
	if dot < 0 || dot == len(text) - 1 {
		return false
	}
	for c in text[dot + 1:] {
		is_digit := c >= '0' && c <= '9'
		is_letter := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
		if !is_digit && !is_letter {
			return false
		}
	}
	return true
}
