package llm

import "core:fmt"
import "core:slice"

USAGE :: `usage: llm-test -s <seed> -d <dimension> -p <prompt> -i <input> [--stage <1|2|3>]
  -s, --seed       random seed, any number except 0
  -d, --dimension  numbers per token embedding, 16-64 recommended
  -p, --prompt     text the model continues, quote it if it has spaces
  -i, --input      training text file, or the training text itself
  --stage          only run this stage, default: all stages`

Args :: struct {
	seed:      u32,
	dimension: int,
	prompt:    string,
	input:     string,
	stage:     int, // 0 = all stages
}

// the strings point into args, nothing is copied
parse_args :: proc(args: []string) -> (out: Args, ok: bool) {
	seed_text := require_option(args, "--seed", "-s") or_return
	seed, seed_ok := parse_u32(seed_text)
	if !seed_ok || seed == 0 {
		fmt.eprintln("--seed must be a number between 1 and 4294967295")
		return out, false
	}

	dimension_text := require_option(args, "--dimension", "-d") or_return
	dimension, dimension_ok := parse_u32(dimension_text)
	if !dimension_ok || dimension == 0 {
		fmt.eprintln("--dimension must be a number above 0, 16-64 recommended")
		return out, false
	}

	stage_text, has_stage := find_option(args, "--stage") or_return
	if has_stage {
		stage, stage_ok := parse_u32(stage_text)
		if !stage_ok || stage < 1 || stage > 3 {
			fmt.eprintln("--stage must be 1, 2 or 3")
			return out, false
		}
		out.stage = int(stage)
	}

	out.seed = seed
	out.dimension = int(dimension)
	out.prompt = require_option(args, "--prompt", "-p") or_return
	out.input = require_option(args, "--input", "-i") or_return
	return out, true
}

// true if the stage should run
wants_stage :: proc(args: Args, stage: int) -> bool {
	return args.stage == 0 || args.stage == stage
}

// value after one of the names. found is false if the option is not given at
// all, ok is false if it is given without a value. exactly one value per
// option, multi-word text must be quoted by the caller
find_option :: proc(args: []string, names: ..string) -> (value: string, found: bool, ok: bool) {
	for arg, i in args {
		if !slice.contains(names, arg) {
			continue
		}
		if i + 1 >= len(args) {
			fmt.eprintf("missing value for %s\n", names[0])
			return "", true, false
		}
		return args[i + 1], true, true
	}
	return "", false, true
}

// like find_option, but a missing option is an error
require_option :: proc(args: []string, names: ..string) -> (value: string, ok: bool) {
	v, found := find_option(args, ..names) or_return
	if !found {
		fmt.eprintf("%s parameter is missing\n", names[0])
		return "", false
	}
	return v, true
}

// only digits, rejects empty text and values above max(u32)
parse_u32 :: proc(text: string) -> (value: u32, ok: bool) {
	if len(text) == 0 {
		return 0, false
	}
	result: u64
	for c in text {
		if c < '0' || c > '9' {
			return 0, false
		}
		result = result * 10 + u64(c - '0')
		if result > u64(max(u32)) {
			return 0, false
		}
	}
	return u32(result), true
}
