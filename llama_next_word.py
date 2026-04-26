#!/usr/bin/env python3
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


LLAMA_CPP_URL = "http://192.168.0.25:8080"
PROMPT = "грязь стекает "

TOP_WORDS = 200
N_PROBS = 2048
DIVERSE_N_PROBS = 4096
TEMPERATURE = -1.0
TIMEOUT_SECONDS = 60
ADD_TRAILING_SPACE = False
JSON_INDENT = 2
DEBUG =True

MAX_SUBTOKENS = 12
MAX_EXPANDED_STATES = 4096
BATCH_SIZE = 8
BEAM_WIDTH = 512
PREFIX_GROUP_WIDTH = 2
PREFIX_GROUPS_KEEP = 256
PREFIX_GROUP_STATES_KEEP = 4

# Эти префиксы не выкидываются только потому, что "ёлочка" намного вероятнее.
DIVERSE_PREFIXES = ("ё", "Ё")
DIVERSE_PREFIX_KEEP = 160

MIN_WORD_PROB = 1e-10
MIN_RELATIVE_WORD_PROB = 1e-10
ALLOW_HYPHENATED_WORDS = False
PREFIX_GARBAGE_PROB_RATIO = 100.0
MIN_WORD_LENGTH = 3

# True печатает быстрый next-token результат. False достраивает первое слово.
TOKEN_MODE = False


RUSSIAN_LETTER_RE = re.compile(r"[\u0410-\u042f\u0430-\u044f\u0401\u0451]")
RUSSIAN_WORD_RE = re.compile(r"^[\u0410-\u042f\u0430-\u044f\u0401\u0451]+(?:-[\u0410-\u042f\u0430-\u044f\u0401\u0451]+)*$")
WORD_BOUNDARY_RE = re.compile(r"[\s.,!?;:)\]\}\"'\u00bb\u2026]")
RUSSIAN_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")


@dataclass(frozen=True)
class State:
    suffix_ids: tuple[int, ...]
    suffix_bytes: bytes
    prob: float
    depth: int


def post_json(base_url, path, payload, timeout):
    url = base_url.rstrip("/") + path
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    return json.loads(body)


def value_to_prob(item):
    if "prob" in item:
        return float(item["prob"])
    if "logprob" in item:
        return math.exp(float(item["logprob"]))
    raise KeyError(f"No probability field in item: {item!r}")


def token_text(item):
    for key in ("token", "tok_str", "content"):
        value = item.get(key)
        if isinstance(value, str):
            return value
    return ""


def token_id(item):
    value = item.get("id")
    if isinstance(value, int):
        return value
    return None


def token_bytes(item):
    value = item.get("bytes")
    if isinstance(value, list):
        return bytes(int(byte) & 0xFF for byte in value)

    text = token_text(item).replace("\u2581", " ").replace("\u0120", " ")
    return text.encode("utf-8", errors="replace")


def top_candidates_from_completion(response):
    probabilities = response.get("completion_probabilities") or []
    if not probabilities:
        return []

    first = probabilities[0]
    if not isinstance(first, dict):
        return []

    if "top_logprobs" in first or "top_probs" in first:
        return first.get("top_logprobs") or first.get("top_probs") or []

    probs = first.get("probs")
    if not isinstance(probs, list) or not probs:
        return []

    first_prob = probs[0]
    if "top_logprobs" in first_prob or "top_probs" in first_prob:
        return first_prob.get("top_logprobs") or first_prob.get("top_probs") or []

    return probs


def prompt_with_suffix(prompt, suffix_ids):
    if not suffix_ids:
        return prompt
    return [prompt, *suffix_ids]


def completion_candidates_batch(prompt, states, base_url, n_probs, temperature, timeout):
    prompt_specs = [prompt_with_suffix(prompt, state.suffix_ids) for state in states]
    request_prompt = prompt_specs[0] if len(prompt_specs) == 1 else prompt_specs
    request_n_probs = DIVERSE_N_PROBS if any(is_diverse_state(state) for state in states) else n_probs
    payload = {
        "prompt": request_prompt,
        "n_predict": 1,
        "n_probs": request_n_probs,
        "stream": False,
        "temperature": temperature,
        "top_p": 1.0,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "cache_prompt": True,
    }

    response = post_json(base_url, "/completion", payload, timeout)
    responses = response if isinstance(response, list) else [response]
    return [top_candidates_from_completion(item) for item in responses]


def is_word_char(char):
    return bool(RUSSIAN_LETTER_RE.match(char)) or char == "-"


def generated_text(raw_bytes):
    return raw_bytes.decode("utf-8", errors="ignore")


def first_word_prefix(text):
    start = None
    for index, char in enumerate(text):
        if RUSSIAN_LETTER_RE.match(char):
            start = index
            break

    if start is None:
        return None, None

    end = start
    while end < len(text) and is_word_char(text[end]):
        end += 1

    word = text[start:end]
    if not word:
        return None, None

    return word, end


def first_complete_word(text):
    word, end = first_word_prefix(text)
    if not word or end is None:
        return None
    if end >= len(text):
        return None
    if is_word_char(text[end]):
        return None
    if text[end].isalpha():
        return None
    if not WORD_BOUNDARY_RE.fullmatch(text[end]):
        return None
    return word


def clean_token_to_word(token):
    word, _ = first_word_prefix(token.replace("\u2581", " ").replace("\u0120", " "))
    return word


def word_prefix_for_state(state):
    word, _ = first_word_prefix(generated_text(state.suffix_bytes))
    return word or ""


def state_prefix_group(state):
    prefix = word_prefix_for_state(state).lower()
    if not prefix:
        return ""
    return prefix[:PREFIX_GROUP_WIDTH]


def is_diverse_state(state):
    prefix = word_prefix_for_state(state)
    return any(prefix.startswith(item) for item in DIVERSE_PREFIXES)


def allow_capitalized_after_prompt(prompt):
    return prompt.rstrip().endswith((".", ","))


def starts_with_uppercase(word):
    return bool(word) and word[0].isupper()


def is_clean_word(word, allow_capitalized=True):
    if len(word) < MIN_WORD_LENGTH:
        return False
    if not any(char in RUSSIAN_VOWELS for char in word):
        return False
    if starts_with_uppercase(word) and not allow_capitalized:
        return False
    if not ALLOW_HYPHENATED_WORDS and "-" in word:
        return False
    if not RUSSIAN_WORD_RE.fullmatch(word):
        return False
    if word != word.lower() and word != word.capitalize() and word != word.upper():
        return False
    return True


def remove_low_probability_words(result):
    if not result:
        return result

    max_prob = max(result.values())
    min_prob = max(MIN_WORD_PROB, max_prob * MIN_RELATIVE_WORD_PROB)
    return {
        word: prob
        for word, prob in result.items()
        if prob >= min_prob
    }


def remove_probable_prefix_garbage(result):
    words_by_prob = sorted(result.items(), key=lambda pair: pair[1], reverse=True)
    accepted = {}

    for word, prob in words_by_prob:
        word_lower = word.lower()
        has_stronger_prefix = False

        for accepted_word, accepted_prob in accepted.items():
            accepted_lower = accepted_word.lower()
            if min(len(accepted_lower), len(word_lower)) < 3:
                continue
            if not (
                word_lower.startswith(accepted_lower)
                or accepted_lower.startswith(word_lower)
            ):
                continue
            if len(word_lower) == len(accepted_lower):
                continue
            if accepted_prob >= prob * PREFIX_GARBAGE_PROB_RATIO:
                has_stronger_prefix = True
                break

        if not has_stronger_prefix:
            accepted[word] = prob

    return accepted


def debug_print_found(word, prob, result, printed_words, allow_capitalized):
    if (
        not DEBUG
        or word in printed_words
        or not is_clean_word(word, allow_capitalized)
    ):
        return

    printed_words.add(word)
    total_prob = result[word] + prob
    print(
        f"[debug] found {word!r}: +{prob:.12g}, total={total_prob:.12g}",
        file=sys.stderr,
        flush=True,
    )


def add_unique_state(selected, state, seen_texts):
    text = generated_text(state.suffix_bytes)
    if text in seen_texts:
        return
    seen_texts.add(text)
    selected.append(state)


def prune_states(states):
    states = sorted(states, key=lambda state: state.prob, reverse=True)
    selected = []
    seen_texts = set()

    for state in states[:BEAM_WIDTH]:
        add_unique_state(selected, state, seen_texts)

    groups = defaultdict(int)
    groups_seen = set()
    for state in states:
        group = state_prefix_group(state)
        if not group:
            continue
        if group not in groups_seen and len(groups_seen) >= PREFIX_GROUPS_KEEP:
            continue
        if groups[group] >= PREFIX_GROUP_STATES_KEEP:
            continue

        before = len(selected)
        add_unique_state(selected, state, seen_texts)
        if len(selected) != before:
            groups[group] += 1
            groups_seen.add(group)

    diverse_count = 0
    for state in states:
        if diverse_count >= DIVERSE_PREFIX_KEEP:
            break
        if is_diverse_state(state):
            before = len(selected)
            add_unique_state(selected, state, seen_texts)
            if len(selected) != before:
                diverse_count += 1

    return sorted(selected, key=lambda state: state.prob, reverse=True)


def sorted_words(result, top_words, allow_capitalized=True):
    result = {
        word: prob
        for word, prob in result.items()
        if is_clean_word(word, allow_capitalized)
    }
    result = remove_low_probability_words(result)
    result = remove_probable_prefix_garbage(result)
    return dict(
        sorted(result.items(), key=lambda pair: pair[1], reverse=True)[:top_words]
    )


def next_token_word_probs(
    prompt,
    base_url=LLAMA_CPP_URL,
    top_words=TOP_WORDS,
    n_probs=N_PROBS,
    temperature=TEMPERATURE,
    timeout=TIMEOUT_SECONDS,
):
    allow_capitalized = allow_capitalized_after_prompt(prompt)
    states = [State(suffix_ids=(), suffix_bytes=b"", prob=1.0, depth=0)]
    candidates = completion_candidates_batch(
        prompt=prompt,
        states=states,
        base_url=base_url,
        n_probs=n_probs,
        temperature=temperature,
        timeout=timeout,
    )[0]

    result = defaultdict(float)
    printed_words = set()
    for item in candidates:
        word = clean_token_to_word(generated_text(token_bytes(item)))
        if word:
            prob = value_to_prob(item)
            debug_print_found(word, prob, result, printed_words, allow_capitalized)
            result[word] += prob

    return sorted_words(result, top_words, allow_capitalized)


def next_word_probs(
    prompt,
    base_url=LLAMA_CPP_URL,
    top_words=TOP_WORDS,
    n_probs=N_PROBS,
    temperature=TEMPERATURE,
    timeout=TIMEOUT_SECONDS,
    max_subtokens=MAX_SUBTOKENS,
    max_expanded_states=MAX_EXPANDED_STATES,
):
    allow_capitalized = allow_capitalized_after_prompt(prompt)
    states = [State(suffix_ids=(), suffix_bytes=b"", prob=1.0, depth=0)]
    result = defaultdict(float)
    printed_words = set()
    expanded_states = 0

    while states and expanded_states < max_expanded_states:
        batch = states[:BATCH_SIZE]
        states = states[BATCH_SIZE:]
        candidates_by_state = completion_candidates_batch(
            prompt=prompt,
            states=batch,
            base_url=base_url,
            n_probs=n_probs,
            temperature=temperature,
            timeout=timeout,
        )
        expanded_states += len(batch)

        next_states = []
        for state, candidates in zip(batch, candidates_by_state):
            if state.depth >= max_subtokens:
                continue

            for item in candidates:
                item_id = token_id(item)
                if item_id is None:
                    return next_token_word_probs(
                        prompt=prompt,
                        base_url=base_url,
                        top_words=top_words,
                        n_probs=n_probs,
                        temperature=temperature,
                        timeout=timeout,
                    )

                candidate_prob = value_to_prob(item)
                if candidate_prob <= 0.0:
                    continue

                new_state = State(
                    suffix_ids=(*state.suffix_ids, item_id),
                    suffix_bytes=state.suffix_bytes + token_bytes(item),
                    prob=state.prob * candidate_prob,
                    depth=state.depth + 1,
                )
                text = generated_text(new_state.suffix_bytes)
                word = first_complete_word(text)

                if word:
                    debug_print_found(
                        word,
                        new_state.prob,
                        result,
                        printed_words,
                        allow_capitalized,
                    )
                    result[word] += new_state.prob
                else:
                    next_states.append(new_state)

        states = prune_states([*states, *next_states])

    return sorted_words(result, top_words, allow_capitalized)


def main():
    prompt = PROMPT
    if ADD_TRAILING_SPACE and prompt and not prompt[-1].isspace():
        prompt = prompt + " "

    try:
        if TOKEN_MODE:
            result = next_token_word_probs(prompt=prompt)
        else:
            result = next_word_probs(prompt=prompt)
    except HTTPError as exc:
        print(f"HTTP error from llama.cpp: {exc.code} {exc.reason}", file=sys.stderr)
        sys.exit(1)
    except URLError as exc:
        print(f"Cannot connect to llama.cpp at {LLAMA_CPP_URL}: {exc.reason}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(result, ensure_ascii=False, indent=JSON_INDENT))


if __name__ == "__main__":
    main()
