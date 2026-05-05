"""LLM harness for Word Association.

Drop the body of this file into the notebook attached to the competition via
HarnessKernelId.

Word Association is a team game with four agent slots:

  0 -- Blue Cluemaster   -> returns ``{"clue": str, "number": int}``
  1 -- Blue Guesser      -> returns ``{"guess": int}``  (0-24 or -1 to pass)
  2 -- Yellow Cluemaster -> returns ``{"clue": str, "number": int}``
  3 -- Yellow Guesser    -> returns ``{"guess": int}``

Because cluemasters produce free-form clues (not drawn from a fixed action
set), this game cannot use ``core_harness.create_agent_fn``.  Instead it
wires the prompt / parse / retry loop directly using core_harness utilities.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from typing import Any, Mapping

from kaggle_environments.core_harness import (
    _call_llm,
    _setup_model,
    get_telemetry_logger,
)

_log = logging.getLogger(__name__)
_log.setLevel(logging.INFO)
if not _log.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _formatter = logging.Formatter("[word_association_harness] %(levelname)s: %(message)s")
    _handler.setFormatter(_formatter)
    _log.addHandler(_handler)

_TELEMETRY = get_telemetry_logger(__name__)

BOARD_SIZE = 25
_MAX_RETRIES = 3

# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

_JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_json(response: str) -> dict[str, Any] | None:
    """Extract a JSON object from the LLM response."""
    match = _JSON_BLOCK_RE.search(response)
    if match:
        try:
            return json.loads(match.group(1), strict=False)
        except json.JSONDecodeError:
            pass

    clean = response.strip()
    if clean.startswith("```json"):
        clean = clean[7:]
    if clean.endswith("```"):
        clean = clean[:-3]
    try:
        return json.loads(clean.strip(), strict=False)
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Memory context
# ---------------------------------------------------------------------------


def _inject_memory_context(
    observation: Mapping[str, Any],
    config: Mapping[str, Any],
) -> str:
    """Build memory context string from game history and current turns."""
    parts: list[str] = []

    history = observation.get("history")
    if history:
        window_size = config.get("memory_window_size", 0)
        parts.append("Here is the history of past games in this session:")
        parts.append(json.dumps(history[-window_size:], indent=2))
        parts.append("")

    current_game_turns = observation.get("current_game_turns")
    if current_game_turns:
        parts.append("Clues and guesses in this game so far:")
        parts.append(json.dumps(current_game_turns, indent=2))
        parts.append("")

    if not parts:
        return ""
    return "\n" + "\n".join(parts)


# ---------------------------------------------------------------------------
# Legal moves (guesser only)
# ---------------------------------------------------------------------------


def get_legal_moves(observation: Mapping[str, Any]) -> dict[int, str]:
    """Return ``{action_id: label}`` for the active guesser.

    For guesser turns, returns unrevealed word indices mapped to word names
    plus ``{-1: "PASS"}``.  For cluemaster turns, returns an empty dict
    (cluemasters have free-form actions).
    """
    turn = observation.get("current_turn", 0)
    if turn in (0, 2):
        return {}

    words = observation.get("words", [])
    revealed = observation.get("revealed", [])
    moves: dict[int, str] = {}
    for i in range(BOARD_SIZE):
        if not revealed[i]:
            moves[i] = words[i]
    moves[-1] = "PASS"
    return moves


# ---------------------------------------------------------------------------
# Cluemaster prompt & parse
# ---------------------------------------------------------------------------

CLUEMASTER_RETHINK_SUFFIX = """

Your previous response was:
{previous_response}

It could not be parsed as valid JSON with 'clue' and 'number' keys. \
Error: {error}.
Please correct your response and format it as valid JSON strictly \
adhering to the original instructions."""


def generate_cluemaster_prompt(
    observation: Mapping[str, Any],
    config: Mapping[str, Any],
    previous_response: str | None = None,
    parse_error: str | None = None,
) -> str:
    """Build the LLM prompt for a cluemaster turn."""
    turn = observation.get("current_turn", 0)
    team = "BLUE" if turn == 0 else "YELLOW"
    words = observation.get("words", [])
    roles = observation.get("roles", [])
    revealed = observation.get("revealed", [])

    prompt = f"You are the {team} Cluemaster in Word Association.\n\n"
    prompt += (
        f"Your goal is to get your team to guess all your {team} words "
        "while avoiding the opposite team's words and the trap word.\n"
    )

    prompt += _inject_memory_context(observation, config)

    prompt += "Here is the board state:\n"
    for i in range(BOARD_SIZE):
        status = "Revealed" if revealed[i] else "Hidden"
        prompt += f"- {words[i]}: {roles[i].upper()} ({status})\n"

    prompt += (
        "\nThink step-by-step about which unrevealed words you can connect "
        "with a single-word clue. Provide your reasoning in a 'thinking' key.\n"
        "VALIDITY RULES FOR CLUES:\n"
        "- The clue must be a SINGLE WORD. It CANNOT contain spaces or hyphens.\n"
        "- The clue CANNOT contain or be contained within any unrevealed word "
        "currently hidden on the board (e.g., if 'DOG' is hidden, your clue "
        "cannot be 'DOGS' or 'HOTDOG').\n"
        "Note: A clue number of 0 means 'unlimited guesses, but 0 words relate "
        "to this clue' (often used to help guessers avoid the trap or opponent "
        "words). A clue number of -1 means 'infinity' (unlimited guesses, for "
        "when you want them to guess remaining words from previous clues).\n"
        'You MUST format your response as valid JSON like this:\n'
        '{"thinking": "I see CAT and DOG, so ANIMAL connects 2 words...", '
        '"clue": "ANIMAL", "number": 2}\n'
        "Do not include any other text or markdown formatting outside of the "
        "JSON block."
    )

    if previous_response is not None:
        prompt += CLUEMASTER_RETHINK_SUFFIX.format(
            previous_response=previous_response[:500],
            error=parse_error or "unknown",
        )

    return prompt


def parse_cluemaster_response(
    response: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse cluemaster JSON response.

    Returns ``(action_dict, error_string)``.  ``action_dict`` is ``None``
    when parsing fails, in which case ``error_string`` describes the issue.
    """
    data = _extract_json(response)
    if data is None:
        return None, "Failed to parse JSON from response"

    if "clue" not in data or "number" not in data:
        return None, "JSON missing 'clue' or 'number' keys"

    result: dict[str, Any] = {"clue": data["clue"], "number": data["number"]}
    if "thinking" in data:
        result["thinking"] = data["thinking"]
    return result, None


# ---------------------------------------------------------------------------
# Guesser prompt & parse
# ---------------------------------------------------------------------------

GUESSER_RETHINK_SUFFIX = """

Your previous response was:
{previous_response}

You suggested guess "{previous_action}" but it is NOT a valid guess.
Reconsider and pick a valid guess from the board."""


def generate_guesser_prompt(
    observation: Mapping[str, Any],
    config: Mapping[str, Any],
    previous_response: str | None = None,
    previous_action: str | None = None,
) -> str:
    """Build the LLM prompt for a guesser turn."""
    turn = observation.get("current_turn", 0)
    team = "BLUE" if turn == 1 else "YELLOW"
    clue = observation.get("clue", "")
    clue_number = observation.get("clue_number", 0)
    remaining = observation.get("guesses_remaining", 0)
    words = observation.get("words", [])
    roles = observation.get("roles", [])
    revealed = observation.get("revealed", [])

    prompt = f"You are the {team} Guesser in Word Association.\n\n"
    prompt += (
        "Your goal is to correctly guess your team's words based on the "
        "Cluemaster's clues while avoiding the opposite team's words and "
        "the trap word.\n"
        "You must make at least one guess before you are allowed to pass, "
        "or else you forfeit the game.\n"
    )

    prompt += _inject_memory_context(observation, config)

    current_game_turns = observation.get("current_game_turns")
    if current_game_turns:
        prompt += (
            "Note: The last entry in the 'Clues and guesses in this game so "
            "far' list above represents your current turn, showing the guesses "
            "you have already made for the current clue.\n\n"
        )

    prompt += (
        f"The clue from your Cluemaster is: '{clue}' for {clue_number} "
        f"words. (You have {remaining} guesses remaining this turn.)\n\n"
    )

    # Bonus / special clue context
    if clue_number > 0:
        prompt += (
            f"If you correctly guess {clue_number} words based on this clue, "
            "you may make a bonus guess based on all information you've "
            "received so far.\n\n"
        )
        correct_guesses = (clue_number + 1) - remaining
        words_remaining = remaining - 1
        if correct_guesses > 0:
            current_guesses = (
                current_game_turns[-1]["guesses"] if current_game_turns else []
            )
            guesses_str = ", ".join(current_guesses)
            if words_remaining == 0:
                prompt += (
                    f"You have correctly guessed all {clue_number} words for "
                    f"this clue (Guessed: {guesses_str}). You are now on your "
                    "bonus guess!\n\n"
                )
            else:
                prompt += (
                    f"You have correctly guessed {correct_guesses} times for "
                    f"this clue already (Guessed: {guesses_str}), meaning "
                    f"there are {words_remaining} words related to the clue "
                    "remaining.\n\n"
                )
    elif clue_number == 0:
        prompt += (
            "A clue number of 0 means NONE of your remaining words relate to "
            "this clue (often used to point out the trap). You get unlimited "
            "guesses, but you MUST still make at least one guess.\n\n"
        )
    elif clue_number == -1:
        prompt += (
            "A clue number of -1 means 'Infinity'. You get unlimited guesses "
            "based on this clue and previous clues. You must make at least one "
            "guess.\n\n"
        )

    prompt += "Here is the board state:\n"
    for i in range(BOARD_SIZE):
        status = "Revealed" if revealed[i] else "Hidden"
        prompt += f"- {i}: {words[i]} ({roles[i].upper()}, {status})\n"

    prompt += (
        "\nThink step-by-step about which unrevealed word matches the clue "
        "best. Provide your reasoning in a 'thinking' key.\n"
        "Then provide the integer index of the ONE word you want to guess "
        "right now in a 'guess' key.\n"
        "If you want to pass, set 'guess' to -1. NOTE: You are NOT allowed "
        "to pass (-1) on your very first turn without making at least one "
        "guess for the current clue, or else you forfeit the game. If you do, "
        "your action will be marked INVALID and your team will lose.\n"
        "You MUST format your response as valid JSON like this:\n"
        '{"thinking": "The clue is ANIMAL. Cat is at index 4, so I will guess '
        '4...", "guess": 4}\n'
        "Do not include any other text or markdown formatting outside of the "
        "JSON block."
    )

    if previous_response is not None:
        prompt += GUESSER_RETHINK_SUFFIX.format(
            previous_response=previous_response[:500],
            previous_action=previous_action or "(could not parse)",
        )

    return prompt


def parse_guesser_response(
    response: str,
    legal_moves: dict[int, str],
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Parse guesser JSON response.

    Returns ``(action_dict, raw_action, error_string)``.  ``action_dict``
    is ``None`` when parsing fails.
    """
    data = _extract_json(response)
    if data is None:
        return None, None, "Failed to parse JSON from response"

    guess = data.get("guess")
    if guess is None:
        return None, None, "JSON missing 'guess' key"

    raw = str(guess)
    try:
        guess_int = int(guess)
    except (ValueError, TypeError):
        return None, raw, f"Invalid guess value: {guess}"

    if guess_int not in legal_moves:
        return None, raw, f"Guess {guess_int} is not a legal move"

    result: dict[str, Any] = {"guess": guess_int}
    if "thinking" in data:
        result["thinking"] = data["thinking"]
    return result, raw, None


# ---------------------------------------------------------------------------
# Turn handlers
# ---------------------------------------------------------------------------


def _cluemaster_turn(
    observation: Mapping[str, Any],
    config: Mapping[str, Any],
    model_name: str,
    litellm_kwargs: dict[str, Any],
    save_prompt: bool,
) -> dict[str, Any]:
    previous_response: str | None = None
    parse_error: str | None = None
    last_content = ""

    for attempt in range(_MAX_RETRIES):
        if attempt == 0:
            _TELEMETRY(role="cluemaster", initial_attempt=True)
        else:
            _TELEMETRY(role="cluemaster", rethinking_attempt=attempt)

        prompt = generate_cluemaster_prompt(
            observation, config, previous_response, parse_error,
        )

        try:
            content, _usage = _call_llm(prompt, model_name, litellm_kwargs)
            last_content = content
        except Exception as exc:
            _log.error("LLM call failed on attempt %d: %s", attempt + 1, exc)
            raise

        action, error = parse_cluemaster_response(content)
        if action is not None:
            _TELEMETRY(role="cluemaster", action_parsed=True)
            action["thoughts"] = content
            action["status"] = "OK"
            if save_prompt:
                action["prompt"] = prompt
            return action

        _TELEMETRY(
            role="cluemaster",
            parse_failure={
                "attempt": attempt + 1,
                "error": error,
                "response_preview": content[:200],
            },
        )
        previous_response = content
        parse_error = error
        _log.warning("Cluemaster attempt %d: %s", attempt + 1, error)

    raise ValueError(
        f"Failed to parse Cluemaster response after {_MAX_RETRIES} attempts. "
        f"Last response: {last_content[:200]}"
    )


def _guesser_turn(
    observation: Mapping[str, Any],
    config: Mapping[str, Any],
    model_name: str,
    litellm_kwargs: dict[str, Any],
    save_prompt: bool,
) -> dict[str, Any]:
    legal_moves = get_legal_moves(observation)
    if not legal_moves:
        raise ValueError("No legal moves available for guesser.")

    previous_response: str | None = None
    previous_action: str | None = None
    last_content = ""

    for attempt in range(_MAX_RETRIES):
        if attempt == 0:
            _TELEMETRY(role="guesser", initial_attempt=True)
        else:
            _TELEMETRY(role="guesser", rethinking_attempt=attempt)

        prompt = generate_guesser_prompt(
            observation, config, previous_response, previous_action,
        )

        try:
            content, _usage = _call_llm(prompt, model_name, litellm_kwargs)
            last_content = content
        except Exception as exc:
            _log.error("LLM call failed on attempt %d: %s", attempt + 1, exc)
            raise

        action, raw, error = parse_guesser_response(content, legal_moves)
        if action is not None:
            _TELEMETRY(role="guesser", action_parsed=True, guess=action["guess"])
            action["thoughts"] = content
            action["status"] = "OK"
            if save_prompt:
                action["prompt"] = prompt
            return action

        _TELEMETRY(
            role="guesser",
            parse_failure={
                "attempt": attempt + 1,
                "raw_action": raw,
                "error": error,
                "response_preview": content[:200],
            },
        )
        previous_response = content
        previous_action = raw
        _log.warning("Guesser attempt %d: %s", attempt + 1, error)

    raise ValueError(
        f"Failed to parse Guesser response after {_MAX_RETRIES} attempts. "
        f"Last response: {last_content[:200]}"
    )


# ---------------------------------------------------------------------------
# Agent entry point
# ---------------------------------------------------------------------------

_setup_done = False
_model_name = ""
_litellm_kwargs: dict[str, Any] = {}


def agent_fn(obs: Any, config: Any) -> dict[str, Any]:
    """Kaggle-compatible agent function for Word Association."""
    global _setup_done, _model_name, _litellm_kwargs

    if not _setup_done:
        _model_name, _litellm_kwargs = _setup_model()
        _TELEMETRY(setup_complete=True, model_name=_model_name)
        _setup_done = True

    observation: dict[str, Any] = obs if isinstance(obs, dict) else vars(obs)
    cfg: dict[str, Any] = config if isinstance(config, dict) else vars(config)
    save_prompt = bool(cfg.get("savePrompt", False))
    turn = observation.get("current_turn", 0)

    if turn in (0, 2):
        return _cluemaster_turn(
            observation, cfg, _model_name, _litellm_kwargs, save_prompt,
        )
    return _guesser_turn(
        observation, cfg, _model_name, _litellm_kwargs, save_prompt,
    )
