"""LLM harness for Word Association.

Drop the body of this file into the notebook attached to the competition via
HarnessKernelId. The auto-generated ``main.py`` calls these three module-level
functions: ``get_legal_moves``, ``generate_prompt``, ``parse_response``.

Word Association is a team game with four agent slots:

  0 -- Blue Cluemaster   -> returns ``{"clue": str, "number": int}``
  1 -- Blue Guesser      -> returns ``{"guess": int}``  (0-24 or -1 to pass)
  2 -- Yellow Cluemaster -> returns ``{"clue": str, "number": int}``
  3 -- Yellow Guesser    -> returns ``{"guess": int}``

Because cluemasters produce free-form clues (not drawn from a fixed action
set), a sentinel legal move ``"CLUE"`` is used.  The ``parse_response``
function sets ``ParseResult.action`` to provide the environment's expected
action dict for both roles.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from kaggle_environments.core_harness import ParseResult, create_agent_fn

BOARD_SIZE = 25

_JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_CLUE_SENTINEL = "CLUE"


# --- JSON extraction -------------------------------------------------------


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


# --- Memory context ---------------------------------------------------------


def _inject_memory_context(observation: Mapping[str, Any]) -> str:
    """Build memory context string from game history and current turns."""
    parts: list[str] = []

    history = observation.get("history")
    if history:
        parts.append("\nHere is the history of past games in this session:")
        parts.append(json.dumps(history, indent=2))
        parts.append("")

    current_game_turns = observation.get("current_game_turns")
    if current_game_turns:
        parts.append("Clues and guesses in this game so far:")
        parts.append(json.dumps(current_game_turns, indent=2))
        parts.append("")

    return "\n".join(parts)


# --- Cluemaster prompt -----------------------------------------------------

CLUEMASTER_RETHINK_SUFFIX = """

Your previous response was:
{previous_response}

You suggested "{previous_action}" but it could not be parsed as valid JSON \
with 'clue' and 'number' keys.
Please correct your response and format it as valid JSON strictly \
adhering to the original instructions."""


def _generate_cluemaster_prompt(
    observation: Mapping[str, Any],
    previous_response: str | None = None,
    previous_action: str | None = None,
) -> str:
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

    prompt += _inject_memory_context(observation)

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
            previous_action=previous_action or "(could not parse)",
        )

    return prompt


# --- Guesser prompt ---------------------------------------------------------

GUESSER_RETHINK_SUFFIX = """

Your previous response was:
{previous_response}

You suggested guess "{previous_action}" but it is NOT a valid guess.
Reconsider and pick a valid guess from the board."""


def _generate_guesser_prompt(
    observation: Mapping[str, Any],
    previous_response: str | None = None,
    previous_action: str | None = None,
) -> str:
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

    prompt += _inject_memory_context(observation)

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


# --- Public functions (called by main.py) -----------------------------------


def get_legal_moves(observation: Mapping[str, Any]) -> dict[int, str]:
    """Return legal moves for the current turn.

    Cluemaster turns use a single sentinel move ``"CLUE"`` since clues are
    free-form.  Guesser turns return unrevealed word indices (as strings)
    plus ``"-1"`` for pass.
    """
    turn = observation.get("current_turn", 0)
    if turn in (0, 2):
        return {0: _CLUE_SENTINEL}

    revealed = observation.get("revealed", [])
    moves: dict[int, str] = {}
    for i in range(BOARD_SIZE):
        if not revealed[i]:
            moves[i] = str(i)
    moves[-1] = str(-1)
    return moves


def generate_prompt(
    observation: Mapping[str, Any],
    move_history: list[str],
    previous_response: str | None = None,
    previous_action: str | None = None,
) -> str:
    """Build the LLM prompt for the current turn."""
    turn = observation.get("current_turn", 0)
    if turn in (0, 2):
        return _generate_cluemaster_prompt(
            observation, previous_response, previous_action,
        )
    return _generate_guesser_prompt(
        observation, previous_response, previous_action,
    )


def parse_response(
    response: str,
    legal_action_strings: Sequence[str],
) -> ParseResult:
    """Parse the LLM response for the current turn.

    Detects the role from ``legal_action_strings``: if the ``"CLUE"``
    sentinel is present it is a cluemaster turn, otherwise a guesser turn.

    Sets ``ParseResult.action`` to the dict the environment expects:
    ``{"clue": str, "number": int}`` for cluemasters or
    ``{"guess": int}`` for guessers.
    """
    data = _extract_json(response)
    if data is None:
        return ParseResult(raw_action=None)

    if _CLUE_SENTINEL in legal_action_strings:
        # Cluemaster turn
        if "clue" not in data or "number" not in data:
            return ParseResult(raw_action=json.dumps(data)[:200])

        action: dict[str, Any] = {
            "clue": data["clue"],
            "number": data["number"],
        }
        if "thinking" in data:
            action["thinking"] = data["thinking"]
        return ParseResult(
            legal_action=_CLUE_SENTINEL,
            raw_action=str(data.get("clue", "")),
            action=action,
        )

    # Guesser turn
    guess = data.get("guess")
    if guess is None:
        return ParseResult(raw_action=json.dumps(data)[:200])

    raw = str(guess)
    try:
        guess_int = int(guess)
    except (ValueError, TypeError):
        return ParseResult(raw_action=raw)

    guess_str = str(guess_int)
    if guess_str not in legal_action_strings:
        return ParseResult(raw_action=raw)

    action = {"guess": guess_int}
    if "thinking" in data:
        action["thinking"] = data["thinking"]
    return ParseResult(
        legal_action=guess_str,
        raw_action=raw,
        action=action,
    )


# --- Convenience agent_fn for direct testing --------------------------------


class _WordAssociationHarness:
    """Thin wrapper exposing module functions as a ``GameHarness``."""

    def get_legal_moves(self, obs):
        return get_legal_moves(obs)

    def make_prompt(
        self, obs, move_history, previous_response=None, previous_action=None,
    ):
        return generate_prompt(
            obs, move_history, previous_response, previous_action,
        )

    def parse_response(self, response, legal_action_strings):
        return parse_response(response, legal_action_strings)


agent_fn = create_agent_fn(_WordAssociationHarness(), max_retries=3)
