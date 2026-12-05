"""Terminal conversation interface for the banking incident agent."""
from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from agent import run_turn
from local_model import build_local_agent

_HELP = "Décrivez votre problème bancaire avec vos mots; l'assistant vous guidera."
_NEW_SESSION = {"/nouveau", "/new"}
_EXIT_COMMANDS = {"/quitter", "/quit", "/exit"}
_HELP_COMMANDS = {"/aide", "/help"}


def run_cli(
    agent: Any | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """Run an interactive terminal session with a persistent conversation thread."""
    workflow = agent or build_local_agent()
    thread_id = uuid.uuid4().hex

    while True:
        try:
            message = input_fn("Vous > ").strip()
        except EOFError:
            return

        command = message.casefold()
        if command in _EXIT_COMMANDS:
            return
        if command in _NEW_SESSION:
            thread_id = uuid.uuid4().hex
            continue
        if command in _HELP_COMMANDS:
            output_fn(_HELP)
            continue
        if not message:
            continue

        result = run_turn(workflow, thread_id, message)
        output_fn(f"Agent > {result['output']['reply']}")


def main() -> None:
    run_cli()


if __name__ == "__main__":
    main()
