"""Terminal conversation interface for the banking incident agent."""
from __future__ import annotations

import os
import sys
import uuid
from collections.abc import Callable
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.agent import ImageAnalyzer, run_image_turn, run_turn
from core.local_model import build_local_agent

_HELP = (
    "Décrivez votre problème bancaire avec vos mots; l'assistant vous guidera. "
    "Utilisez /image <chemin> pour joindre une image."
)
_IMAGE_COMMAND = "/image"
_NEW_SESSION = {"/nouveau", "/new"}
_EXIT_COMMANDS = {"/quitter", "/quit", "/exit"}
_HELP_COMMANDS = {"/aide", "/help"}


def run_cli(
    agent: Any | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    image_analyzer: ImageAnalyzer | None = None,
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
        if command == _IMAGE_COMMAND or command.startswith(f"{_IMAGE_COMMAND} "):
            image_path = message[len(_IMAGE_COMMAND):].strip()
            if len(image_path) >= 2 and image_path[0] == image_path[-1] and image_path[0] in {"'", '"'}:
                image_path = image_path[1:-1]
            if not image_path:
                output_fn("Utilisation : /image <chemin du fichier image>")
                continue
            if image_analyzer is None:
                output_fn("L’analyse d’image n’est pas configurée. Ajoutez l’API locale de vision.")
                continue
            try:
                result = run_image_turn(
                    workflow,
                    thread_id,
                    image_path,
                    image_analyzer,
                )
            except (OSError, ValueError) as error:
                output_fn(f"Image > Impossible de traiter l’image : {error}")
                continue
            output_fn(f"Agent > {result['output']['reply']}")
            continue
        if not message:
            continue

        result = run_turn(workflow, thread_id, message)
        output_fn(f"Agent > {result['output']['reply']}")


def main() -> None:
    run_cli()


if __name__ == "__main__":
    main()
