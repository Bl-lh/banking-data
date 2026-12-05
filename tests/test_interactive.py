from __future__ import annotations

import unittest
from unittest.mock import patch

from scripts.interactive import run_cli


class InteractiveCliTests(unittest.TestCase):
    def test_guides_user_and_keeps_each_session_separate(self):
        messages = iter(["J'ai perdu ma carte", "/nouveau", "Mon virement n'est pas arrivé", "/quitter"])
        displayed = []
        graph = object()

        with patch(
            "interactive.run_turn",
            side_effect=[
                {"output": {"reply": "Quel est votre nom ?"}},
                {"output": {"reply": "Quel est le montant ?"}},
            ],
        ) as run_turn:
            run_cli(
                graph,
                input_fn=lambda _prompt: next(messages),
                output_fn=displayed.append,
            )

        self.assertEqual(run_turn.call_count, 2)
        self.assertIs(run_turn.call_args_list[0].args[0], graph)
        self.assertEqual(run_turn.call_args_list[0].args[2], "J'ai perdu ma carte")
        self.assertEqual(
            run_turn.call_args_list[1].args[2],
            "Mon virement n'est pas arrivé",
        )
        self.assertEqual(
            displayed,
            ["Agent > Quel est votre nom ?", "Agent > Quel est le montant ?"],
        )
        self.assertNotEqual(
            run_turn.call_args_list[0].args[1],
            run_turn.call_args_list[1].args[1],
        )

    def test_help_and_exit_commands_do_not_call_agent(self):
        messages = iter(["/aide", "/quitter"])
        displayed = []

        with patch("interactive.run_turn") as run_turn:
            run_cli(
                object(),
                input_fn=lambda _prompt: next(messages),
                output_fn=displayed.append,
            )

        run_turn.assert_not_called()
        self.assertTrue(any("Décrivez votre problème bancaire" in text for text in displayed))

    def test_image_command_uses_the_configured_analyzer(self):
        messages = iter(["/image C:\\photos\\recu.png", "/quitter"])
        displayed = []
        graph = object()
        analyzer = lambda _image, _mime_type: "texte extrait"

        with patch(
            "interactive.run_image_turn",
            return_value={"output": {"reply": "Quel est votre CIN ?"}},
        ) as run_image_turn:
            run_cli(
                graph,
                input_fn=lambda _prompt: next(messages),
                output_fn=displayed.append,
                image_analyzer=analyzer,
            )

        run_image_turn.assert_called_once()
        self.assertIs(run_image_turn.call_args.args[0], graph)
        self.assertEqual(run_image_turn.call_args.args[2], "C:\\photos\\recu.png")
        self.assertIs(run_image_turn.call_args.args[3], analyzer)
        self.assertEqual(displayed, ["Agent > Quel est votre CIN ?"])


if __name__ == "__main__":
    unittest.main()
