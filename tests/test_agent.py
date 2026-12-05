from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.agent import build_agent, run_audio_turn, run_image_turn, run_turn


class AgentGraphTests(unittest.TestCase):
    def make_agent(self, extraction, reply_writer=None, reply_style_detector=None):
        def extractor(message, current_fields, today):
            return extraction(message, current_fields, today)

        def writer(message, instruction, context):
            if reply_writer:
                return reply_writer(message, instruction, context)
            return instruction

        return build_agent(
            extractor,
            writer,
            reply_style_detector=reply_style_detector,
        )

    def test_out_of_scope_returns_schema_fields_as_null(self):
        agent = self.make_agent(
            lambda _message, _fields, _today: {"is_incident": False, "fields": {}}
        )

        result = run_turn(agent, "out-of-scope", "Bonjour", today="2026-12-05")

        self.assertEqual(result["output"]["status"], "out_of_scope")
        self.assertEqual(result["output"]["missing"], [])
        self.assertTrue(all(value is None for value in result["output"]["fields"].values()))

    def test_asks_one_required_field_without_calling_bank_tools(self):
        reply_contexts = []
        agent = self.make_agent(
            lambda _message, _fields, _today: {
                "is_incident": True,
                "fields": {
                    "incident_type": "lost_card",
                    "full_name": "سلمى بوعزة",
                },
            },
            lambda message, instruction, context: reply_contexts.append(context) or instruction,
        )

        with patch("agent.bank_tools.find_customer") as find_customer:
            result = run_turn(agent, "missing-field", "ضاع ليا الكارط", today="2026-12-05")

        self.assertEqual(result["output"]["status"], "needs_clarification")
        self.assertEqual(result["output"]["missing"][0], "cin")
        self.assertEqual(result["output"]["fields"]["full_name"], "سلمى بوعزة")
        self.assertEqual(reply_contexts[0]["requested_field"], "cin")
        self.assertEqual(reply_contexts[0]["missing"], ["cin"])
        find_customer.assert_not_called()

    def test_requests_next_required_field_on_each_turn(self):
        def extraction(message, _current_fields, _today):
            if message == "start":
                return {
                    "is_incident": True,
                    "fields": {"incident_type": "card_swallowed_atm"},
                }
            return {"is_incident": True, "fields": {"full_name": "Salma Bouazza"}}

        reply_contexts = []
        agent = self.make_agent(
            extraction,
            lambda message, instruction, context: reply_contexts.append(context) or instruction,
        )

        first = run_turn(agent, "swallowed-card", "start", today="2026-12-05")
        second = run_turn(agent, "swallowed-card", "name supplied", today="2026-12-05")

        self.assertEqual(first["output"]["missing"][0], "full_name")
        self.assertEqual(second["output"]["fields"]["full_name"], "Salma Bouazza")
        self.assertEqual(second["output"]["missing"][0], "cin")
        self.assertEqual(
            [context["requested_field"] for context in reply_contexts],
            ["full_name", "cin"],
        )
        self.assertEqual(reply_contexts[0]["missing"], ["full_name"])
        self.assertEqual(reply_contexts[1]["missing"], ["cin"])

    def test_reply_style_follows_customer_and_survives_ambiguous_short_turns(self):
        styles = []
        def style_detector(message, previous_style):
            if message.startswith("salam"):
                return "arabizi"
            if message == "merci":
                return previous_style or "french"
            if "السلام" in message:
                return "arabic"
            return "french"

        agent = self.make_agent(
            lambda _message, _fields, _today: {"is_incident": False, "fields": {}},
            lambda _message, _instruction, context: (
                styles.append(context["reply_style"]) or context["reply_style"]
            ),
            reply_style_detector=style_detector,
        )

        first = run_turn(
            agent,
            "reply-style",
            "salam 3alaykom, da3et liya la carte w9a3 hadchi lbare7",
            today="2026-12-05",
        )
        second = run_turn(
            agent,
            "reply-style",
            "merci",
            today="2026-12-05",
        )
        arabic = run_turn(
            agent,
            "reply-style-arabic",
            "السلام، ضاعت ليا البطاقة",
            today="2026-12-05",
        )
        french = run_turn(
            agent,
            "reply-style-french",
            "Bonjour, j'ai perdu ma carte hier",
            today="2026-12-05",
        )

        self.assertEqual(first["reply_style"], "arabizi")
        self.assertEqual(second["reply_style"], "arabizi")
        self.assertEqual(arabic["reply_style"], "arabic")
        self.assertEqual(french["reply_style"], "french")
        self.assertEqual(styles, ["arabizi", "arabizi", "arabic", "french"])

    def test_audio_turn_transcribes_before_using_the_existing_workflow(self):
        received_messages = []
        agent = self.make_agent(
            lambda message, _fields, _today: (
                received_messages.append(message)
                or {"is_incident": False, "fields": {}}
            )
        )
        received_audio = []

        def transcriber(audio_data, mime_type):
            received_audio.append((audio_data, mime_type))
            return "  ضاعت ليا البطاقة  "

        result = run_audio_turn(
            agent,
            "audio-session",
            b"recorded audio",
            transcriber,
            mime_type="audio/webm",
            today="2026-12-05",
        )

        self.assertEqual(received_audio, [(b"recorded audio", "audio/webm")])
        self.assertEqual(received_messages, ["ضاعت ليا البطاقة"])
        self.assertEqual(result["user_message"], "ضاعت ليا البطاقة")
        self.assertEqual(result["output"]["status"], "out_of_scope")

    def test_audio_turn_rejects_empty_audio_or_transcription(self):
        agent = self.make_agent(
            lambda _message, _fields, _today: {"is_incident": False, "fields": {}}
        )
        transcriber = lambda _audio, _mime_type: " "

        with self.assertRaises(ValueError):
            run_audio_turn(agent, "empty-audio", b"", transcriber)
        with self.assertRaises(ValueError):
            run_audio_turn(agent, "empty-transcript", b"audio", transcriber)

    def test_image_turn_analyzes_image_and_retains_source_reference(self):
        seen_messages = []
        seen_images = []
        agent = self.make_agent(
            lambda message, _fields, _today: (
                seen_messages.append(message)
                or {"is_incident": False, "fields": {}}
            )
        )

        def analyzer(image_data, mime_type):
            seen_images.append((image_data, mime_type))
            return "Le virement de 1 500 MAD n'est pas arrivé."

        with TemporaryDirectory() as directory:
            image_path = Path(directory) / "preuve.png"
            image_path.write_bytes(b"fake png bytes")
            result = run_image_turn(
                agent,
                "image-session",
                image_path,
                analyzer,
                user_message="Voici le reçu.",
                today="2026-12-05",
            )

            self.assertEqual(seen_images, [(b"fake png bytes", "image/png")])
            self.assertEqual(
                seen_messages,
                [
                    "Voici le reçu.\n\n"
                    "[Texte relevé de l’image]\n"
                    "Le virement de 1 500 MAD n'est pas arrivé."
                ],
            )
            self.assertEqual(result["image_references"], [str(image_path.resolve())])

    def test_missing_fields_follow_each_incident_type(self):
        common_missing = ["full_name", "cin", "phone", "incident_date"]
        expected = {
            "lost_card": common_missing + ["card_last4"],
            "stolen_card": common_missing + ["card_last4"],
            "card_swallowed_atm": common_missing + ["card_last4", "city"],
            "unrecognized_transaction": common_missing + ["card_last4", "amount_mad"],
            "failed_transfer": common_missing + ["amount_mad"],
        }

        for incident_type, required in expected.items():
            with self.subTest(incident_type=incident_type):
                agent = self.make_agent(
                    lambda _message, _fields, _today, kind=incident_type: {
                        "is_incident": True,
                        "fields": {"incident_type": kind},
                    }
                )
                result = run_turn(
                    agent,
                    f"required-fields-{incident_type}",
                    "Je déclare un incident",
                    today="2026-12-05",
                )

                self.assertEqual(result["output"]["missing"], required)
                self.assertEqual(result["output"]["status"], "needs_clarification")

    def test_blocks_verified_lost_card_before_other_fields_are_complete(self):
        agent = self.make_agent(
            lambda _message, _fields, _today: {
                "is_incident": True,
                "fields": {
                    "full_name": "Yassine Alaoui",
                    "cin": "BJ482910",
                    "incident_type": "lost_card",
                    "incident_date": "2026-12-04",
                    "card_last4": "4821",
                },
            }
        )
        customer = {
            "found": True,
            "full_name": "Yassine Alaoui",
            "phone": "0661427385",
            "cards": [{"last4": "4821", "status": "active"}],
        }

        with (
            patch("agent.bank_tools.find_customer", return_value=customer),
            patch("agent.bank_tools.block_card", return_value={"ok": True, "blocked": "4821"}) as block,
            patch("agent.bank_tools.create_ticket") as create_ticket,
        ):
            result = run_turn(agent, "lost-card", "J'ai perdu ma carte", today="2026-12-05")

        block.assert_called_once_with("BJ482910", "4821")
        create_ticket.assert_not_called()
        self.assertEqual(result["output"]["status"], "needs_clarification")
        self.assertIn("phone", result["output"]["missing"])

    def test_keeps_fields_between_turns_and_acts_when_complete(self):
        def extraction(message, _fields, _today):
            if message == "first":
                return {
                    "is_incident": True,
                    "fields": {
                        "full_name": "Wrong Name",
                        "cin": "BJ482910",
                        "incident_type": "lost_card",
                        "incident_date": "2026-12-04",
                    },
                }
            return {
                "is_incident": True,
                "fields": {
                    "full_name": "Yassine Alaoui",
                    "phone": "0661427385",
                    "card_last4": "4821",
                },
            }

        agent = self.make_agent(extraction)
        customer = {
            "found": True,
            "full_name": "Yassine Alaoui",
            "phone": "0661427385",
            "cards": [{"last4": "4821", "status": "active"}],
        }

        with (
            patch("agent.bank_tools.find_customer", return_value=customer) as find_customer,
            patch("agent.bank_tools.block_card", return_value={"ok": True}) as block,
            patch(
                "agent.bank_tools.create_ticket",
                return_value={"ok": True, "ticket_id": "INC-00002"},
            ) as create_ticket,
        ):
            image_reference = r"C:\cases\receipt.png"
            first = run_turn(
                agent,
                "two-turn",
                "first",
                today="2026-12-05",
                image_references=[image_reference],
            )
            second = run_turn(agent, "two-turn", "second", today="2026-12-05")

        self.assertIn("phone", first["output"]["missing"])
        self.assertEqual(first["verification_issue"], "identity_mismatch")
        self.assertEqual(second["output"]["fields"]["full_name"], "Yassine Alaoui")
        self.assertEqual(second["output"]["missing"], [])
        find_customer.assert_called_once_with("BJ482910")
        block.assert_called_once_with("BJ482910", "4821")
        create_ticket.assert_called_once()
        self.assertEqual(
            create_ticket.call_args.kwargs["attachments"],
            [image_reference],
        )

    def test_mismatch_escalates_after_second_verification_attempt(self):
        agent = self.make_agent(
            lambda _message, _fields, _today: {
                "is_incident": True,
                "fields": {
                    "full_name": "Wrong Name",
                    "cin": "BJ482910",
                    "phone": "0661427385",
                    "incident_type": "failed_transfer",
                    "incident_date": "2026-12-04",
                    "amount_mad": 150,
                },
            }
        )
        customer = {
            "found": True,
            "full_name": "Yassine Alaoui",
            "phone": "0600000000",
            "cards": [],
        }

        with (
            patch("agent.bank_tools.find_customer", return_value=customer),
            patch("agent.bank_tools.escalate_to_human", return_value={"ok": True}) as escalate,
            patch("agent.bank_tools.create_ticket") as create_ticket,
        ):
            first = run_turn(agent, "identity-mismatch", "Mon nom est Wrong Name", today="2026-12-05")
            second = run_turn(agent, "identity-mismatch", "Je confirme", today="2026-12-05")

        self.assertFalse(first.get("escalated", False))
        self.assertTrue(second["escalated"])
        escalate.assert_called_once()
        create_ticket.assert_not_called()

    def test_unfound_corrected_cins_count_as_separate_failed_attempts(self):
        reply_contexts = []

        def extraction(message, _current_fields, _today):
            if message == "start":
                return {
                    "is_incident": True,
                    "fields": {
                        "full_name": "Samira Tazi",
                        "incident_type": "unrecognized_transaction",
                        "incident_date": "2026-12-04",
                        "amount_mad": 2500,
                    },
                }
            return {"is_incident": True, "fields": {"cin": message}}

        agent = self.make_agent(
            extraction,
            lambda _message, instruction, context: (
                reply_contexts.append((instruction, context)) or instruction
            ),
        )

        with (
            patch("agent.bank_tools.find_customer", return_value={"found": False}) as find_customer,
            patch("agent.bank_tools.escalate_to_human", return_value={"ok": True}) as escalate,
            patch("agent.bank_tools.create_ticket") as create_ticket,
        ):
            first = run_turn(agent, "unknown-cins", "start", today="2026-12-05")
            second = run_turn(
                agent,
                "unknown-cins",
                "EA246938",
                today="2026-12-05",
            )
            third = run_turn(
                agent,
                "unknown-cins",
                "B967479",
                today="2026-12-05",
            )

        self.assertEqual(first["output"]["missing"][0], "cin")
        self.assertEqual(second["verification_issue"], "customer_not_found")
        self.assertEqual(second["verification_failures"], 1)
        self.assertTrue(third["escalated"])
        self.assertEqual(third["verification_failures"], 2)
        self.assertEqual(
            [instruction for instruction, _context in reply_contexts],
            [
                "ask_only_for_cin",
                "ask_customer_to_check_cin",
                "explain_human_handoff",
            ],
        )
        self.assertIsNone(reply_contexts[2][1]["requested_field"])
        self.assertEqual(find_customer.call_count, 2)
        escalate.assert_called_once()
        create_ticket.assert_not_called()

    def test_complete_verified_large_transfer_opens_ticket_and_escalates(self):
        agent = self.make_agent(
            lambda _message, _fields, _today: {
                "is_incident": True,
                "fields": {
                    "full_name": "Yassine Alaoui",
                    "cin": "BJ482910",
                    "phone": "0661427385",
                    "incident_type": "failed_transfer",
                    "incident_date": "2026-12-04",
                    "amount_mad": 15000,
                },
            }
        )
        customer = {
            "found": True,
            "full_name": "Yassine Alaoui",
            "phone": "0661427385",
            "cards": [],
        }

        with (
            patch("agent.bank_tools.find_customer", return_value=customer),
            patch(
                "agent.bank_tools.create_ticket",
                return_value={"ok": True, "ticket_id": "INC-00001"},
            ) as create_ticket,
            patch("agent.bank_tools.escalate_to_human", return_value={"ok": True}) as escalate,
        ):
            result = run_turn(agent, "large-transfer", "Le virement de 15000 DH a échoué", today="2026-12-05")

        create_ticket.assert_called_once()
        escalate.assert_called_once()
        self.assertEqual(result["output"]["status"], "complete")
        self.assertEqual(result["ticket_id"], "INC-00001")
        self.assertTrue(result["escalated"])


if __name__ == "__main__":
    unittest.main()
