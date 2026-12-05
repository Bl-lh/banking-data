from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from core.incident_tools import classify_incident
from core.local_model import OllamaIncidentModel, _strip_thinking


class OllamaIncidentModelTests(unittest.TestCase):
    def test_reply_style_is_selected_by_the_model_with_previous_style_context(self):
        model = OllamaIncidentModel()

        with patch.object(model, "_chat", return_value='{"reply_style":"arabizi"}') as chat:
            style = model.detect_reply_style(
                "merci, l carte dyali ضاعت",
                "french",
            )

        self.assertEqual(style, "arabizi")
        self.assertIn('"previous_style": "french"', chat.call_args.args[1])
        self.assertIsInstance(chat.call_args.kwargs["response_format"], dict)

    def test_reply_style_rejects_an_unsupported_model_result(self):
        model = OllamaIncidentModel()

        with (
            patch.object(model, "_chat", return_value='{"reply_style":"english"}'),
            self.assertRaises(ValueError),
        ):
            model.detect_reply_style("Hello", None)

    def test_extract_decodes_structured_model_response(self):
        model = OllamaIncidentModel()
        response = json.dumps(
            {
                "is_incident": True,
                "fields": {
                    "full_name": None,
                    "cin": "BK123456",
                    "phone": None,
                    "incident_type": "lost_card",
                    "incident_date": "2026-12-04",
                    "amount_mad": None,
                    "card_last4": None,
                    "city": None,
                },
                "field_evidence": {
                    "full_name": None,
                    "cin": "BK123456",
                    "phone": None,
                    "incident_type": "J'ai perdu ma carte",
                    "incident_date": "hier",
                    "amount_mad": None,
                    "card_last4": None,
                    "city": None,
                },
            }
        )

        classification = {
            "valid": True,
            "is_incident": True,
            "incident_type": "lost_card",
            "evidence": "J'ai perdu ma carte",
        }
        with (
            patch.object(model, "classify", return_value=classification),
            patch.object(model, "_chat", return_value=response) as chat,
        ):
            result = model.extract(
                "J'ai perdu ma carte hier, CIN BK123456",
                {},
                "2026-12-05",
            )

        self.assertEqual(result["fields"]["cin"], "BK123456")
        self.assertIn('"today": "2026-12-05"', chat.call_args.args[1])
        self.assertIn('"incident_type": "lost_card"', chat.call_args.args[1])
        self.assertIsInstance(chat.call_args.kwargs["response_format"], dict)

    def test_extract_discards_fields_without_exact_message_evidence(self):
        model = OllamaIncidentModel()
        response = json.dumps(
            {
                "is_incident": True,
                "fields": {
                    "full_name": None,
                    "cin": None,
                    "phone": None,
                    "incident_type": "lost_card",
                    "incident_date": None,
                    "amount_mad": None,
                    "card_last4": None,
                    "city": "Casablanca",
                },
                "field_evidence": {
                    "full_name": None,
                    "cin": None,
                    "phone": None,
                    "incident_type": "ma carte",
                    "incident_date": None,
                    "amount_mad": None,
                    "card_last4": None,
                    "city": "Casablanca",
                },
            }
        )

        with patch.object(model, "_chat", return_value=response):
            result = model.extract("J'ai perdu ma carte", {}, "2026-12-05")

        self.assertEqual(result["fields"]["incident_type"], "lost_card")
        self.assertIsNone(result["fields"]["city"])

    def test_reply_uses_fixed_completion_and_clarification_templates(self):
        model = OllamaIncidentModel()

        cases = [
            (
                "J'ai perdu ma carte",
                "confirm_declaration",
                {"status": "complete", "reply_style": "french"},
                "Merci, votre déclaration est enregistrée. Nous vous recontacterons rapidement.",
            ),
            (
                "ضاعت ليا البطاقة",
                "confirm_declaration",
                {"status": "complete", "reply_style": "arabic"},
                "شكرا، تسجلات الشكاية ديالك. غادي نتاصلو بيك قريب.",
            ),
            (
                "da3et liya la carte",
                "confirm_declaration",
                {"status": "complete", "reply_style": "arabizi"},
                "Choukran, tsjelat chikaya dyalk. ghadi ntaslo bik 9riban.",
            ),
            (
                "ضيعت البطاقة ديالي",
                "ask_only_for_card_last4",
                {
                    "status": "needs_clarification",
                    "requested_field": "card_last4",
                    "reply_style": "arabic",
                },
                "عافاك تقدر تقولي آخر 4 أرقام ديال الكارط؟",
            ),
            (
                "da3et liya la carte",
                "ask_only_for_phone",
                {
                    "status": "needs_clarification",
                    "requested_field": "phone",
                    "reply_style": "arabizi",
                },
                "3afak t9der tgoli ra9m tilifoun dyalek?",
            ),
            (
                "da3et liya la carte",
                "ask_only_for_cin",
                {
                    "status": "needs_clarification",
                    "requested_field": "cin",
                    "reply_style": "arabizi",
                },
                "3afak t9der tgoli ra9m l-bita9a l-wataniya dyalek?",
            ),
            (
                "J'ai perdu ma carte",
                "ask_only_for_cin",
                {
                    "status": "needs_clarification",
                    "requested_field": "cin",
                    "reply_style": "french",
                },
                "Quel est votre numéro de CIN ?",
            ),
        ]

        with patch.object(model, "_chat") as chat:
            for message, instruction, context, expected in cases:
                with self.subTest(instruction=instruction, style=context["reply_style"]):
                    self.assertEqual(
                        model.write_reply(message, instruction, context),
                        expected,
                    )

        chat.assert_not_called()

    def test_verification_and_handoff_replies_are_single_style_and_model_free(self):
        model = OllamaIncidentModel()
        cases = [
            (
                {
                    "verification_issue": "customer_not_found",
                    "verification_field": "cin",
                    "reply_style": "arabizi",
                },
                "ask_customer_to_check_cin",
                "Ma l9inach ra9m l-bita9a l-wataniya dyalek. 3afak t2ekked mno w 3tina ra9m s7i7.",
            ),
            (
                {"escalated": True, "reply_style": "arabizi"},
                "explain_human_handoff",
                "Ma 9dernach n2ekdo mn lma3lomat. Ghadi n7awlo taleb dyalek lmostachar.",
            ),
        ]

        with patch.object(model, "_chat") as chat:
            for context, instruction, expected in cases:
                with self.subTest(instruction=instruction):
                    reply = model.write_reply("B967479", instruction, context)
                    self.assertEqual(reply, expected)
                    self.assertNotRegex(reply, r"[\u0600-\u06FF]")

        chat.assert_not_called()

    def test_reply_uses_workflow_instruction_for_exceptional_cases(self):
        model = OllamaIncidentModel()

        with patch.object(model, "_chat", return_value="Please check your CIN.") as chat:
            reply = model.write_reply(
                "J'ai perdu ma carte",
                "explain_action_failure_and_handoff",
                {
                    "reply_style": "french",
                    "action_error": "ticket creation failed",
                },
            )

        self.assertEqual(reply, "Please check your CIN.")
        self.assertIn("explain_action_failure_and_handoff", chat.call_args.args[1])
        self.assertIn('"reply_style": "french"', chat.call_args.args[1])

    def test_classifier_calls_tool_and_checks_its_evidence(self):
        model = OllamaIncidentModel()
        tool_message = {
            "tool_calls": [
                {
                    "function": {
                        "name": "classify_incident",
                        "arguments": {
                            "incident_type": "lost_card",
                            "evidence": "J'ai perdu ma carte",
                        },
                    }
                }
            ]
        }

        with patch.object(model, "_chat_message", return_value=tool_message) as chat:
            result = model.classify("J'ai perdu ma carte hier", {})

        self.assertTrue(result["is_incident"])
        self.assertEqual(result["incident_type"], "lost_card")
        self.assertEqual(chat.call_args.kwargs["tools"][0]["function"]["name"], "classify_incident")

    def test_classifier_reuses_known_incident_for_a_continuation_turn(self):
        result = classify_incident(
            incident_type="card_swallowed_atm",
            evidence=None,
            customer_message="Mon nom est Salma",
            known_incident_type="card_swallowed_atm",
        )

        self.assertTrue(result["is_incident"])
        self.assertEqual(result["incident_type"], "card_swallowed_atm")

    def test_classifier_rejects_evidence_not_in_customer_message(self):
        result = classify_incident(
            incident_type="failed_transfer",
            evidence="J'ai perdu ma carte",
            customer_message="Mon virement n'est pas arrivé",
        )

        self.assertFalse(result["valid"])

    def test_classifier_tool_accepts_each_supported_incident(self):
        examples = {
            "lost_card": "J'ai perdu ma carte",
            "stolen_card": "On m'a volé ma carte",
            "card_swallowed_atm": "L'automate a avalé ma carte",
            "unrecognized_transaction": "Je ne reconnais pas ce paiement",
            "failed_transfer": "Mon virement n'est pas arrivé",
        }

        for incident_type, evidence in examples.items():
            with self.subTest(incident_type=incident_type):
                result = classify_incident(
                    incident_type=incident_type,
                    evidence=evidence,
                    customer_message=f"{evidence} hier",
                )

                self.assertTrue(result["valid"])
                self.assertTrue(result["is_incident"])
                self.assertEqual(result["incident_type"], incident_type)

    def test_strips_completed_reasoning_before_returning_reply(self):
        self.assertEqual(
            _strip_thinking("internal reasoning</think> Quel est votre CIN ?"),
            "Quel est votre CIN ?",
        )

    def test_rejects_unfinished_reasoning_instead_of_exposing_it(self):
        with self.assertRaises(RuntimeError):
            _strip_thinking("<think>private reasoning")


if __name__ == "__main__":
    unittest.main()
