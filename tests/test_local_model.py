from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from incident_tools import classify_incident
from local_model import OllamaIncidentModel, _strip_thinking


class OllamaIncidentModelTests(unittest.TestCase):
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

    def test_reply_uses_the_workflow_instruction(self):
        model = OllamaIncidentModel()

        with patch.object(model, "_chat", return_value="Quel est votre CIN ?") as chat:
            reply = model.write_reply(
                "J'ai perdu ma carte",
                "ask_only_for_cin",
                {"missing": ["cin"]},
            )

        self.assertEqual(reply, "Quel est votre CIN ?")
        self.assertIn("ask_only_for_cin", chat.call_args.args[1])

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
