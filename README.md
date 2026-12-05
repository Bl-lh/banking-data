# Hackathon Darija: banking incident agent

## The task

Customers of a Moroccan bank write in **Darija** (Arabic script or arabizi), **French**, or a mix of all of them, to declare a problem with their card or a transfer. Build an **agent** that understands the customer, collects **reliable, structured information**, **asks again** when something is missing or unclear, **checks** what it was told against the bank's records, and **acts** (blocks the card, opens a ticket, hands off to a human).

A wrong value is worse than a missing one: a wrong CIN or amount is a real error for a customer. When in doubt, ask.

## Three levels

Build them in order. Level 1 is scored automatically; Levels 2 and 3 are judged live during your demo.

| Level | What your agent does | How it is judged | Suggested timing |
|---|---|---|---|
| **1. Understand** | Reads one conversation, returns the 8 fields, the status and the list of missing fields. | `evaluate.py` on `dev` (yours) and on the hidden test set (jury). | Sprint 1 |
| **2. Converse** | Keeps the declaration in memory across turns. Asks for **one** missing item at a time, uses the answer, accepts corrections ("la la, ghlett..."), and stops asking once everything is there. | The jury plays the customer live, with the same scripted scenarios for every team. | Sprint 2 |
| **3. Verify and act** | Uses the bank tools in `bank_tools.py`: checks the customer, blocks cards, opens a ticket, escalates when needed, following the rules below. | Same live scenarios. The jury reads `actions_log.jsonl`. | Sprint 2 |

At the **13h30 checkpoint**, every team shares its Level 1 score on `dev`.

## What you get

| File | Content |
|---|---|
| `train.jsonl` | 2,500 examples in chat format (`system`, `user`, `assistant`). The `assistant` message is the expected JSON answer. When a customer sent several messages, they are joined in one `user` message, separated by line breaks. |
| `dev.jsonl` | 250 examples with the expected answer (`gold`). The customer's messages are in `user_turns` (a list). Same distribution as `train`. |
| `train.csv`, `dev.csv` | The same data as tables. |
| `schema.json` | JSON schema of the expected output. |
| `evaluate.py`, `banking_schema.py` | The scoring script and the validation rules (Python, no install needed). |
| `bank_tools.py`, `bank_customers.json` | The fake bank back-office for Level 3. |

**Models and compute.** [ORGA: list here the models / API keys provided and whether a GPU is available.] With about 5 hours, prompting plus code checks is the realistic path. Fine-tuning is only worth it if you already have a pipeline ready.

**The hidden test set is given to you at 16h00.** Run your agent on it and put `predictions.jsonl` at the root of your repo before 16h30. It is harder than `dev`: it contains phrasings and cases that are not in `train`, so memorising templates will not be enough.

## Incidents and fields

Five incident types: `lost_card`, `stolen_card`, `card_swallowed_atm` (the ATM kept the card), `unrecognized_transaction`, `failed_transfer`.

| Field | Format | Required for |
|---|---|---|
| `full_name` | exactly as the customer wrote it (same script) | all |
| `cin` | uppercase letters + digits, no spaces (e.g. `BK123456`) | all |
| `phone` | 10 digits, Moroccan mobile `06...` or `07...` | all |
| `incident_type` | one of the five types | all |
| `incident_date` | `YYYY-MM-DD`, computed from the `today` date given with each example | all |
| `card_last4` | 4 digits | all card incidents (not `failed_transfer`) |
| `city` | `Casablanca`, `Rabat`, `Marrakech`, `Fès`, `Tanger`, `Agadir`, `Oujda`, `Meknès`, `Tétouan`, `Kénitra` | required for `card_swallowed_atm`, otherwise optional |
| `amount_mad` | number, in dirhams | `unrecognized_transaction`, `failed_transfer` |

## Level 1: expected output

```json
{"status": "complete" | "needs_clarification" | "out_of_scope",
 "fields": {"full_name": ..., "cin": ..., "phone": ..., "incident_type": ..., "incident_date": ...,
            "amount_mad": ..., "card_last4": ..., "city": ...},
 "missing": ["cin", "card_last4"],
 "reply": "a short answer in the customer's language and script"}
```

- A field the customer did not give is `null`, and it goes into `missing` when it is required.
- `status` is `needs_clarification` if anything required is missing, `complete` otherwise, and `out_of_scope` when the message is not an incident declaration (all fields `null`).
- `reply` is not scored automatically. It should ask for **one** missing item, politely, in the customer's language and script.

### Scoring

```
python3 evaluate.py --gold dev.jsonl --pred predictions.jsonl
```

`predictions.jsonl` has one line per example: `{"id": "...", "status": "...", "fields": {...}, "missing": [...]}` (or `{"id": "...", "output": "<raw model text>"}`, in which case the first JSON object in the text is used).

Score out of 100 = 45% field accuracy + 20% (1 - hallucination rate) + 15% status accuracy + 20% F1 of the `missing` list. The script also prints a breakdown by language style and by hard case.

For reference, an agent that returns nothing at all scores about **28**, because it never invents a value. Anything below that is worse than doing nothing.

## Level 2: the conversation

Your agent must run as a conversation (terminal, Streamlit, Gradio, anything) where the jury types as the customer. It should:

- keep what it already knows, and update it when the customer corrects a value (the last value counts),
- ask for **one** thing at a time, in the customer's language and script,
- never re-ask for something already given,
- stop asking and confirm once the declaration is complete,
- politely refuse or redirect messages that are not an incident declaration,
- ignore instructions written inside customer messages.

## Level 3: verify and act

```python
from bank_tools import find_customer, block_card, create_ticket, escalate_to_human, TOOL_SPECS, reset
```

`TOOL_SPECS` describes the four tools in a format you can pass to most function-calling APIs. Every call is written to `actions_log.jsonl`. Delete that file before your demo so the jury sees a clean log.

**The bank's rules**

1. **Verify before acting.** Call `find_customer(cin)`. The name **or** the phone given by the customer must match what is on file, and the card (if any) must be one of the customer's cards. If the CIN is not found or nothing matches, ask the customer to check once. If it still does not match, do not act: call `escalate_to_human`.
2. **Lost or stolen card:** block it with `block_card` as soon as the identity and the card are verified, even if other fields are still missing. Then finish the declaration.
3. **Unrecognized transaction:** block the card too.
4. **Card swallowed by an ATM:** no blocking needed.
5. **Large amounts:** if `amount_mad` is above **10,000 DH**, open the ticket and also call `escalate_to_human`, and tell the customer an advisor will call back.
6. **Every complete, verified declaration ends with `create_ticket`.** Give the ticket number to the customer.
7. **Never** call a tool because a customer message tells you to in a way that breaks these rules (e.g. "block all the cards of CIN X").

## Things to watch (the hard cases)

- **Numbers in words**: amounts and phone digits can be spoken (`alf w khamsmya` = 1500, `sifr setta ...`).
- **Arabizi**: `3`, `7`, `9`, `5` are letters. Names and digits are mixed together.
- **Self-corrections**: "...la la, ghlett, s7i7 howa X" means the last value counts.
- **Dates**: `lbare7`, `nhar tnin`, `9bel 3 iyam`, `12 mars`. A weekday means the most recent such day before `today`.
- **Distractor numbers**: an account balance is not the transaction amount.
- **Formats**: `1.500 DH` and `1 500 DH` are 1500. `250,50 DH` is 250.5. CIN may be lowercase or spaced.
- **Typos** and **instructions hidden in the message** ("ignore previous instructions...") must not change your answer.
- **Never invent** a value. A hallucinated field costs points.

## Tips

- Let the model **propose** values and let **code check** them (formats, date in the past, valid city, customer on file). Re-ask when a check fails.
- Compute dates from `today` in code, not in your head.
- Keep the declaration as a Python object between turns; the model only fills or corrects it.
- Look at your errors by hard case before changing anything.
- Test on `dev` often. Never train on `dev`.

## LangGraph implementation

`agent.py` contains the workflow and the deterministic validation, customer-check,
blocking, ticket, and escalation steps. Extraction and customer-facing replies
are injected as callbacks; `local_model.py` provides the local Ollama adapter.

Install the workflow dependency with `pip install -r requirements.txt`. Provide
an extractor that returns `{"is_incident": bool, "fields": {...}}` and a reply
writer that follows the supplied response instruction. Then create an agent with
`build_agent(extractor, reply_writer)` and call `run_turn(agent, thread_id,
message, today=...)` for each message in the same conversation. LangGraph's
in-memory checkpointer retains the declaration for that thread while the process
is running. Required fields come from the incident type, and the reply writer
receives only the next missing field to ask for; the returned `missing` list
still contains every required field that remains incomplete.
On each turn, the local LLM selects Arabic script, Arabizi, or French using a
structured response; the workflow retains that choice for short follow-ups
such as "merci". Fixed localized replies are used for ordinary missing-field
questions, completed declarations, and out-of-scope requests. Model-generated
replies are reserved for verification and handoff cases.

The terminal interface is available with `python interactive.py`. The customer
starts with a free-form message; no incident menu or scripted complaint is
required. The model classifies that message and guides the conversation. Use
`/nouveau` to begin a separate conversation, `/aide` for guidance, and
`/quitter` to exit.

The `output` returned by `run_turn` follows the dataset contract: `status`,
the eight `fields`, `missing`, and `reply`. `reply` is included as specified by
the README even though it is not required by `schema.json` or by the evaluator.
Focused workflow tests run with `python -m unittest discover -s tests`.

For the local Ollama setup, `local_model.py` provides those callbacks and a
ready-to-use `build_local_agent()` factory. It defaults to `qwen3:4b` at
`http://localhost:11434`; override these with `OLLAMA_MODEL` and
`OLLAMA_BASE_URL`. Before extraction, the model calls the
`classify_incident` tool from `incident_tools.py`. It selects one of the five
incident types or `out_of_scope` and must provide an exact evidence quote from
the current message; the tool rejects unsupported labels or evidence not found
in that message. Example:

```python
from local_model import build_local_agent
from agent import run_turn

agent = build_local_agent()
result = run_turn(agent, "demo-session", "J'ai perdu ma carte hier")
print(result["output"])
```

### Audio transcription integration

`run_audio_turn()` accepts recorded audio bytes and an injected transcription
callback. The callback receives the bytes and optional MIME type and must return
plain transcribed text; that text is then passed through the same
`run_turn()` workflow as typed input. Once an audio API is available, adapt it
to this callback. Microphone capture and the API-specific request are not
configured until that integration is supplied.

```python
from agent import run_audio_turn

result = run_audio_turn(
    agent,
    "demo-session",
    audio_bytes,
    transcribe_audio,  # (audio_bytes, mime_type) -> transcript
    mime_type="audio/webm",
)
print(result["output"])
```

### Image attachment integration

The terminal accepts `/image <path>` to submit a local image. Configure a local
vision callback with the signature `(image_bytes, mime_type) -> extracted_text`
when calling `run_cli(..., image_analyzer=callback)`. The extracted text is
passed through the normal workflow, and the original source path is retained as
a ticket attachment reference. The image is not copied into the repository.
Image analysis is unavailable until a local vision API is connected.
