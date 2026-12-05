# Dataset card: Darija banking incident declarations (v1, seed 7)

**Task.** Read a customer message (Darija in Arabic script, arabizi, French, or a mix) about a card or transfer incident, extract 8 structured fields, decide whether to ask for missing information, and reject out-of-scope messages.

**Content.** 2500 train, 250 dev examples (the hidden test set is held by the organizers). Each example is one customer conversation of 1 to 3 messages.

| | train | dev |
|---|---|---|
| status | complete 1470, needs_clarification 948, out_of_scope 82 | complete 145, needs_clarification 94, out_of_scope 11 |
| style | arabic 1264, arabizi 604, french 632 | arabic 117, arabizi 67, french 66 |
| incident type | card_swallowed_atm 480, failed_transfer 470, lost_card 498, out_of_scope 82, stolen_card 492, unrecognized_transaction 478 | card_swallowed_atm 41, failed_transfer 42, lost_card 50, out_of_scope 11, stolen_card 64, unrecognized_transaction 42 |

**Files.** `train.jsonl` (chat format for fine-tuning), `train.csv`, `dev.jsonl`, `dev.csv` (with answers), `schema.json`, `evaluate.py`, `banking_schema.py`, `README.md`, plus `bank_tools.py` and `bank_customers.json` (fake bank back-office for Level 3: 2,415 invented customers, one per CIN found in train and dev, with the name, phone and card from the data when given, random otherwise).

**How it was made.** Synthetic. Message wording comes from hand-written templates; names, CIN numbers, phone numbers, dates and amounts are random and invented; the labels come from the generator, never from a model, so they are exact. Hard cases included: spoken numbers, arabizi, self-corrections, relative dates, distractor numbers, number formats, typos.

**Known limits.** The Darija was written by a non-native speaker and has not been reviewed by a native speaker. Synthetic templates cover far less variety than real customers. No real customer data is included. Teams are scored on a hidden test set with unseen phrasings.

**Licence and use.** Internal Artefact hackathon material. Not for redistribution outside the event.
