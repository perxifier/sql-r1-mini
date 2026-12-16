# Demo script

A 2–3 minute recording: Claude Code (the agent) calls `ask_database`, the small GRPO-trained
model writes the SQL, and the read-only executor runs it on a real BIRD dev database.

## Setup (once)

```bash
# BIRD dev databases (1.4 GB) -> data/bird/dev_20240627/dev_databases  (see README, step 1)
export SQLR1_DB_DIR=./data/bird/dev_20240627/dev_databases
make up-small                      # 6 GB GPU; `make up` on 16 GB+
docker compose ps                  # wait for: vllm healthy, mcp healthy
claude mcp add --transport http sql-r1-mini http://127.0.0.1:8100/mcp
```

On the RTX 2060 (4,096-token context) 9 of the 11 dev databases fit. `card_games` (3,788 prompt
tokens) and `european_football_2` (5,191) need the 16 GB setup; `california_schools` (3,163) is
tight. Expect 13–24 s per answer on the 2060 (BIRD schemas are 600–3,000 prompt tokens).

## Script

Each prompt below is a BIRD dev question. All four were checked against BIRD's gold SQL on
2026-12-16 with the 4-bit setup and return the gold rows. They were picked because they work:
say so if asked. Accuracy is the 62.7% in the README, not these four.

1. **Show what's there.** *"What databases can sql-r1-mini query?"*
   → `list_databases`: 11 databases with their tables.

2. **A three-table join.** *"Using sql-r1-mini on the superhero database: among the superheroes
   with the super power 'Super Strength', how many are taller than 200 cm?"*
   → joins `superhero`, `hero_power`, `superpower`; answer **56**.

3. **BIRD's evidence hints.** *"On superhero: among the superheroes with blue eyes, how many have
   the power 'Agility'? Hint: blue eyes means colour = 'Blue' via eye_colour_id = colour.id."*
   → the agent passes the hint as `evidence`; four tables; answer **83**.

4. **Quoting and a list result.** *"On student_club: list the phone numbers of members who
   attended the event \"Women's Soccer\"."* → note `'Women''s Soccer'` (SQL escaping);
   17 rows, first `905-555-5035`.
   Follow-up: *"How many of them want a medium T-shirt?"* → **7**.

5. **Failure is data, not a crash.** *"On toxicology: what is the percentage of carbon atoms in
   double-bond molecules?"* → on 2026-12-16 the model invented `connected.molecule_id` and the
   tool returned `OperationalError: no such column: c.molecule_id`. The agent sees the error and
   can rephrase or retry. (Output can vary between runs; the point is the error path.)

## What to say (one line each)

- The agent does the conversation; a 4B model trained with GRPO writes the SQL.
- The reward was execution: it learned from whether its SQL returned the right rows.
- Every query runs read-only with a timeout; errors come back as data.
- This is the 4-bit model on a 6 GB laptop-class GPU; the headline numbers are bf16 on an H100.
