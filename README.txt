SANTORINI PHASE 3 - FINAL BOT

Requirements:
Python 3.11 or newer.

Installation:
python -m pip install -r requirements.txt

Final bot entry point:
bot/bot.py

Function:
choose_action(state, legal_actions, time_limit_seconds)

Tournament configuration:
- 2 seconds per move
- 200 turns maximum
- Repetition draws enabled
- Base Santorini game without God Powers

The bot uses hybrid evaluation, alpha-beta pruning,
iterative deepening, move ordering, and transposition tables.

The course engine is included in engine/src/.
