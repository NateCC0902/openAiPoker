# Bug
card_detector: 
  Cant tell hero's card rank. Suit is good.

Playerinfo:
  Has cards. identify wrong
  Empty seat bug.


Backside of card now is dark gold color.


Working TODO

Goal: Reliable vision-first bot with a tight loop and safe actioning. This TODO makes the plan concrete and testable.

Decision Layer
- Define Decision API: input `ActionsState` + environment context; output `Fold|Check|Call|Raise(amount_bb)|All-in`.
- MVP logic: preflop starting chart + pot-odds for calls. Only act when `is_my_turn` and required fields are present; otherwise default to Check/Fold.
- Safety gate: clamp raise amount to `[min_raise, max_raise]`; no action if fields missing or confidence low.

Controller Layer
- Dry-run mode: log intended actions instead of clicking.
- Mouse/keyboard: `pyautogui` or `pynput` with bounded speed, small randomization, and verification (color/template) before click.
- Bet entry: prefer typing numeric over slider; validate against min/max.
- Safety: global emergency-stop hotkey; cooldown between actions.

Data & Logging
- DB (SQLite):
  - observations: time, table_id, street, pot, is_my_turn, hero_cards, board.
  - players: time, table_id, seat, name, stack, bet, has_cards, role, simple_size.
  - actions: time, table_id, decision, amount_bb, inputs snapshot, success.
- Logging: per-module loggers; replace prints. Configurable debug level. Optional overlay dumps on failures.


Main Loop Sketch
- For each table:
  1) tick_2s: detect turn; if true and changed, compute VisionState, run Decision, enqueue Controller action.
  2) tick_6s: refresh player info and log to DB.
  3) errors: log; do not act; optionally capture overlays.

Interfaces (reference)
- ActionsState (for decision):
  - is_my_turn: bool
  - hero_hole: tuple[Card, Card] | [] when hidden
  - board: list[Card]
  - my_role: list[PlayerRole]
  - my_stack: float | None
  - total_pot: float | None
  - ante: float = 0.0
  - current_street: Street
  - opponent_num: int
  - opponent_name: Optional[str]
  - actions_available: list[Action]
  - to_call: Optional[float]
  - min_raise: Optional[float]
  - max_raise: Optional[float]
  - button_position: int | None

Outputs
- Decision: Fold/Check/Call/Raise(amount in BB)/All-in
- Controller result: "ok" | "failed" with reason
