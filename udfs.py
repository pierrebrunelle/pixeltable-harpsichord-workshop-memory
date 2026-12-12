"""UDFs for the harpsichord workshop assistant. Pure Python: no table imports."""

import pixeltable as pxt

# Bound per database in pixeltable.toml (`vars.workshop_name = ...`) or by PIXELTABLE_VAR_WORKSHOP_NAME.
WORKSHOP_NAME = pxt.ConfigVar('workshop_name', str)

CATEGORIES = ('preference', 'instrument_fact', 'client', 'supplier')


@pxt.udf
def condition_grade(risk: int, year: int) -> str:
    """Grade an instrument from its damage risk score and age."""
    age = 2026 - year
    if risk >= 8 or (risk >= 5 and age > 250):
        return 'major restoration'
    if risk >= 3:
        return 'regulation and repairs'
    return 'playable'


@pxt.udf
def build_prompt(
    question: str, instrument: dict | None, memories: list[dict] | None, passages: list[dict] | None
) -> str:
    """Assemble the agent prompt from the instrument record, recalled memories and repair-note passages."""
    lines = [f'Workshop: {WORKSHOP_NAME.value()}']
    if instrument:
        lines.append(
            f"Instrument {instrument['instrument_id']}: {instrument['maker']} ({instrument['year']}), "
            f"condition: {instrument['grade']}."
        )
    lines.append('Things you remember:')
    lines.extend(f"- [{m['category']}] {m['content']}" for m in (memories or [])) or None
    if not memories:
        lines.append('- (nothing relevant)')
    lines.append('Repair-note passages:')
    lines.extend(f"- ({p['instrument_id']}, {p['written_on']}) {p['text']}" for p in (passages or []))
    lines.append(f'Question: {question}')
    return '\n'.join(lines)


@pxt.udf
def remember(fact: str, category: str, instrument_id: str | None = None) -> dict:
    """Save one durable fact for later conversations: a restorer preference, a fact about an instrument,
    a client wish, or a supplier detail. category is one of: preference, instrument_fact, client, supplier.
    instrument_id is the instrument the fact is about (e.g. 'H-03'), if any."""
    cat = category if category in CATEGORIES else 'instrument_fact'
    return {'content': fact.strip(), 'category': cat, 'instrument_id': instrument_id}
