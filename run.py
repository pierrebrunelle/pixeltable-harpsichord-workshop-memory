"""Load the workshop's sample data, ask the assistant questions, and write what it learned back to memory.

    pxt schema update app.py harpsichord
    python run.py harpsichord
"""

import datetime as dt
import sys

import pixeltable as pxt

from app import Appraisals, Instruments, Memories, Questions, RepairNotes, TableModel

INSTRUMENTS = [
    {'instrument_id': 'H-01', 'maker': 'Taskin (copy)', 'year': 1975, 'cracks': 0, 'missing_jacks': 1},
    {'instrument_id': 'H-02', 'maker': 'Ruckers double', 'year': 1638, 'cracks': 3, 'missing_jacks': 4},
    {'instrument_id': 'H-03', 'maker': 'Italian single', 'year': 1702, 'cracks': 1, 'missing_jacks': 2},
    {'instrument_id': 'H-04', 'maker': 'Kirkman', 'year': 1772, 'cracks': 2, 'missing_jacks': 0},
]

NOTES = [
    (1, 'H-02', '2026-09-14', 'Soundboard crack in the bass, about 20 cm, reglued with hide glue and a spruce cleat. '
     'Two rose pieces were loose. Client asked us not to repaint the lid.'),
    (2, 'H-02', '2026-10-02', 'Replaced four missing jacks with pearwood copies. Quilled the 8-foot choir in Delrin; '
     'the client found the treble too bright, so we voiced it down.'),
    (3, 'H-03', '2026-08-21', 'Cypress case, single manual. Brass strings throughout; the top octave keeps breaking '
     'at a1. Ordered gauge 0.20 brass from the usual supplier in Bruges.'),
    (4, 'H-03', '2026-11-03', 'Retuned to A=415 in Vallotti. Leather buff stop was dry and buzzing; replaced the '
     'leather strip. One small crack near the wrestplank, monitoring only.'),
    (5, 'H-04', '2026-07-30', 'Machine stop sticks in damp weather. Eased the trapwork and waxed the guides. '
     'Two cracks in the lid veneer, cosmetic.'),
    (6, 'H-01', '2026-06-12', 'Modern copy in good order. One jack missing from the 4-foot. Regulated the plucking '
     'order so the back 8-foot plucks last.'),
]

SEED_MEMORIES = [
    {'content': 'Prefers hide glue over PVA for every soundboard repair.', 'category': 'preference',
     'instrument_id': None, 'source': 'seed'},
    {'content': 'Delrin is the default plectrum material; bird quill only when the client asks.',
     'category': 'preference', 'instrument_id': None, 'source': 'seed'},
    {'content': 'The owner of H-02 is a touring continuo player and needs it back before February.',
     'category': 'client', 'instrument_id': 'H-02', 'source': 'seed'},
    {'content': 'Brass and iron wire comes from a supplier in Bruges, lead time three weeks.',
     'category': 'supplier', 'instrument_id': None, 'source': 'seed'},
]

ROUND_1 = [
    {'qid': 1, 'question': 'What glue should I use for the wrestplank crack on H-03?', 'instrument_id': 'H-03'},
    {'qid': 2, 'question': 'From now on, always tune the Italian instruments to A=415 in Vallotti. '
     'What should I check before the next tuning of H-03?', 'instrument_id': 'H-03'},
    {'qid': 3, 'question': 'When does the H-02 owner need the instrument, and what is still open on it?',
     'instrument_id': 'H-02'},
]
ROUND_2 = [
    {'qid': 4, 'question': 'Which pitch and temperament do I use for an Italian harpsichord?', 'instrument_id': None},
    {'qid': 5, 'question': 'I need new brass strings for H-03. How long will they take to arrive?',
     'instrument_id': 'H-03'},
]


def load_once() -> None:
    if Instruments.count() == 0:
        Instruments.insert(INSTRUMENTS)
    if RepairNotes.count() == 0:
        RepairNotes.insert(
            {'note_id': n, 'instrument_id': i, 'written_on': dt.date.fromisoformat(d), 'body': b}
            for n, i, d, b in NOTES
        )
    if Memories.where(Memories.source == 'seed').count() == 0:
        Memories.insert(SEED_MEMORIES)


def ask(rows: list[dict]) -> None:
    done = {r['qid'] for r in Questions.select(Questions.qid).collect()}
    todo = [r for r in rows if r['qid'] not in done]
    if todo:
        Questions.insert(todo)


def write_back_memories() -> int:
    """Store what the agent chose to remember (its `remember` tool calls) as new memory rows."""
    saved = {r['source'] for r in Memories.select(Memories.source).collect()}
    calls = Questions.where(Questions.new_memories != None).select(Questions.qid, Questions.new_memories).collect()  # noqa: E711
    new_rows = [
        {**m, 'source': f'question {r["qid"]}'}
        for r in calls
        if f'question {r["qid"]}' not in saved
        for m in r['new_memories']
    ]
    if new_rows:
        Memories.insert(new_rows)
    return len(new_rows)


def main(target: str) -> None:
    TableModel.bind_all(target)
    load_once()

    # Table-as-UDF: the appraisals pipeline (its computed columns) becomes a function that returns `grade`.
    appraise = pxt.udf(pxt.get_table(f'{target}/appraisals'), return_value=Appraisals.grade)
    print(pxt.eval_udf(appraise, cracks=4, missing_jacks=1, year=1680))

    ask(ROUND_1)
    print(f'memories written back: {write_back_memories()}')
    ask(ROUND_2)
    for r in Questions.order_by(Questions.qid).select(Questions.qid, Questions.question, Questions.answer,
                                                       Questions.memories, Questions.new_memories).collect():
        print(f"\nQ{r['qid']}: {r['question']}\n  recalled: {[m['content'] for m in r['memories']]}"
              f"\n  answer: {r['answer']}\n  remembered: {r['new_memories']}")
    print(Memories.group_by(Memories.category).select(Memories.category, n=pxt.functions.count(Memories.content))
          .collect())


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'harpsichord')
