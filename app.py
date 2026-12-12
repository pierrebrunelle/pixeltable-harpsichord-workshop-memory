"""Harpsichord workshop assistant with long-term memory, built with Pixeltable.

`RepairNotes` holds dated repair notes; `NoteSentences` splits them into sentences and keeps an
embedding index on each one. `Memories` is the agent's long-term memory, with its own embedding
index. `recall` and `note_passages` are `@pxt.query` lookups that `Questions` runs as computed
columns, and the gpt-4o-mini agent can call `remember` to save a new fact, which `run.py` writes
back to `Memories`. `Appraisals` is a pipeline table that `run.py` calls as a function.

    pxt schema update app.py harpsichord
    python run.py harpsichord
"""

import pixeltable as pxt
import pixeltable.functions as pxtf
from pixeltable.functions.string import string_splitter

from udfs import build_prompt, condition_grade, remember

TableModel = pxt.model_base()
embed = pxtf.openai.embeddings.using(model='text-embedding-3-small')


class Appraisals(TableModel, name='appraisals'):
    """A pipeline table that run.py turns into a function with pxt.udf(table, return_value=...)."""

    cracks: pxt.Int
    missing_jacks: pxt.Int
    year: pxt.Int
    risk = cracks * 2 + missing_jacks
    grade = condition_grade(risk, year)


class Instruments(TableModel, name='instruments'):
    instrument_id = pxt.Column(type=pxt.String, primary_key=True)
    maker: pxt.String
    year: pxt.Int
    cracks: pxt.Int
    missing_jacks: pxt.Int
    risk = cracks * 2 + missing_jacks
    grade = condition_grade(risk, year)


lookup_instrument = pxt.retrieval_udf(Instruments, parameters=['instrument_id'], limit=1)


class RepairNotes(TableModel, name='repair_notes'):
    note_id = pxt.Column(type=pxt.Int, primary_key=True)
    instrument_id: pxt.String
    written_on: pxt.Date
    body: pxt.String


class NoteSentences(
    TableModel,
    name='note_sentences',
    base=RepairNotes,
    iterator=string_splitter(RepairNotes.body, separators='sentence'),
):
    __indexes__ = [pxt.EmbeddingIndex(text, embedding=embed, name='sentence_idx')]  # noqa: F821


class Memories(TableModel, name='memories'):
    memory_id = pxt.Column(value=pxtf.uuid.uuid7(), primary_key=True)
    content: pxt.String
    category: pxt.String
    instrument_id: pxt.String | None
    source: pxt.String
    saved_at = pxt.Column(value=pxtf.timestamp.now())
    __indexes__ = [pxt.EmbeddingIndex(content, embedding=embed, name='memory_idx'), pxt.BtreeIndex(category)]


@pxt.query
def recall(question: str, k: int = 3) -> pxt.Query:
    """Memories relevant to a question, most similar first."""
    sim = Memories.content.similarity(string=question)
    return (
        Memories.where(sim > 0.3)
        .order_by(sim, asc=False)
        .limit(k)
        .select(Memories.content, Memories.category, Memories.instrument_id, score=sim)
    )


@pxt.query
def note_passages(question: str, k: int = 3) -> pxt.Query:
    """Search past repair notes: the sentences closest to the question."""
    sim = NoteSentences.text.similarity(string=question)
    return (
        NoteSentences.order_by(sim, asc=False)
        .limit(k)
        .select(
            NoteSentences.instrument_id,
            written_on=NoteSentences.written_on.strftime('%Y-%m-%d'),  # dates as ISO strings in the query result
            text=NoteSentences.text,
            score=sim,
        )
    )


tools = pxt.tools(remember, note_passages)

SYSTEM = (
    'You assist a harpsichord restorer. Answer in at most two sentences, using the remembered facts and '
    'repair-note passages. If the user states a new lasting preference or fact, call remember once for it.'
)


class Questions(TableModel, name='questions'):
    qid = pxt.Column(type=pxt.Int, primary_key=True)
    question: pxt.String
    instrument_id: pxt.String | None
    instrument = lookup_instrument(instrument_id)
    memories = recall(question)
    passages = note_passages(question)
    prompt = build_prompt(question, instrument, memories, passages)
    response = pxtf.openai.chat_completions(
        messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
        model='gpt-4o-mini',
        model_kwargs={'max_tokens': 160, 'temperature': 0},
        tools=tools,
    )
    answer = response.choices[0].message.content
    tool_output = pxtf.openai.invoke_tools(tools, response)
    new_memories = tool_output.remember
