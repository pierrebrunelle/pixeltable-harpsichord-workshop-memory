<!-- pixeltable-example-app: 20261212-harpsichord-workshop-memory -->
# harpsichord restoration workshop RAG agent built with Pixeltable

![harpsichord restoration workshop RAG agent built with Pixeltable](.github/social-preview.png)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/pierrebrunelle/pixeltable-harpsichord-workshop-memory?quickstart=1)
[![Built with Pixeltable](https://img.shields.io/badge/built%20with-Pixeltable-5b4bff)](https://pixeltable.com)
[![PyPI - pixeltable](https://img.shields.io/pypi/v/pixeltable?label=pixeltable)](https://pypi.org/project/pixeltable/)
[![GitHub stars](https://img.shields.io/github/stars/pixeltable/pixeltable?style=social)](https://github.com/pixeltable/pixeltable)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

A small harpsichord restoration workshop keeps dated repair notes for each instrument and wants an assistant that remembers the restorer's habits (hide glue, Delrin plectra, A=415 for Italian instruments) and each client's deadlines. repair_notes holds the notes; note_sentences is an iterator view (string_splitter by sentence, spaCy) with an OpenAI embedding index, so every new note is split and embedded on insert. memories is the agent's long-term memory: a table with its own embedding index. Two @pxt.query functions, recall (memories above a similarity threshold) and note_passages (closest note sentences), run as computed columns of questions, next to a retrieval_udf lookup of the instrument. The prompt is built by a UDF that reads the workshop name from a ConfigVar bound per database in pixeltable.toml (or PIXELTABLE_VAR_WORKSHOP_NAME). The agent itself is one gpt-4o-mini chat completion with two tools: remember (returns a memory to save) and note_passages. run.py writes the remember calls back into memories, so the next question recalls them. An appraisals table shows the table-as-UDF pattern: pxt.udf(table, return_value=...) turns the whole pipeline into a function.

[Pixeltable](https://pixeltable.com) is open-source, Python-native **multimodal AI data infrastructure**: tables, incremental computed columns, UDFs, indexes and serving in one library, running locally or on Pixeltable Cloud.

> ⭐ **Like this example?** Star [pixeltable/pixeltable](https://github.com/pixeltable/pixeltable) on GitHub. It helps other developers find it.

## What this example shows

- **Incremental computed columns** powered by plain Python UDFs (`@pxt.udf`)
- **B-tree indexes** declared on the model (`__indexes__`) back the lookup queries
- **Secrets** set with `pxt secret set` and read at runtime, never hard-coded
- **Importable UDF module**: UDFs live in `udfs.py`; tables and queries live in `app.py` (Pixeltable resolves UDFs by module path)
- **`pixeltable.toml`** declares a local database and a **Pixeltable Cloud** database, so the same code deploys with `pxt db update`



## What's inside

| File | What it is |
|------|------------|
| `.devcontainer/devcontainer.json` | GitHub Codespaces / Dev Container config: Python 3.12, installs `requirements.txt` |
| `.github/social-preview.png` | Social preview image (1280x640) |
| `CITATION.cff` | Citation metadata (authors, license, release date, keywords) |
| `app.py` | Tables declared as Python classes and `@pxt.query` functions |
| `pixeltable.toml` | Project config: the local database plus a Pixeltable Cloud database (sizing, deploy excludes) |
| `run.py` | Load the workshop's sample data, ask the assistant questions, and write what it learned back to memory |
| `udfs.py` | Pixeltable UDFs (`@pxt.udf`) in their own importable module, imported by `app.py` |
| `requirements.txt` / `pyproject.toml` | Dependencies (`pixeltable>=0.7.27`) |

**Tables**

| Table | Stored columns | Computed columns |
|-------|---------|------------------|
| `appraisals` | `cracks`, `missing_jacks`, `year` | `grade` |
| `instruments` | `instrument_id`, `maker`, `year`, `cracks`, `missing_jacks` | `grade` |
| `repair_notes` | `note_id`, `instrument_id`, `written_on`, `body` | - |
| `note_sentences` | - | - |
| `memories` | `content`, `category`, `instrument_id`, `source` | `memory_id`, `saved_at` |
| `questions` | `qid`, `question`, `instrument_id` | `instrument`, `memories`, `passages`, `prompt`, `response`, `tool_output` |

## Run in your browser (GitHub Codespaces)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/pierrebrunelle/pixeltable-harpsichord-workshop-memory?quickstart=1)

1. Click **Open in GitHub Codespaces** above (or [this link](https://codespaces.new/pierrebrunelle/pixeltable-harpsichord-workshop-memory?quickstart=1)). The dev container installs Python 3.12 and `pixeltable>=0.7.27` from `requirements.txt`.
2. In the codespace terminal, create the tables, seed them and run the app:

   ```bash
   pxt schema update app.py harpsichord
   export OPENAI_API_KEY=...   # embeddings + one gpt-4o-mini call per question
   python run.py harpsichord   # load notes and memories, ask 5 questions, write learned memories back
   ```


## Quickstart

Requires Python 3.11+ and `pixeltable>=0.7.27`.

```bash
git clone https://github.com/pierrebrunelle/pixeltable-harpsichord-workshop-memory.git
cd pixeltable-harpsichord-workshop-memory
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Create the tables in a local catalog directory named `harpsichord`
pxt schema update app.py harpsichord

export OPENAI_API_KEY=...   # embeddings + one gpt-4o-mini call per question
python run.py harpsichord   # load notes and memories, ask 5 questions, write learned memories back
```

## Deploy to Pixeltable Cloud

The same `app.py` runs on [Pixeltable Cloud](https://pixeltable.com). Sign in (or get a free trial database with `pxt new`), point the second database entry in `pixeltable.toml` at your own database, then deploy:

```bash
pxt login                       # or: export PIXELTABLE_API_KEY=<your-api-key>
# edit pixeltable.toml: name = 'pxt://<your-org>:<your-db>'
pxt db update pxt://<your-org>:<your-db>                 # build the image and upload the project
pxt schema update app.py pxt://<your-org>:<your-db>       # create the tables at the database root (no per-app folder)
```

Keep keys in environment variables or `pxt secret set`, never in code.

## Code walkthrough

**1. Business logic is plain Python, in `udfs.py`.** A `@pxt.udf` function can be used as a column expression. Pixeltable records UDFs by module path (`udfs.condition_grade`), so they live in their own importable module rather than inline in the app: the daemon, serving workers and Pixeltable Cloud import it again by that path.

```python
# udfs.py
@pxt.udf
def condition_grade(risk: int, year: int) -> str:
    """Grade an instrument from its damage risk score and age."""
    age = 2026 - year
    if risk >= 8 or (risk >= 5 and age > 250):
        return 'major restoration'
    if risk >= 3:
        return 'regulation and repairs'
    return 'playable'
```

**2. Tables are Python classes (`app.py`).** Annotated attributes are stored columns; attributes assigned an expression are **computed columns** (`instrument`, `memories`, `passages`, `prompt`, `response`, `tool_output`), evaluated incrementally on every insert or update and recomputed when their inputs change.

```python
# app.py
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
```

**3. Queries are functions (`app.py`).** `@pxt.query` wraps a Pixeltable query so it can be called from Python or exposed as a route:

```python
# app.py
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
```

## Learn more

- 🌐 Website: https://pixeltable.com
- 📚 Docs: https://docs.pixeltable.com
- 💻 Source: https://github.com/pixeltable/pixeltable (⭐ star it if Pixeltable is useful to you)
- 📦 PyPI: https://pypi.org/project/pixeltable/
- 🧩 More example apps: https://pierrebrunelle.github.io/awesome-pixeltable-apps/

**[More Pixeltable example apps →](https://pierrebrunelle.github.io/awesome-pixeltable-apps/)**

---

<sub>Built as part of a daily series of Pixeltable example apps · Pixeltable 0.7.27 · Python, incremental computed columns · Licensed under Apache-2.0.</sub>
