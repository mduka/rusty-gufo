# Inkling 2 text goldens

`render_cases.json` and `tokenization_cases.json` are Gufo's
`src/models/inkling2/tests/text/goldens/` at tag `v0.39.0`
(commit `ca42c1761cc900cd823961e58d9c02ee9bf86133`), copied byte for byte.
Gufo's `tests/text/tools/gen_goldens.py` recorded them from the official
`tokenizer.json`, tiktoken and `chat_template.jinja` (through transformers),
with the number spellings of tml-renderers where the cases say so
(`"spelling": "tml-renderers"`). Do not edit them; take a new copy from Gufo
when it records new ones.
