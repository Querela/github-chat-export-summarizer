# GitHub Chat Export Summarizer

Summarize VS Code "Chat: Export Chat..." JSON exports with token usage, credits, models, prompts, tool calls, and thoughts.

## Usage

```bash
python summarize.py example.chat.json
python summarize.py --detailed example.chat.json
python summarize.py --files example.chat.json
python summarize.py --costs example.chat.json
python summarize.py --no-responses --files example.chat.json
python summarize.py --sort-by tokens *.json
python summarize.py *.json

python summarize.py .ai/*.chat*.json --no-responses --sort-by timestamp --costs
```

## Options

- `--detailed`: include prompt text and individual tool/thought details.
- `--no-responses`: hide individual request summaries.
- `--files`: list recorded file accesses.
- `--costs`: add approximate euro credit costs.
- `--sort-by`: sort exports by `name`, `timestamp`, `prompts`, `tokens`, or `credits`.
- `--color`: use `always`, `never`, or terminal detection with `auto`.

Output is colored in terminals unless `NO_COLOR` is set.

See [the detailed documentation](docs/README.md) for output semantics, duplicate handling, model attribution, and cost estimates.

## Tests

```bash
python test_summarize_chat.py
```
