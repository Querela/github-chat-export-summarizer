# VSCode GitHub Copilot Chat Exports

Chats exported via VS Code "Chat: Export Chat..." functionality.

## Summary script

Summarize one or more VS Code "Chat: Export Chat..." JSON files:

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

By default, prompt text and individual tool calls are omitted; use `--detailed` to include them. Output is colored on a terminal unless `NO_COLOR` is set; use `--color always` or `--color never` to override automatic detection.  
Each chat header includes total thoughts and tool calls; missing responses make these counts partial or unavailable.  
Use `--no-responses` to hide individual request summaries, leaving the chat header and any overall summary. It does not suppress `--files`, `--costs`, or the overall per-model tool counts enabled by `--detailed`. Use `--responses` to explicitly enable request summaries (the default).  
Use `--sort-by name` (the default), `timestamp`, `prompts`, `tokens`, or `credits` to order chat exports. Names are sorted case-insensitively by filename, then path; timestamps are earliest first, while counts and totals are highest first. Tokens means input plus output, without counting cached tokens twice. Sorting uses each export's displayed totals, including duplicate requests; it does not change duplicate detection or the overall summary. Missing timestamps sort last. For tokens and credits, complete totals sort first, then partial totals by their known sums, then unavailable totals; ties use name and path.  
Use `--files` to list recorded file resources after each chat's requests, without an overall file list. The list is omitted if no access was recorded. If a non-root directory contains a strict majority of at least two recorded paths, it is shown as the base directory and all paths are shown relative to it, including `..` for paths outside it. Paths remain unchanged when any is relative. `R`, `W`, and `X` indicate recorded read, edit, and execute actions, respectively; `-` means no such action was recorded, not that it did not occur. When enabled, colors distinguish read (green), write (yellow), execute (red), and paths (blue). These are not filesystem permissions. The list is incomplete when exports omit access details (notably for terminal commands) and may include directories. Missing responses are marked partial.  
Each file is summarized separately, including any repeated requests; multiple files also receive a deduplicated overall summary by model with a final total row. Duplicate request summaries identify their likely origin, and the chat header reports how many were excluded from the overall totals, with their origin files and request numbers grouped into ranges, even with `--no-responses`. Request numbers refer to the origin file. With `--detailed`, the overall summary also groups each model's tool calls by name.  
When colors are enabled, duplicate timestamps and durations are struck through, and duplicate notices are dimmed; origin paths and request numbers retain their usual colors.

Requests in different exports match if their nonempty request IDs match, or if their nonempty prompt texts and timestamps match exactly. To handle IDs and prompt text rewritten after reopening VS Code, they also match when timestamps are within one minute, recorded model totals match with at least one positive token count, and prompt text similarity is at least 50%. Matching is one-to-one between exports; repeated prompts in the same export are retained. The heuristic can miss duplicates with insufficient metadata or unusually different text, and can occasionally match distinct requests; compare the indicated origins when in doubt. For overlapping exports the one with fewer requests is treated as earlier; ties use filesystem modification time, then input order if unavailable. Overall totals use the earlier copy, not a combination of copies. Exports sharing matched requests are treated as one chat, including transitively; each model's chat count is the number of these chats mentioning it, so a chat using multiple models counts for each one.  
Counts are lower bounds if other chats have missing model data. Prompts, credits, tool calls and thoughts are attributed to the model recorded for a single-model turn; turns with missing or multiple models are shown as unattributed rather than split between models. Missing usage or response data is marked unavailable or partial.  
Unattributed credits and activity sections are omitted when they contain no numeric nonzero values or all recorded values are unavailable.  
Chat and overall summaries replace repeated turn-count partial notes with `*` and print a single legend for the marked values.  
Recorded model names are normalized to lowercase, hyphen-separated labels throughout the output, so display names such as `GPT-6 Luna` group with `gpt-6-luna`. These labels are derived from the export and are not guaranteed to be official model IDs. The request's selected `modelId` is shown only as a fallback when no usage model is named; it is not used to attribute usage, since it can be an automatic selection rather than the model actually used.  
When recorded, `modelConfiguration.tier` is shown as a request tier alongside model information. Chat summaries list the tiers observed in their requests and mark them partial if some requests lack a tier. With `--detailed`, per-model overall tiers use the overall `*` partial legend. The partial count is the number of requests with a recorded nonempty tier out of the total requests in that summary, not the number using a particular tier. A tier applies to the request configuration, not necessarily to each model used in a multi-model request. The script does not infer a reasoning effort from the tier.  
Input(cached)/output token totals use per-request model totals, with cached tokens included in input. Credits are summed from per-request values, not the separately recorded session credit snapshot. End times and spans are estimates using recorded elapsed times and events, and may omit waiting time. System prompt sizes are estimates from context percentages when available. Exports do not provide separate token counts for individual thoughts.

Use `--costs` to show approximate euro values alongside credit amounts, rounded to four decimal places. These estimates assume the export uses AI credits and are not necessarily additional charges: plans can include credits. The estimate uses [GitHub's $0.01 per AI credit](https://docs.github.com/en/copilot/concepts/billing-and-usage/individuals/billing) and the fixed `USD_TO_EUR` constant in the script, based on the [ECB reference rate](https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml) for 2026-12-04 (1 EUR = 1.0801 USD). Update the constant when appropriate; actual exchange rates, taxes, and charges can differ. The conversion does not apply to legacy premium requests.

Run the tests from this directory with `python test_summarize_chat.py`.
