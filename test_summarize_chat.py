import importlib.util
import json
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
from io import StringIO
from pathlib import Path
from unittest.mock import patch


path = Path(__file__).resolve().with_name("summarize.py")
spec = importlib.util.spec_from_file_location("summarize_chat", path)
summarize_chat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarize_chat)


class SummarizeChatTests(unittest.TestCase):
    def render(self, requests, detailed=False, costs=False):
        output = StringIO()
        with redirect_stdout(output):
            summarize_chat.summarize("chat.json", {"requests": requests}, detailed=detailed, costs=costs)
        return output.getvalue()

    def test_cli_sorts_chats_by_requested_metric(self):
        def turn(timestamp, inputs, outputs, credits):
            return {
                "timestamp": timestamp, "copilotCredits": credits, "response": [],
                "modelTotals": [{"model": "alpha", "inputTokens": inputs, "outputTokens": outputs}],
            }

        exports = {
            "a.json": {"requests": [turn(3000, 100, 1, 2)]},
            "b.json": {"requests": [turn(1000, 20, 40, 1), turn(2000, 20, 30, 0.1)]},
            "c.json": {"requests": [turn(None, 1, 200, 3)]},
            "d.json": {"requests": [turn(4000, 500, None, 8), turn(5000, 10, 1, None)]},
            "e.json": {"requests": [{"timestamp": 2500, "response": []}]},
            "f.json": {"requests": [turn(None, 0, 0, 0)]},
        }
        exports["a.json"]["requests"][0]["modelTotals"][0]["cachedTokens"] = 100

        def open_export(path, **kwargs):
            return StringIO(json.dumps(exports[path.name]))

        cases = {
            None: ["a", "b", "c", "d", "e", "f"],
            "name": ["a", "b", "c", "d", "e", "f"],
            "timestamp": ["b", "e", "a", "d", "c", "f"],
            "prompts": ["b", "d", "a", "c", "e", "f"],
            "tokens": ["c", "b", "a", "f", "d", "e"],
            "credits": ["c", "a", "b", "f", "d", "e"],
        }
        inputs = ["f.json", "e.json", "d.json", "c.json", "b.json", "a.json"]
        for sort, expected in cases.items():
            with self.subTest(sort=sort):
                output = StringIO()
                args = ["summarize.py", "--color", "never", "--no-responses"]
                if sort is not None:
                    args += ["--sort-by", sort]
                with patch("sys.argv", args + inputs), patch.object(Path, "open", open_export), redirect_stdout(output):
                    self.assertEqual(summarize_chat.main(), 0)
                self.assertEqual(
                    re.findall(r"^Chat: (.+?)\.json$", output.getvalue(), re.MULTILINE),
                    expected,
                )

    def test_sorting_does_not_change_duplicate_origins_or_overall(self):
        export = {"requests": [{"requestId": "same", "response": []}]}
        outputs = []
        for sort in ("name", "prompts"):
            output = StringIO()
            with patch("sys.argv", ["summarize.py", "--color", "never", "--sort-by", sort,
                                    "later.json", "earlier.json"]), \
                 patch.object(Path, "open", side_effect=lambda *a, **k: StringIO(json.dumps(export))), \
                 patch.object(Path, "stat", side_effect=OSError("unavailable")), redirect_stdout(output):
                self.assertEqual(summarize_chat.main(), 0)
            outputs.append(output.getvalue())
        for text in outputs:
            self.assertIn("[duplicate of later.json, request #1]", text)
        self.assertEqual(outputs[0].split("Overall: ", 1)[1], outputs[1].split("Overall: ", 1)[1])

    def test_usage_models_tools_and_thoughts(self):
        requests = [
            {
                "timestamp": 100000,
                "elapsedMs": 5000,
                "message": {"text": "First prompt"},
                "modelTotals": [
                    {"model": "a", "inputTokens": 100, "outputTokens": 10, "cachedTokens": 60},
                    {"model": "b", "inputTokens": 20, "outputTokens": 3, "cachedTokens": 5},
                ],
                "promptTokens": 200,
                "promptTokenDetails": [{"label": "System prompt", "percentageOfPrompt": 15}],
                "copilotCredits": Decimal("0.125"),
                "sessionCopilotCredits": 99,
                "response": [
                    {"kind": "toolInvocationSerialized", "toolId": "view", "completedAt": 108000,
                     "summary": {"resources": [{"uri": {"path": "/some/file"}}]}},
                    {"kind": "toolInvocationSerialized", "toolId": "bash",
                     "toolSpecificData": {"commandLine": {"original": "python script.py"}}},
                    {"kind": "thinking", "generatedTitle": "Investigating", "value": "thought"},
                ],
            },
            {
                "timestamp": 110000, "elapsedMs": 3000, "message": {"text": "Second prompt"},
                "modelTotals": [{"model": "a", "inputTokens": 10, "outputTokens": 2, "cachedTokens": 4}],
                "copilotCredits": Decimal("0.05"), "response": [],
            },
        ]
        output = self.render(requests, detailed=True)
        self.assertIn("2 prompts; 1 thoughts; 2 tool calls; 130(69)/15 input(cached)/output tokens; 0.175 credits; models: a, b", output)
        self.assertIn("a: 100(60)/10 input(cached)/output tokens", output)
        self.assertIn("System prompt: ≈30 tokens (context estimate)", output)
        self.assertIn("tool[view]: /some/file", output)
        self.assertIn("tool[bash]: python script.py", output)
        self.assertIn("thought: Investigating", output)
        self.assertIn("span 0:00:13", output)
        self.assertEqual(summarize_chat.estimated_end(requests[0]), 108000)

    def test_model_names_are_consistent_across_summaries(self):
        requests = [
            {"modelId": "agent-host-copilotcli:auto",
             "modelTotals": [{"model": "GPT-6 Luna", "inputTokens": 10, "cachedTokens": 2, "outputTokens": 3}],
             "copilotCredits": 1, "response": [{"kind": "toolInvocationSerialized", "toolId": "view"}]},
            {"modelTotals": [{"model": "gpt-6-luna", "inputTokens": 20, "cachedTokens": 4, "outputTokens": 5}],
             "copilotCredits": 2, "response": [{"kind": "thinking"}]},
            {"modelTotals": [
                {"model": "GPT-6 Luna", "inputTokens": 5, "cachedTokens": 1, "outputTokens": 1},
                {"model": "gpt-6-luna", "inputTokens": 5, "cachedTokens": 1, "outputTokens": 1},
            ], "copilotCredits": 3, "response": []},
            {"modelTotals": [
                {"model": "GPT-6 Luna", "inputTokens": 1, "cachedTokens": 0, "outputTokens": 1},
                {"model": "GPT-6.1 Terra", "inputTokens": 2, "cachedTokens": 0, "outputTokens": 1},
            ], "copilotCredits": 4, "response": []},
        ]
        chat = self.render(requests, detailed=True)
        self.assertIn("models: gpt-6-luna, gpt-6.1-terra", chat)
        self.assertNotIn("GPT-6 Luna", chat)
        self.assertNotIn("agent-host-copilotcli:auto", chat)
        self.assertIn("gpt-6.1-terra: 2(0)/1 input(cached)/output tokens", chat)

        output = StringIO()
        with redirect_stdout(output):
            summarize_chat.summarize_overall([requests[:2], requests[2:]], 2, detailed=True)
        overall = re.sub(r" {2,}", " ", output.getvalue())
        self.assertIn("gpt-6-luna: 2 chats; 3 (partial: 3/4 turns) prompts;", overall)
        self.assertIn("41(8)/11 input(cached)/output tokens", overall)
        self.assertIn("gpt-6.1-terra: 1 chats; unavailable prompts;", overall)
        self.assertIn("Unattributed prompts: 1", overall)
        self.assertIn("Tool calls by name: 1 view (partial: 3/4 turns)", overall)
        self.assertNotIn("GPT-6 Luna", overall)

    def test_model_selection_does_not_replace_recorded_usage_model(self):
        self.assertEqual(
            summarize_chat.model_names({"modelId": "agent:auto",
                                        "modelTotals": [{"model": "GPT-6 Luna"}]}),
            ["gpt-6-luna"],
        )
        self.assertEqual(summarize_chat.model_names({"modelId": "agent:auto"}),
                         ["agent:auto (selected)"])
        output = StringIO()
        with redirect_stdout(output):
            summarize_chat.summarize_overall(
                [[{"modelId": "agent:auto", "response": []}]], 1
            )
        self.assertIn("Unattributed prompts: 1", output.getvalue())
        self.assertNotIn("agent:auto:", output.getvalue())

    def test_request_tiers_in_model_summaries(self):
        requests = [
            {"modelId": "agent:auto", "modelConfiguration": {"tier": "balance"},
             "modelTotals": [{"model": "GPT-6 Luna"}], "response": []},
            {"modelConfiguration": {"tier": "speed"},
             "modelTotals": [{"model": "gpt-6-luna"}], "response": []},
            {"modelTotals": [{"model": "gpt-6-luna"}], "response": []},
            {"modelConfiguration": {"tier": "balance"},
             "modelTotals": [{"model": "gpt-6-luna"}, {"model": "other"}], "response": []},
        ]
        output = self.render(requests)
        self.assertIn("models: gpt-6-luna, other (request tiers: balance, speed; partial: 3/4 requests)", output)
        self.assertEqual(output.count("models: gpt-6-luna (request tier: balance)"), 1)
        self.assertIn("models: gpt-6-luna (request tier: speed)", output)
        self.assertIn("models: gpt-6-luna, other (request tier: balance)", output)
        self.assertIn("models: gpt-6-luna\n", output)

        for detailed in (False, True):
            with self.subTest(detailed=detailed):
                overall = StringIO()
                with redirect_stdout(overall):
                    summarize_chat.summarize_overall(
                        [requests[:2], requests[2:]], 2, detailed=detailed
                    )
                text = re.sub(r" {2,}", " ", overall.getvalue())
                if detailed:
                    self.assertIn("gpt-6-luna (request tiers: balance, speed; partial: 3/4 requests):", text)
                    self.assertIn("other (request tier: balance):", text)
                else:
                    self.assertIn("gpt-6-luna:", text)
                    self.assertIn("other:", text)
                    self.assertNotIn("request tier", text)
                self.assertIn("Total activity:", text)
                self.assertIn("4 prompts;", text)

    def test_request_tier_uses_only_valid_recorded_configuration(self):
        for config in (None, {}, {"tier": ""}, {"tier": 1}, "balance"):
            with self.subTest(config=config):
                output = self.render([{"modelConfiguration": config, "response": []}])
                self.assertNotIn("request tier", output)
        output = self.render([{
            "modelId": "agent:auto", "modelConfiguration": {"tier": "balance"},
            "response": [],
        }])
        self.assertIn("models: agent:auto (selected) (request tier: balance)", output)

    def test_chat_activity_totals_with_missing_responses(self):
        cases = (
            ([], "0 thoughts; 0 tool calls"),
            ([{}], "unavailable thoughts; unavailable tool calls"),
            ([{"response": [{"kind": "thinking"}, {"kind": "toolInvocationSerialized"}]}, {}],
             "1 (partial: 1/2 turns) thoughts; 1 (partial: 1/2 turns) tool calls"),
        )
        for requests, expected in cases:
            for color in (False, True):
                with self.subTest(requests=requests, color=color):
                    output = StringIO()
                    with redirect_stdout(output):
                        summarize_chat.summarize("chat.json", {"requests": requests}, color=color, responses=False)
                    raw = output.getvalue()
                    text = re.sub(r"\x1b\[[0-9;]*m", "", raw)
                    header = next(line for line in text.splitlines() if "prompts;" in line)
                    self.assertIn(f"{len(requests)} prompts; {expected};", header)
                    if color:
                        self.assertIn("\x1b[1;32m" + expected.split(" thoughts;")[0] + "\x1b[0m", raw)

    def test_credit_costs_for_requests_and_partial_chat(self):
        requests = [
            {"copilotCredits": Decimal("100"), "response": []},
            {"copilotCredits": 0, "response": []},
            {"response": []},
        ]
        output = self.render(requests, costs=True)
        self.assertIn("100 (partial: 2/3 turns) credits (≈€0.9258 (partial));", output)
        self.assertIn("100 credits (≈€0.9258);", output)
        self.assertIn("0 credits (≈€0.0000);", output)
        self.assertIn("unavailable credits (unavailable);", output)
        self.assertNotIn("€", self.render(requests))
        self.assertEqual(summarize_chat.credit_cost([Decimal("0.000001")]), "≈€0.0000")
        self.assertEqual(summarize_chat.credit_cost([None, True]), "unavailable")
        with patch.object(summarize_chat, "USD_TO_EUR", Decimal("1")):
            self.assertEqual(summarize_chat.credit_cost([Decimal("0.0049")]), "≈€0.0000")
            self.assertEqual(summarize_chat.credit_cost([Decimal("0.0051")]), "≈€0.0001")
            self.assertEqual(summarize_chat.credit_cost([Decimal("0.0049")] * 2), "≈€0.0001")

    def test_cli_costs_flag_and_color(self):
        data = {"requests": [{"copilotCredits": 0.402887, "response": []}]}
        for enabled, color in ((False, "never"), (True, "never"), (True, "always")):
            with self.subTest(enabled=enabled, color=color):
                args = ["summarize.py", "--color", color]
                if enabled:
                    args.append("--costs")
                args.extend(["first.json", "second.json"])
                output = StringIO()
                with patch("sys.argv", args), \
                     patch.object(Path, "open", side_effect=lambda *a, **k: StringIO(json.dumps(data))), \
                     redirect_stdout(output):
                    self.assertEqual(summarize_chat.main(), 0)
                raw = output.getvalue()
                text = re.sub(r"\x1b\[[0-9;]*m", "", raw)
                if enabled:
                    self.assertIn("0.402887 credits (≈€0.0037);", text)
                    self.assertIn("Unattributed credits: 0.805774 (≈€0.0075)", text)
                    self.assertIn("0.805774 credits (≈€0.0075);", text)
                    if color == "always":
                        self.assertIn("(\x1b[1;32m≈€0.0037\x1b[0m)", raw)
                else:
                    self.assertNotIn("€", text)
                    self.assertNotIn(" cost", text)
                    self.assertIn("0.402887 credits;", text)

    def test_cli_detail_flag(self):
        data = {"requests": [{
            "timestamp": 1000, "elapsedMs": 1000, "message": {"text": "My prompt"},
            "modelTotals": [{"model": "a", "inputTokens": 10, "outputTokens": 2, "cachedTokens": 1}],
            "copilotCredits": 0.1,
            "response": [
                {"kind": "toolInvocationSerialized", "toolId": "bash",
                 "toolSpecificData": {"commandLine": {"original": "python script.py"}}},
                {"kind": "thinking", "generatedTitle": "Investigating"},
            ],
        }]}
        for detailed in (False, True):
            with self.subTest(detailed=detailed):
                args = ["summarize.py"] + (["--detailed"] if detailed else []) + ["chat.json"]
                output = StringIO()
                with patch("sys.argv", args), patch.object(Path, "open", return_value=StringIO(json.dumps(data))), redirect_stdout(output):
                    self.assertEqual(summarize_chat.main(), 0)
                text = output.getvalue()
                self.assertNotIn("Overall:", text)
                self.assertEqual("My prompt" in text, detailed)
                self.assertEqual("tool[bash]: python script.py" in text, detailed)
                self.assertIn("1 thoughts; 1 tool calls", text)
                self.assertEqual("1 tool calls: bash 1" in text, detailed)
                self.assertIn("10(1)/2 input(cached)/output tokens", text)
                self.assertEqual("thought: Investigating" in text, detailed)
                self.assertIn(f"1. {summarize_chat.timestamp(1000)} (0:00:01)", text)

    def test_cli_response_toggle_preserves_files_and_overall(self):
        data = {"requests": [{
            "timestamp": 1000, "elapsedMs": 1000, "message": {"text": "My prompt"},
            "modelTotals": [{"model": "alpha", "inputTokens": 10, "outputTokens": 2, "cachedTokens": 1}],
            "copilotCredits": 1,
            "response": [
                {"kind": "toolInvocationSerialized", "toolId": "view",
                 "summary": {"kind": "read", "resources": [{"uri": {"path": "/file"}}]}},
                {"kind": "thinking", "generatedTitle": "My thought"},
            ],
        }]}
        outputs = {}
        for option in ([], ["--no-responses"], ["--no-responses", "--responses"]):
            with self.subTest(option=option):
                output = StringIO()
                args = ["summarize.py", "--color", "never", "--detailed", "--files", "--costs",
                        *option, "first.json", "second.json"]
                with patch("sys.argv", args), \
                     patch.object(Path, "open", side_effect=lambda *a, **k: StringIO(json.dumps(data))), \
                     redirect_stdout(output):
                    self.assertEqual(summarize_chat.main(), 0)
                outputs[tuple(option)] = output.getvalue()

        shown = outputs[()]
        hidden = outputs[("--no-responses",)]
        self.assertEqual(outputs[("--no-responses", "--responses")], shown)
        self.assertIn("My prompt", shown)
        self.assertIn("thought: My thought", shown)
        self.assertNotIn("My prompt", hidden)
        self.assertNotIn("thought: My thought", hidden)
        self.assertNotIn("tool[view]:", hidden)
        self.assertNotIn(f"1. {summarize_chat.timestamp(1000)}", hidden)
        self.assertEqual(hidden.count("Files (recorded resources):\n    R-- /file"), 2)
        self.assertEqual(hidden.count("1 prompts; 1 thoughts; 1 tool calls; 10(1)/2 input(cached)/output tokens; 1 credits (≈€0.0093)"), 2)
        note = "Cached tokens are included in input; thought-token counts are unavailable."
        self.assertEqual(hidden.count(note), 1)
        self.assertTrue(hidden.startswith(note + "\n"))
        self.assertEqual(hidden.split("Overall: ", 1)[1], shown.split("Overall: ", 1)[1])
        self.assertIn("Tool calls by name: 1 view", hidden.split("Overall: ", 1)[1])

    def test_duplicate_matching_requires_evidence_beyond_prompt_text(self):
        first = {
            "requestId": "old", "timestamp": 100000,
            "message": {"text": "Please review this change"},
            "modelTotals": [{"model": "alpha", "inputTokens": 123, "outputTokens": 10}],
        }
        changed = {
            **first, "requestId": "new", "timestamp": 105000,
            "message": {"text": "Please review this change with an attachment"},
        }
        self.assertTrue(summarize_chat.matching_requests(first, changed))
        self.assertTrue(summarize_chat.matching_requests(
            {**first, "modelTotals": [{"model": "GPT-6 Luna", "inputTokens": 123}]},
            {**changed, "modelTotals": [{"model": "gpt-6-luna", "inputTokens": 123}]},
        ))
        self.assertTrue(summarize_chat.matching_requests(
            {"requestId": "same"}, {"requestId": "same"}
        ))
        self.assertFalse(summarize_chat.matching_requests(
            first, {**changed, "modelTotals": [{"model": "alpha", "inputTokens": 124}]}
        ))
        self.assertFalse(summarize_chat.matching_requests(
            first, {**changed, "timestamp": 161000}
        ))
        self.assertFalse(summarize_chat.matching_requests(
            {"timestamp": 100000, "message": {"text": "yes"}},
            {"timestamp": 101000, "message": {"text": "yes"}},
        ))
        self.assertFalse(summarize_chat.matching_requests(
            first, {**changed, "message": {"text": "An unrelated request"}}
        ))

    def test_overlapping_exports_are_deduplicated_in_overall_statistics(self):
        first = {
            "requestId": "stable", "timestamp": 100000,
            "message": {"text": "First prompt"},
            "modelTotals": [{"model": "alpha", "inputTokens": 10, "cachedTokens": 2, "outputTokens": 3}],
            "copilotCredits": 1,
            "response": [{"kind": "toolInvocationSerialized", "toolId": "view"}],
        }
        second = {
            "requestId": "old", "timestamp": 200000,
            "message": {"text": "Please review this change"},
            "modelTotals": [{"model": "alpha", "inputTokens": 20, "cachedTokens": 4, "outputTokens": 5}],
            "copilotCredits": 2, "response": [{"kind": "thinking"}],
        }
        changed = {
            **second, "requestId": "new", "timestamp": 205000,
            "message": {"text": "Please review this change with an attachment"},
        }
        third = {
            "requestId": "third", "timestamp": 300000,
            "message": {"text": "A new prompt"},
            "modelTotals": [{"model": "beta", "inputTokens": 30, "cachedTokens": 6, "outputTokens": 7}],
            "copilotCredits": 3, "response": [],
        }
        exports = {
            "later.json": {"requests": [first, changed, third]},
            "earlier.json": {"requests": [first, second]},
            "copy.json": {"requests": [first, changed, third]},
        }

        def open_export(path, **kwargs):
            return StringIO(json.dumps(exports[path.name]))

        outputs = []
        for option in ("--responses", "--no-responses"):
            output = StringIO()
            with patch("sys.argv", ["summarize.py", "--color", "never", "--detailed",
                                    "--costs", option, *exports]), \
                 patch.object(Path, "open", open_export), redirect_stdout(output):
                self.assertEqual(summarize_chat.main(), 0)
            outputs.append(output.getvalue())
        shown, hidden = outputs
        self.assertIn("2 duplicate requests excluded from overall totals.", shown)
        self.assertIn("3 duplicate requests excluded from overall totals.", shown)
        self.assertEqual(shown.count("duplicate of earlier.json, request #1"), 2)
        self.assertEqual(shown.count("duplicate of earlier.json, request #2"), 2)
        self.assertIn("duplicate of later.json, request #3", shown)
        self.assertIn("[duplicate of earlier.json, requests #1-#2]", hidden)
        self.assertNotIn("\n  1.", hidden)
        overall = re.sub(r" {2,}", " ", shown.split("Overall: 3 files\n", 1)[1])
        self.assertIn("Total activity: 1 chats; 3 prompts; 60(12)/15 input(cached)/output tokens; 6 credits", overall)
        self.assertIn("1 thoughts; 1 tool calls", overall)
        self.assertIn("Tool calls by name: 1 view", overall)
        self.assertEqual(hidden.split("Overall: ", 1)[1], shown.split("Overall: ", 1)[1])

    def test_duplicate_color_and_strikethrough(self):
        requests = [
            {"timestamp": 1000, "elapsedMs": 2000, "response": []},
            {"timestamp": 3000, "elapsedMs": 4000, "response": []},
        ]
        outputs = {}
        for color in (False, True):
            output = StringIO()
            with redirect_stdout(output):
                summarize_chat.summarize(
                    "later.json", {"requests": requests}, color=color,
                    duplicates={1: (Path("earlier.json"), 7)},
                )
            outputs[color] = output.getvalue()
        colored = outputs[True]
        self.assertEqual(re.sub(r"\x1b\[[0-9;]*m", "", colored), outputs[False])
        self.assertIn("\x1b[2m1 duplicate requests excluded from overall totals.\x1b[0m", colored)
        self.assertIn(f"1. \x1b[1;36m{summarize_chat.timestamp(1000)}\x1b[0m "
                      "(\x1b[1;36m0:00:02\x1b[0m)", colored)
        self.assertIn(f"2. \x1b[1;36;9m{summarize_chat.timestamp(3000)}\x1b[0m"
                      "\x1b[9m (\x1b[0m\x1b[1;36;9m0:00:04\x1b[0m\x1b[9m)\x1b[0m",
                      colored)
        self.assertIn("\x1b[2m [duplicate of \x1b[0m"
                      "\x1b[1;34mearlier.json\x1b[0m"
                      "\x1b[2m, request \x1b[0m\x1b[1;32m#7\x1b[0m"
                      "\x1b[2m]\x1b[0m", colored)
        hidden = StringIO()
        with redirect_stdout(hidden):
            summarize_chat.summarize(
                "later.json", {"requests": requests}, color=True, responses=False,
                duplicates={1: (Path("earlier.json"), 7)},
            )
        self.assertIn("\x1b[2m1 duplicate requests excluded from overall totals.\x1b[0m", hidden.getvalue())
        self.assertNotIn("\n  2.", hidden.getvalue())

    def test_duplicate_note_groups_origin_request_ranges(self):
        requests = [{"response": []} for _ in range(6)]
        duplicates = {
            0: (Path("first.json"), 9), 1: (Path("first.json"), 1),
            2: (Path("second.json"), 4), 3: (Path("first.json"), 2),
            4: (Path("first.json"), 7), 5: (Path("first.json"), 8),
        }
        for responses in (False, True):
            output = {}
            for color in (False, True):
                result = StringIO()
                with redirect_stdout(result):
                    summarize_chat.summarize(
                        "later.json", {"requests": requests}, color=color,
                        responses=responses, duplicates=duplicates,
                    )
                output[color] = result.getvalue()
            self.assertEqual(re.sub(r"\x1b\[[0-9;]*m", "", output[True]), output[False])
            self.assertIn(
                "6 duplicate requests excluded from overall totals. "
                "[duplicate of first.json, requests #1-#2, #7-#9; second.json, request #4]",
                output[False],
            )
            self.assertIn("\x1b[1;34mfirst.json\x1b[0m", output[True])
            self.assertIn("\x1b[1;32m#1-#2, #7-#9\x1b[0m", output[True])
            self.assertIn("\x1b[2m [duplicate of \x1b[0m", output[True])

    def test_duplicates_are_one_to_one_and_use_file_time_to_break_ties(self):
        request = {"requestId": "same", "response": []}
        exports = [
            (Path("later.json"), [request, request], 20),
            (Path("earlier.json"), [request, request], 10),
        ]
        duplicates, chats = summarize_chat.deduplicate_chats(exports)
        self.assertEqual(duplicates, [
            {0: (Path("earlier.json"), 1), 1: (Path("earlier.json"), 2)}, {}
        ])
        self.assertEqual(len(chats), 1)
        self.assertEqual(len(chats[0]), 2)

    def test_cli_files_are_per_chat_and_use_recorded_accesses(self):
        def invocation(kind, paths):
            return {
                "kind": "toolInvocationSerialized",
                "summary": {
                    "kind": kind,
                    "resources": [{"uri": {"path": path, "scheme": "file"}} for path in paths],
                },
            }

        exports = {
            "first.json": {"requests": [
                {"response": [
                    invocation("read", ["/a", "/b"]),
                    invocation("edit", ["/a"]),
                    invocation("execute", ["/a"]),
                    invocation("other", ["/unknown"]),
                    {"kind": "externalEdit", "uri": {"path": "/created"}, "editKind": "create"},
                    {"kind": "toolInvocationSerialized", "summary": {
                        "kind": "read", "resources": [
                            {}, {"uri": {"path": "/web", "scheme": "https"}},
                            {"uri": {"path": ""}},
                        ],
                    }},
                    {"kind": "toolInvocationSerialized", "toolId": "bash",
                     "toolSpecificData": {"commandLine": {"original": "cat /not-recorded"}}},
                ]},
                {},
            ]},
            "second.json": {"requests": [{"response": [invocation("read", ["/a"])]}]},
        }

        def open_export(path, **kwargs):
            return StringIO(json.dumps(exports[path.name]))

        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                args = ["summarize.py", "--color", "never"]
                if enabled:
                    args.append("--files")
                args.extend(["first.json", "second.json"])
                output = StringIO()
                with patch("sys.argv", args), patch.object(Path, "open", open_export), redirect_stdout(output):
                    self.assertEqual(summarize_chat.main(), 0)
                first, rest = output.getvalue().split("Chat: second.json")
                second, overall = rest.split("Overall: ")
                if not enabled:
                    self.assertNotIn("Files (recorded resources", output.getvalue())
                    continue
                self.assertIn("Files (recorded resources; partial):", first)
                self.assertIn("    RWX /a\n    R-- /b\n    -W- /created\n    --- /unknown\n", first)
                self.assertIn("Files (recorded resources):\n    R-- /a\n", second)
                self.assertLess(first.index("2. unavailable"), first.index("Files (recorded resources"))
                self.assertLess(second.index("1. unavailable"), second.index("Files (recorded resources"))
                self.assertNotIn("/not-recorded", first)
                self.assertNotIn("/web", first)
                self.assertNotIn("Files (recorded resources", overall)

    def test_files_with_no_recorded_resources(self):
        for requests in (
            [],
            [{"response": []}],
            [{}],
            [{"response": [{"kind": "toolInvocationSerialized", "summary": {
                "kind": "other", "resources": [{"uri": {"path": "/unknown"}}],
            }}]}],
        ):
            with self.subTest(requests=requests):
                output = StringIO()
                with redirect_stdout(output):
                    summarize_chat.summarize("chat.json", {"requests": requests}, files=True)
                self.assertNotIn("Files (recorded resources", output.getvalue())
                self.assertNotIn("/unknown", output.getvalue())

    def test_files_use_deepest_majority_directory(self):
        paths = [
            "/project/src/a.py", "/project/src/b.py", "/project/src/nested/c.py",
            "/project/docs/d.md", "/other/e.txt",
        ]
        requests = [{"response": [{
            "kind": "toolInvocationSerialized",
            "summary": {"kind": "read", "resources": [
                {"uri": {"path": path}} for path in paths
            ]},
        }]}]
        output = StringIO()
        with redirect_stdout(output):
            summarize_chat.summarize("chat.json", {"requests": requests}, files=True)
        self.assertIn(
            "  Files (recorded resources):\n"
            "    Base directory: /project/src\n"
            "    R-- ../../other/e.txt\n"
            "    R-- ../docs/d.md\n"
            "    R-- a.py\n"
            "    R-- b.py\n"
            "    R-- nested/c.py\n",
            output.getvalue(),
        )

    def test_files_without_qualifying_base_keep_paths(self):
        for paths in (
            ["/project/a.py"],
            ["/project/a.py", "/other/b.py"],
            ["/project/a.py", "/project/b.py", "/other/c.py", "/other/d.py"],
            ["/project/a.py", "/project/b.py", "relative/c.py"],
            ["/a.py", "/b.py"],
        ):
            with self.subTest(paths=paths):
                requests = [{"response": [{
                    "kind": "toolInvocationSerialized",
                    "summary": {"kind": "read", "resources": [
                        {"uri": {"path": path}} for path in paths
                    ]},
                }]}]
                output = StringIO()
                with redirect_stdout(output):
                    summarize_chat.summarize("chat.json", {"requests": requests}, files=True)
                self.assertNotIn("Base directory:", output.getvalue())
                for path in paths:
                    self.assertIn(f"    R-- {path}\n", output.getvalue())

    def test_file_access_and_paths_respect_color_mode(self):
        response = [
            {"kind": "toolInvocationSerialized", "summary": {
                "kind": kind, "resources": [{"uri": {"path": "/project/a"}}],
            }}
            for kind in ("read", "edit", "execute")
        ]
        response.extend([
            {"kind": "toolInvocationSerialized", "summary": {
                "kind": "other", "resources": [{"uri": {"path": "/project/b"}}],
            }},
            {"kind": "externalEdit", "uri": {"path": "/other/c"}},
        ])
        data = {"requests": [{"response": response}]}
        outputs = {}
        for color in ("never", "always"):
            output = StringIO()
            with patch("sys.argv", ["summarize.py", "--files", "--color", color, "chat.json"]), \
                 patch.object(Path, "open", return_value=StringIO(json.dumps(data))), redirect_stdout(output):
                self.assertEqual(summarize_chat.main(), 0)
            outputs[color] = output.getvalue()
        colored = outputs["always"]
        self.assertIn("Base directory: \x1b[1;34m/project\x1b[0m", colored)
        self.assertIn(
            "\x1b[32mR\x1b[0m\x1b[33mW\x1b[0m\x1b[31mX\x1b[0m "
            "\x1b[1;34ma\x1b[0m",
            colored,
        )
        self.assertIn("--- \x1b[1;34mb\x1b[0m", colored)
        self.assertIn("-\x1b[33mW\x1b[0m- \x1b[1;34m../other/c\x1b[0m", colored)
        self.assertEqual(re.sub(r"\x1b\[[0-9;]*m", "", colored), outputs["never"])

    def test_cli_color_modes_preserve_output_text(self):
        data = {"requests": [{
            "timestamp": 1000, "elapsedMs": 1000, "message": {"text": "My prompt"},
            "response": [
                {"kind": "toolInvocationSerialized", "toolId": "bash"},
                {"kind": "thinking", "generatedTitle": "Investigating"},
            ],
        }]}
        cases = [
            ([], False, {}, False),
            ([], True, {}, True),
            ([], True, {"NO_COLOR": "1"}, False),
            ([], True, {"NO_COLOR": ""}, True),
            (["--color", "always"], False, {"NO_COLOR": "1"}, True),
            (["--color", "never"], True, {}, False),
        ]
        plain = None
        for options, tty, environment, colored in cases:
            with self.subTest(options=options, tty=tty, environment=environment):
                output = StringIO()
                args = ["summarize.py", "--detailed", *options, "chat.json"]
                with patch("sys.argv", args), patch.dict("os.environ", environment, clear=True), \
                     patch.object(Path, "open", return_value=StringIO(json.dumps(data))), \
                     patch.object(output, "isatty", return_value=tty), redirect_stdout(output):
                    self.assertEqual(summarize_chat.main(), 0)
                text = output.getvalue()
                self.assertEqual("\x1b[" in text, colored)
                stripped = re.sub(r"\x1b\[[0-9;]*m", "", text)
                if plain is None:
                    plain = stripped
                self.assertEqual(stripped, plain)
                if colored:
                    self.assertIn("\x1b[33mtool[bash]:\x1b[0m", text)
                    self.assertIn("\x1b[35mthought:\x1b[0m", text)

    def test_detailed_color_emphasizes_prompt_tool_and_usage(self):
        requests = [{
            "timestamp": 1000, "elapsedMs": 1000, "message": {"text": "My prompt"},
            "modelTotals": [
                {"model": "alpha", "inputTokens": 10, "outputTokens": 2, "cachedTokens": 1},
                {"model": "beta", "inputTokens": 20, "outputTokens": 3, "cachedTokens": 2},
            ],
            "copilotCredits": Decimal("0.125"),
            "promptTokens": 200,
            "promptTokenDetails": [{"label": "System prompt", "percentageOfPrompt": 15}],
            "response": [
                {"kind": "toolInvocationSerialized", "toolId": "bash",
                 "toolSpecificData": {"commandLine": {"original": "python script.py"}}},
                {"kind": "toolInvocationSerialized"},
            ],
        }]
        output = StringIO()
        with redirect_stdout(output):
            summarize_chat.summarize("chat.json", {"requests": requests}, detailed=True, color=True)
        text = output.getvalue()
        self.assertIn("\x1b[3mMy prompt\x1b[0m", text)
        self.assertIn("\x1b[33mtool[bash]:\x1b[0m python script.py", text)
        self.assertIn("\x1b[33mtool[unknown tool]:\x1b[0m", text)
        self.assertEqual(
            text.count("\x1b[1;32m30\x1b[0m(\x1b[1;32m3\x1b[0m)/\x1b[1;32m5\x1b[0m"), 2
        )
        self.assertEqual(text.count("\x1b[1;32m0.125\x1b[0m"), 2)
        self.assertEqual(text.count("\x1b[1;35malpha, beta\x1b[0m"), 2)
        self.assertIn(
            "\x1b[1;35malpha\x1b[0m: \x1b[1;32m10\x1b[0m("
            "\x1b[1;32m1\x1b[0m)/\x1b[1;32m2\x1b[0m",
            text,
        )
        self.assertIn("\x1b[1;32m≈30\x1b[0m tokens", text)
        self.assertIn(
            "\x1b[1;32m0\x1b[0m thoughts; \x1b[1;32m2\x1b[0m tool calls: "
            "bash \x1b[1;32m1\x1b[0m, unknown \x1b[1;32m1\x1b[0m",
            text,
        )
        self.assertIn(
            f"1. \x1b[1;36m{summarize_chat.timestamp(1000)}\x1b[0m"
            " (\x1b[1;36m0:00:01\x1b[0m)",
            text,
        )
        self.assertEqual(re.sub(r"\x1b\[[0-9;]*m", "", text), self.render(requests, detailed=True))

    def test_missing_fields_are_not_reported_as_zero(self):
        requests = [
            {"timestamp": 1000, "elapsedMs": 1000, "message": {"text": "Hi"},
             "modelTotals": [{"model": "a", "inputTokens": 10, "outputTokens": 2, "cachedTokens": 1}],
             "copilotCredits": Decimal("0.1"), "response": []},
            {"message": {"text": "Next"}},
        ]
        for detailed in (False, True):
            with self.subTest(detailed=detailed):
                output = self.render(requests, detailed=detailed)
                self.assertIn("10 (partial: 1/2 turns)(1 (partial: 1/2 turns))/2 (partial: 1/2 turns)", output)
                self.assertIn("0.1 (partial: 1/2 turns) credits", output)
                self.assertIn("estimated end, partial", output)
                self.assertEqual("Tool calls and thoughts: unavailable" in output, detailed)
                self.assertEqual("System prompt: unavailable" in output, detailed)
                self.assertIn("0 thoughts; 0 tool calls", output)
        output = StringIO()
        with redirect_stdout(output):
            summarize_chat.summarize("chat.json", {"requests": requests}, detailed=True, color=True)
        self.assertIn("System prompt: \x1b[2munavailable\x1b[0m", output.getvalue())
        self.assertIn("\x1b[2mTool calls and thoughts: unavailable\x1b[0m", output.getvalue())

    def test_available_system_prompt_shown_without_details(self):
        output = self.render([{
            "promptTokens": 200,
            "promptTokenDetails": [{"label": "System prompt", "percentageOfPrompt": 15}],
            "response": [],
        }])
        self.assertIn("System prompt: ≈30 tokens (context estimate)", output)

    def test_tool_label_with_generic_or_missing_description(self):
        self.assertEqual(
            summarize_chat.tool_description({
                "toolId": "server:tool", "pastTenseMessage": {"value": "Did work"},
            }),
            "tool[server:tool]: Did work",
        )
        self.assertEqual(summarize_chat.tool_description({}), "tool[unknown tool]:")

    def test_multiple_files_overall_model_totals_and_partial_data(self):
        exports = {
            "first.json": {"requests": [
                {"modelTotals": [{"model": "alpha", "inputTokens": 10, "outputTokens": 3, "cachedTokens": 2}],
                 "copilotCredits": 0.1, "response": [
                     {"kind": "toolInvocationSerialized"}, {"kind": "toolInvocationSerialized"},
                     {"kind": "thinking"},
                 ]},
                {"modelTotals": [{"model": "alpha", "inputTokens": 4, "outputTokens": 2, "cachedTokens": 1}],
                 "copilotCredits": 0.2, "response": [{"kind": "thinking"}]},
            ]},
            "second.json": {"requests": [
                {"modelTotals": [
                    {"model": "alpha", "inputTokens": 6, "outputTokens": 1, "cachedTokens": 1},
                    {"model": "beta", "inputTokens": 20, "outputTokens": 4, "cachedTokens": 2},
                 ], "copilotCredits": 0.3, "response": [
                     {"kind": "toolInvocationSerialized"}, {"kind": "thinking"},
                 ]},
                {"copilotCredits": 0.4},
            ]},
        }

        def open_export(path, **kwargs):
            return StringIO(json.dumps(exports[path.name]))

        for color in ("never", "always"):
            with self.subTest(color=color):
                output = StringIO()
                args = ["summarize.py", "--costs", "--color", color, "first.json", "second.json"]
                with patch("sys.argv", args), patch.object(Path, "open", open_export), redirect_stdout(output):
                    self.assertEqual(summarize_chat.main(), 0)
                if color == "always":
                    self.assertIn("\x1b[1;35malpha\x1b[0m:", output.getvalue())
                    self.assertIn("\x1b[1;32m20\x1b[0m(", output.getvalue())
                text = re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue())
                overall = text.split("Overall: 2 files\n", 1)[1]
                rows = [line for line in overall.splitlines() if line.strip().startswith(
                    ("alpha:", "beta:", "Total activity:")
                )]
                self.assertEqual(len(rows), 3)
                for label in ("chats;", "prompts;", "input(cached)/output tokens;", "credits", "thoughts;", "tool calls"):
                    self.assertEqual(len({line.index(label) for line in rows}), 1)
                normalized = re.sub(r" {2,}", " ", overall)
                normalized = re.sub(r"\s*/\s*", "/", normalized)
                normalized = re.sub(r"\(\s+", "(", normalized)
                self.assertIn("Total activity: 2 chats; 4 prompts; 40 (partial: 3/4 turns)(6 (partial: 3/4 turns))/10 (partial: 3/4 turns) input(cached)/output tokens; 1 credits (≈€0.0093); "
                              "3 (partial: 3/4 turns) thoughts; 3 (partial: 3/4 turns) tool calls", normalized)
                self.assertIn("alpha: 2 chats; 2 (partial: 2/3 turns) prompts; 20(4)/6 input(cached)/output tokens; 0.3 (partial: 2/3 turns) credits (≈€0.0028 (partial)); "
                              "2 (partial: 2/3 turns) thoughts; 2 (partial: 2/3 turns) tool calls", normalized)
                self.assertIn("beta: 1 chats; unavailable prompts; 20(2)/4 input(cached)/output tokens; unavailable credits (unavailable); "
                              "unavailable thoughts; unavailable tool calls", normalized)
                self.assertIn("Unattributed prompts: 2 (missing or multiple models)", overall)
                self.assertIn("Unattributed credits: 0.7", overall)
                self.assertIn("Unattributed activity: 1 (partial: 1/2 turns) thoughts; "
                              "1 (partial: 1/2 turns) tool calls", overall)
                self.assertIn("1 turns without model totals", overall)
                self.assertTrue(overall.rstrip().splitlines()[-1].strip().startswith("Total activity:"))

    def test_overall_excludes_failed_files_and_reports_unknown_models(self):
        export = {"requests": [{
            "modelTotals": [{"inputTokens": 5, "outputTokens": 2}],
            "response": [],
        }]}

        def open_export(path, **kwargs):
            if path.name == "missing.json":
                raise OSError("not found")
            return StringIO(json.dumps(export))

        output, errors = StringIO(), StringIO()
        with patch("sys.argv", ["summarize.py", "valid.json", "missing.json"]), \
             patch.object(Path, "open", open_export), redirect_stdout(output), redirect_stderr(errors):
            self.assertEqual(summarize_chat.main(), 1)
        overall = output.getvalue().split("Overall: 1 files (partial: 1/2 files)\n", 1)[1]
        normalized = re.sub(r" {2,}", " ", overall)
        normalized = re.sub(r"\s*/\s*", "/", normalized)
        self.assertIn("(unknown model): 1 chats; unavailable prompts; 5(unavailable)/2 input(cached)/output tokens; unavailable credits", normalized)
        self.assertIn("Unattributed prompts: 1 (missing or multiple models)", overall)
        self.assertIn("Unattributed credits: unavailable", overall)
        self.assertIn("unavailable thoughts; unavailable tool calls", overall)
        self.assertIn("Unattributed activity: 0 thoughts; 0 tool calls", overall)
        self.assertIn("Total activity: 1 chats; 1 prompts; 5(unavailable)/2 input(cached)/output tokens; unavailable credits; 0 thoughts; 0 tool calls", normalized)
        self.assertIn("missing.json: not found", errors.getvalue())

    def test_usage_note_precedes_first_valid_chat_after_failed_inputs(self):
        def open_export(path, **kwargs):
            return StringIO("{}" if path.name == "bad.json" else '{"requests": []}')

        output, errors = StringIO(), StringIO()
        with patch("sys.argv", ["summarize.py", "--color", "never", "bad.json", "valid.json"]), \
             patch.object(Path, "open", open_export), redirect_stdout(output), redirect_stderr(errors):
            self.assertEqual(summarize_chat.main(), 1)
        text = output.getvalue()
        note = "Cached tokens are included in input; thought-token counts are unavailable."
        self.assertTrue(text.startswith(note + "\n"))
        self.assertEqual(text.count(note), 1)
        self.assertIn("Chat: valid.json", text)
        self.assertIn("bad.json:", errors.getvalue())

    def test_detailed_overall_groups_tools_by_model(self):
        exports = {
            "first.json": {"requests": [
                {"modelTotals": [{"model": "alpha"}], "response": [
                    {"kind": "toolInvocationSerialized", "toolId": "view"},
                    {"kind": "toolInvocationSerialized", "toolId": "bash"},
                    {"kind": "toolInvocationSerialized"},
                ]},
                {"modelTotals": [{"model": "beta"}], "response": []},
                {"modelTotals": [{"model": "gamma"}]},
                {"modelTotals": [{}], "response": [
                    {"kind": "toolInvocationSerialized", "toolId": "unattributed"},
                ]},
            ]},
            "second.json": {"requests": [
                {"modelTotals": [{"model": "alpha"}, {"model": "alpha"}], "response": [
                    {"kind": "toolInvocationSerialized", "toolId": "view"},
                ]},
                {"modelTotals": [{"model": "alpha"}]},
                {"modelTotals": [{"model": "alpha"}, {"model": "beta"}], "response": [
                    {"kind": "toolInvocationSerialized", "toolId": "unattributed"},
                ]},
                {"response": [{"kind": "toolInvocationSerialized", "toolId": "unattributed"}]},
            ]},
        }

        def open_export(path, **kwargs):
            return StringIO(json.dumps(exports[path.name]))

        for detailed, color in ((False, "never"), (True, "never"), (True, "always")):
            with self.subTest(detailed=detailed, color=color):
                args = ["summarize.py", "--color", color]
                if detailed:
                    args.append("--detailed")
                args.extend(["first.json", "second.json"])
                output = StringIO()
                with patch("sys.argv", args), patch.object(Path, "open", open_export), redirect_stdout(output):
                    self.assertEqual(summarize_chat.main(), 0)
                raw = output.getvalue().split("Overall: ", 1)[1]
                overall = re.sub(r"\x1b\[[0-9;]*m", "", raw)
                if not detailed:
                    self.assertNotIn("Tool calls by name:", overall)
                    continue
                lines = overall.splitlines()
                for label, expected in (
                    ("alpha:", "2 view, 1 bash, 1 unknown (partial: 2/4 turns)"),
                    ("beta:", "none (partial: 1/2 turns)"),
                    ("gamma:", "unavailable"),
                    ("(unknown model):", "unavailable"),
                ):
                    row = next(i for i, line in enumerate(lines) if line.strip().startswith(label))
                    self.assertEqual(lines[row + 1].strip(), f"Tool calls by name: {expected}")
                self.assertNotIn("unattributed", "\n".join(
                    line for line in lines if "Tool calls by name:" in line
                ))
                if color == "always":
                    self.assertIn("\x1b[1;32m2\x1b[0m \x1b[33mview\x1b[0m", raw)

    def test_overall_credits_for_single_model_turns(self):
        requests = [
            {"modelTotals": [
                {"model": "alpha", "inputTokens": 10, "outputTokens": 2, "cachedTokens": 1},
                {"model": "alpha", "inputTokens": 5, "outputTokens": 1, "cachedTokens": 0},
            ], "copilotCredits": Decimal("0.1"), "response": [
                {"kind": "thinking"}, {"kind": "toolInvocationSerialized"},
            ]},
            {"modelTotals": [{"model": "alpha", "inputTokens": 4, "outputTokens": 2, "cachedTokens": 1}],
             "copilotCredits": Decimal("0.2"), "response": []},
            {"modelTotals": [{"model": "beta", "inputTokens": 20, "outputTokens": 4, "cachedTokens": 2}],
             "copilotCredits": Decimal("0.3"), "response": [{"kind": "toolInvocationSerialized"}]},
        ]
        output = StringIO()
        with redirect_stdout(output):
            summarize_chat.summarize_overall([requests[:2], requests[2:]], 2)
        raw = output.getvalue()
        rows = [line for line in raw.splitlines() if line.strip().startswith(
            ("alpha:", "beta:", "Total activity:")
        )]
        self.assertEqual(len(rows), 3)
        token_columns = [line.split("input(cached)/output tokens", 1)[0] for line in rows]
        self.assertEqual(len({line.index("(") for line in token_columns}), 1)
        self.assertEqual(len({line.index(")") for line in token_columns}), 1)
        self.assertEqual(len({line.index("/") for line in token_columns}), 1)
        text = re.sub(r" {2,}", " ", raw)
        text = re.sub(r"\s*/\s*", "/", text)
        text = re.sub(r"\(\s+", "(", text)
        self.assertIn("alpha: 1 chats; 2 prompts; 19(2)/5 input(cached)/output tokens; 0.3 credits; 1 thoughts; 1 tool calls", text)
        self.assertIn("beta: 1 chats; 1 prompts; 20(2)/4 input(cached)/output tokens; 0.3 credits; 0 thoughts; 1 tool calls", text)
        self.assertIn("Total activity: 2 chats; 3 prompts; 39(4)/9 input(cached)/output tokens; 0.6 credits; 1 thoughts; 2 tool calls", text)
        self.assertNotIn("Unattributed credits", text)
        self.assertNotIn("Unattributed prompts", text)

    def test_prompt_count_does_not_depend_on_response(self):
        requests = [
            {"modelTotals": [{"model": "alpha"}], "response": []},
            {"modelTotals": [{"model": "alpha"}]},
        ]
        output = StringIO()
        with redirect_stdout(output):
            summarize_chat.summarize_overall([requests, []], 2)
        text = re.sub(r" {2,}", " ", output.getvalue())
        self.assertIn("alpha: 1 chats; 2 prompts;", text)
        self.assertIn("0 (partial: 1/2 turns) thoughts", text)

    def test_chat_counts_mark_unknown_model_data_as_lower_bound(self):
        chats = [
            [{"modelTotals": [{"model": "alpha"}]}],
            [{"message": {"text": "No model metadata"}}],
            [],
        ]
        output = StringIO()
        with redirect_stdout(output):
            summarize_chat.summarize_overall(chats, 3)
        text = re.sub(r" {2,}", " ", output.getvalue())
        self.assertIn("alpha: 1 (at least) chats; 1 prompts;", text)
        self.assertIn("Total activity: 3 chats; 2 prompts;", text)

    def test_overall_aligns_credit_decimals_with_partial_and_unavailable_values(self):
        requests = [
            {"modelTotals": [{"model": name}], "copilotCredits": credits, "response": []}
            for name, credits in (
                ("alpha", Decimal("123.4")), ("beta", Decimal("5.6789")),
                ("gamma", Decimal("0.01")), ("delta", Decimal("-0.5")),
                ("epsilon", 11),
            )
        ]
        requests.extend([
            {"modelTotals": [{"model": "alpha"}], "response": []},
            {"modelTotals": [{"model": "zeta"}], "response": []},
        ])
        plain = None
        for color in (False, True):
            with self.subTest(color=color):
                output = StringIO()
                with redirect_stdout(output):
                    summarize_chat.summarize_overall([requests, []], 2, color=color)
                text = re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue())
                if plain is None:
                    plain = text
                self.assertEqual(text, plain)
                rows = [line for line in text.splitlines() if "input(cached)/output tokens;" in line]
                self.assertEqual(len(rows), 7)
                credit_columns = [line.split("input(cached)/output tokens;", 1)[1].split("credits;", 1)[0] + "credits;" for line in rows]
                decimals = [column.index(".") for column in credit_columns if "." in column]
                self.assertEqual(len(decimals), 5)
                self.assertEqual(len(set(decimals)), 1)
                integer_column = next(column for column in credit_columns if "11 " in column)
                self.assertEqual(integer_column.index("11") + 2, decimals[0])
                self.assertEqual(len({column.index("credits;") for column in credit_columns}), 1)
                self.assertIn("123.4 (partial: 1/2 turns)", re.sub(r" {2,}", " ", text))
                self.assertIn("unavailable credits", re.sub(r" {2,}", " ", text))

    def test_empty_and_invalid_exports(self):
        self.assertIn("0 prompts; 0 thoughts; 0 tool calls; unavailable(unavailable)/unavailable", self.render([]))
        with self.assertRaisesRegex(ValueError, "requests array"):
            summarize_chat.summarize("bad.json", {})
        with self.assertRaisesRegex(ValueError, "each request"):
            summarize_chat.summarize("bad.json", {"requests": [None]})


if __name__ == "__main__":
    unittest.main()
