#!/usr/bin/env python3
"""Summarize VS Code Copilot JSON chat exports.

Usage: python .ai/summarize.py [--detailed] [--files] [--costs] [--no-responses] [--sort-by {name,timestamp,prompts,tokens,credits}] [--color {auto,always,never}] export.json [export2.json ...]

Use --detailed to include prompt text, individual tool calls and thoughts, and per-model tool counts in the overall summary.
Use --files to list recorded file resources and access per chat.
Use --costs to show approximate euro values for recorded AI credits.
Use --no-responses to hide individual request summaries.
Use --sort-by to order chat exports (default: name).
Colors are enabled on terminals unless NO_COLOR is set; --color overrides this.

Input/output/cached totals come from each request's modelTotals, not promptTokens (a context snapshot). Cached tokens are included in input tokens.
Recorded tiers describe request configuration, not necessarily each model used.
Euro costs estimate the value of AI credits, not necessarily charges.
End times are estimates based on timestamp + elapsedMs and recorded events; elapsedMs need not include all waiting time. System prompt sizes are estimates from the recorded percentage of the prompt snapshot. Exports do not provide per-thought tokens.
"""

import argparse
import json
import os
import posixpath
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path

# ---------------------------------------------------------------------------

USD_PER_CREDIT = Decimal("0.01")
# ECB reference rate, 2026-12-04: 1 EUR = 1.0801 USD.
USD_TO_EUR = Decimal("1") / Decimal("1.0801")

STYLE_NOTE = "2"
STYLE_VALUE = "1;32"
STYLE_PATH = "1;34"
STYLE_TIME = "1;36"
STYLE_MODEL = "1;35"
STYLE_TOOL = "33"
STYLE_THOUGHT = "35"
STYLE_PROMPT = "3"
STYLE_TOTAL = "1"
STYLE_STRIKETHROUGH = "9"
STYLE_READ = "32"
STYLE_WRITE = "33"
STYLE_EXECUTE = "31"

# ---------------------------------------------------------------------------
# Formatting helpers


def styled(text, code, color):
    return f"\033[{code}m{text}\033[0m" if color else text


def number(value):
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def compact(value, limit=180):
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def timestamp(ms):
    if not number(ms):
        return "unavailable"
    try:
        return (
            datetime.fromtimestamp(float(ms) / 1000, timezone.utc)
            .astimezone()
            .strftime("%Y-%m-%d %H:%M:%S %Z")
        )
    except (OverflowError, OSError, ValueError):
        return "unavailable"


def duration(ms):
    if not number(ms) or ms < 0:
        return "unavailable"
    return str(timedelta(seconds=round(ms / 1000)))


def known_numbers(values):
    """Return numeric values while excluding booleans, which are not metrics."""
    return [
        value
        for value in values
        if isinstance(value, (int, float, Decimal))
        and not isinstance(value, bool)
    ]


def has_partial(values):
    """Return whether a value is known for only some of the supplied turns."""
    known = known_numbers(values)
    return bool(known) and len(known) != len(values)


def has_nonzero_known_values(values):
    """Return whether at least one numeric value has a nonzero contribution."""
    known = known_numbers(values)
    return bool(known) and sum(known) != 0


def has_nonzero_activity(activities):
    """Return whether at least one recorded thought or tool count is nonzero."""
    return any(
        number(activity[index]) and activity[index] != 0
        for activity in activities
        for index in (0, 1)
    )


def total(values, compact_partial=False):
    """Format a sum, identifying missing turn values instead of treating them as zero."""
    known = known_numbers(values)
    if not known:
        return "unavailable"
    result = sum(known)
    text = (
        f"{result:,}"
        if isinstance(result, int)
        else f"{result:,.6f}".rstrip("0").rstrip(".")
    )
    if has_partial(values):
        text += "*" if compact_partial else f" (partial: {len(known)}/{len(values)} turns)"
    return text


def credit_cost(values, compact_partial=False):
    """Estimate the euro value of recorded credits, not the amount billed."""
    known = [Decimal(str(value)) for value in values if number(value)]
    if not known:
        return "unavailable"
    amount = sum(known) * USD_PER_CREDIT * USD_TO_EUR
    text = f"{amount:,.4f}"
    partial = has_partial(values)
    if partial:
        text = f"≈€{text}*" if compact_partial else f"≈€{text} (partial)"
    else:
        text = f"≈€{text}"
    return text


def align_credit_values(values):
    """Align decimal points while preserving partial and unavailable values."""
    parts = []
    for value in values:
        amount, separator, suffix = value.partition(" ")
        marker = "*" if amount.endswith("*") else ""
        if marker:
            amount = amount[:-1]
        integer, dot, fraction = amount.partition(".")
        if integer.lstrip("-").replace(",", "").isdigit() and (
            not dot or fraction.isdigit()
        ):
            parts.append((integer, dot + fraction + marker, separator + suffix))
        else:
            parts.append(None)
    left = max((len(part[0]) for part in parts if part is not None), default=0)
    right = max((len(part[1]) for part in parts if part is not None), default=0)
    suffix = max((len(part[2]) for part in parts if part is not None), default=0)
    widest = max(len(value) for value in values)
    left += max(0, widest - left - right - suffix)
    width = left + right + suffix
    return [
        (
            f"{part[0]:>{left}}{part[1]:<{right}}{part[2]:<{suffix}}"
            if part is not None
            else value.rjust(width)
        )
        for value, part in zip(values, parts)
    ]


def request_ranges(numbers):
    ranges = []
    for value in sorted(set(numbers)):
        if ranges and value == ranges[-1][1] + 1:
            ranges[-1][1] = value
        else:
            ranges.append([value, value])
    return ", ".join(
        f"#{start}" if start == end else f"#{start}-#{end}" for start, end in ranges
    )


# ---------------------------------------------------------------------------
# Export metadata


def model_usage(request):
    """Return per-model usage for a turn, or an empty list if unavailable."""
    models = request.get("modelTotals")
    if isinstance(models, list) and models and all(isinstance(m, dict) for m in models):
        return models
    return []


def model_name(model):
    name = model.get("model")
    if not isinstance(name, str) or not name.strip():
        return None
    return "-".join(name.casefold().split())


def model_groups(request):
    groups = defaultdict(list)
    for model in model_usage(request):
        groups[model_name(model)].append(model)
    return groups


def token_values(request, field):
    """Sum a token field across models only when all model values are known."""
    models = model_usage(request)
    values = [model.get(field) for model in models]
    return sum(values) if values and all(number(value) for value in values) else None


def format_tokens(inputs, cached, outputs):
    return f"{inputs}({cached})/{outputs}"


def usage_totals(requests, color=False, compact_partial=False):
    inputs, cached, outputs = [
        styled(
            total(
                [token_values(request, field) for request in requests],
                compact_partial=compact_partial,
            ),
            STYLE_VALUE,
            color,
        )
        for field in ("inputTokens", "cachedTokens", "outputTokens")
    ]
    return format_tokens(inputs, cached, outputs)


def model_names(request):
    names = [name for name in model_groups(request) if name is not None]
    if not names and request.get("modelId"):
        names = [str(request["modelId"]) + " (selected)"]
    return names


def tier_suffix(requests, compact_partial=False):
    tiers = []
    for request in requests:
        config = request.get("modelConfiguration")
        tier = config.get("tier") if isinstance(config, dict) else None
        if isinstance(tier, str) and tier.strip():
            tiers.append(tier.strip())
    if not tiers:
        return ""
    values = sorted(set(tiers))
    label = "request tier" if len(values) == 1 else "request tiers"
    partial = "*" if compact_partial and len(tiers) < len(requests) else ""
    if len(tiers) < len(requests) and not compact_partial:
        partial = f"; partial: {len(tiers)}/{len(requests)} requests"
    return f" ({label}: {', '.join(values)}{partial})"


def message_text(request):
    message = request.get("message")
    if isinstance(message, dict):
        text = message.get("text")
        if isinstance(text, str):
            return text
    return "(message unavailable)"


def export_requests(data):
    if not isinstance(data, dict) or not isinstance(data.get("requests"), list):
        raise ValueError("expected a chat export object with a requests array")
    requests = data["requests"]
    if not all(isinstance(request, dict) for request in requests):
        raise ValueError("each request must be an object")
    return requests


def matching_requests(first, second):
    """Identify a shared turn without relying on prompt text alone."""
    first_id, second_id = first.get("requestId"), second.get("requestId")
    if isinstance(first_id, str) and first_id and first_id == second_id:
        return True
    first_time, second_time = first.get("timestamp"), second.get("timestamp")
    if not number(first_time) or not number(second_time):
        return False
    if abs(first_time - second_time) > 60_000:
        return False
    first_message, second_message = first.get("message"), second.get("message")
    if not isinstance(first_message, dict) or not isinstance(second_message, dict):
        return False
    first_text, second_text = first_message.get("text"), second_message.get("text")
    if not isinstance(first_text, str) or not first_text.strip():
        return False
    if not isinstance(second_text, str) or not second_text.strip():
        return False
    if first_time == second_time and first_text == second_text:
        return True
    models = model_usage(first)
    other_models = model_usage(second)
    if (
        len(models) != len(other_models)
        or any(
            model_name(a) != model_name(b)
            or {k: v for k, v in a.items() if k != "model"}
            != {k: v for k, v in b.items() if k != "model"}
            for a, b in zip(models, other_models)
        )
        or not any(
            number(model.get(field)) and model[field] > 0
            for model in models
            for field in ("inputTokens", "outputTokens", "cachedTokens")
        )
    ):
        return False
    return SequenceMatcher(None, first_text, second_text).ratio() >= 0.5


def deduplicate_chats(exports):
    """Find cross-export duplicates and group exports sharing turns."""
    parents = list(range(len(exports)))
    groups = []
    duplicates = [{} for _ in exports]

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    # A shorter overlapping export is usually an earlier snapshot. Modification
    # time breaks ties; input order is the fallback when it is unavailable.
    order = sorted(
        range(len(exports)),
        key=lambda index: (len(exports[index][1]), exports[index][2], index),
    )
    for chat_index in order:
        used = set()
        requests = exports[chat_index][1]
        # Match stable IDs first so a fuzzy match cannot consume their group.
        for by_id in (True, False):
            for request_index, request in enumerate(requests):
                if request_index in duplicates[chat_index]:
                    continue
                request_id = request.get("requestId")
                for group_index, group in enumerate(groups):
                    if group_index in used:
                        continue
                    members = group["members"]
                    if by_id:
                        match = (
                            isinstance(request_id, str)
                            and bool(request_id)
                            and any(
                                request_id == member.get("requestId")
                                for _, member in members
                            )
                        )
                    else:
                        match = any(
                            matching_requests(request, member) for _, member in members
                        )
                    if match:
                        origin_chat, origin_index = group["origin"]
                        duplicates[chat_index][request_index] = (
                            exports[origin_chat][0],
                            origin_index + 1,
                        )
                        members.append((chat_index, request))
                        used.add(group_index)
                        parents[root(chat_index)] = root(origin_chat)
                        break
        for request_index, request in enumerate(requests):
            if request_index not in duplicates[chat_index]:
                groups.append(
                    {
                        "origin": (chat_index, request_index),
                        "members": [(chat_index, request)],
                    }
                )

    chats = defaultdict(list)
    for index in range(len(exports)):
        chats[root(index)]
    for group in groups:
        origin_chat, _ = group["origin"]
        chats[root(origin_chat)].append(group["members"][0][1])
    return duplicates, list(chats.values())


def system_prompt(request):
    """Estimate system prompt tokens from the recorded context percentage."""
    details = request.get("promptTokenDetails")
    tokens = request.get("promptTokens")
    if not isinstance(details, list) or not number(tokens):
        return None
    for detail in details:
        if isinstance(detail, dict) and detail.get("label") == "System prompt":
            percentage = detail.get("percentageOfPrompt")
            if number(percentage):
                return round(tokens * percentage / 100)
    return None


def tool_description(item, color=False):
    """Prefer a command or resource path to a generic invocation message."""
    name = str(item.get("toolId") or "unknown tool")
    tool = styled(f"tool[{name}]:", STYLE_TOOL, color)
    data = item.get("toolSpecificData")
    if isinstance(data, dict):
        command = data.get("commandLine")
        if isinstance(command, dict) and isinstance(command.get("original"), str):
            return f"{tool} {compact(command['original'])}"
    summary = item.get("summary")
    if isinstance(summary, dict) and isinstance(summary.get("resources"), list):
        paths = []
        for resource in summary["resources"]:
            if isinstance(resource, dict) and isinstance(resource.get("uri"), dict):
                path = resource["uri"].get("path")
                if isinstance(path, str):
                    paths.append(path)
        if paths:
            return f"{tool} {compact(', '.join(paths))}"
    for key in ("pastTenseMessage", "invocationMessage"):
        value = item.get(key)
        if isinstance(value, dict):
            value = value.get("value")
        if isinstance(value, str) and value.strip():
            return f"{tool} {compact(value)}"
    return tool


def tool_counts(items):
    return Counter(str(item.get("toolId") or "unknown") for item in items)


def thought_description(item):
    title = item.get("generatedTitle")
    if not isinstance(title, str) or not title.strip():
        value = item.get("value")
        title = (
            value.splitlines()[0].strip("*# ")
            if isinstance(value, str) and value
            else "(untitled)"
        )
    return compact(title)


def estimated_end(request):
    """Estimate the turn end using elapsed time and later recorded events."""
    start = request.get("timestamp")
    elapsed = request.get("elapsedMs")
    if (
        not isinstance(start, (int, float, Decimal))
        or isinstance(start, bool)
        or not isinstance(elapsed, (int, float, Decimal))
        or isinstance(elapsed, bool)
        or elapsed < 0
    ):
        return None
    end = Decimal(str(start)) + Decimal(str(elapsed))
    response = request.get("response")
    if isinstance(response, list):
        for item in response:
            if not isinstance(item, dict):
                continue
            completed = item.get("completedAt")
            if (
                isinstance(completed, (int, float, Decimal))
                and not isinstance(completed, bool)
            ):
                end = max(end, Decimal(str(completed)))
            started = item.get("reasoningStartedAt")
            reasoning_duration = item.get("reasoningDurationMs")
            if (
                isinstance(started, (int, float, Decimal))
                and not isinstance(started, bool)
            ):
                duration_value = (
                    reasoning_duration
                    if isinstance(reasoning_duration, (int, float, Decimal))
                    and not isinstance(reasoning_duration, bool)
                    and reasoning_duration >= 0
                    else 0
                )
                reasoning_end = Decimal(str(started)) + Decimal(str(duration_value))
                end = max(end, reasoning_end)
    return end


def file_accesses(requests):
    """Collect recorded file resources, without guessing from terminal commands."""
    accesses = defaultdict(set)
    for request in requests:
        response = request.get("response")
        if not isinstance(response, list):
            continue
        for item in response:
            if not isinstance(item, dict):
                continue
            if item.get("kind") == "externalEdit":
                resources = [{"uri": item.get("uri")}]
                access = "W"
            elif item.get("kind") == "toolInvocationSerialized":
                summary = item.get("summary")
                if not isinstance(summary, dict):
                    continue
                resources = summary.get("resources")
                access = next(
                    (
                        flag
                        for kind, flag in (
                            ("read", "R"),
                            ("edit", "W"),
                            ("execute", "X"),
                        )
                        if summary.get("kind") == kind
                    ),
                    None,
                )
            else:
                continue
            if not isinstance(resources, list):
                continue
            for resource in resources:
                uri = resource.get("uri") if isinstance(resource, dict) else None
                if not isinstance(uri, dict):
                    continue
                path = uri.get("path")
                scheme = uri.get("scheme")
                if (
                    not isinstance(path, str)
                    or not path
                    or scheme
                    not in (None, "file", "vscode-remote", "vscode-agent-host")
                ):
                    continue
                flags = accesses[path]
                if access:
                    flags.add(access)
    return accesses


def file_base_dir(paths):
    """Find the deepest non-root directory containing a majority of paths."""
    if len(paths) < 2 or not all(posixpath.isabs(path) for path in paths):
        return None
    counts = Counter()
    for path in paths:
        directory = posixpath.dirname(posixpath.normpath(path))
        while directory and directory != posixpath.dirname(directory):
            counts[directory] += 1
            directory = posixpath.dirname(directory)
    candidates = [
        directory for directory, count in counts.items() if count > len(paths) / 2
    ]
    return max(candidates, key=lambda directory: directory.count("/"), default=None)


# ---------------------------------------------------------------------------
# Summary rendering


def cost_suffix(cost, color):
    return f" ({styled(cost, STYLE_VALUE, color)})" if cost else ""


def usage_description(requests, credits, models, color, costs=False, compact_partial=False):
    """Emphasize usage values separately from their labels."""
    tokens = usage_totals(requests, color, compact_partial=compact_partial)
    credits = styled(credits, STYLE_VALUE, color)
    cost = credit_cost(
        [r.get("copilotCredits") for r in requests],
        compact_partial=compact_partial,
    ) if costs else ""
    models = styled(
        (", ".join(models) or "unavailable")
        + tier_suffix(requests, compact_partial=compact_partial),
        STYLE_MODEL,
        color,
    )
    return f"{tokens} input(cached)/output tokens; {credits} credits{cost_suffix(cost, color)}; models: {models}"


def render_request(index, request, detailed, color=False, costs=False, duplicate=None):
    """Print one prompt's usage and optionally its prompt, tools, and thoughts."""
    responses = request.get("response")
    responses_available = isinstance(responses, list)
    responses = responses if responses_available else []
    tools = [
        item
        for item in responses
        if isinstance(item, dict) and item.get("kind") == "toolInvocationSerialized"
    ]
    thoughts = [
        item
        for item in responses
        if isinstance(item, dict) and item.get("kind") == "thinking"
    ]

    time_style = (
        f"{STYLE_TIME};{STYLE_STRIKETHROUGH}" if duplicate is not None else STYLE_TIME
    )
    punctuation_style = STYLE_STRIKETHROUGH if duplicate is not None else ""
    heading = (
        f"{index}. {styled(timestamp(request.get('timestamp')), time_style, color)}"
        f"{styled(' (', punctuation_style, color and duplicate is not None)}"
        f"{styled(duration(request.get('elapsedMs')), time_style, color)}"
        f"{styled(')', punctuation_style, color and duplicate is not None)}"
    )
    if duplicate is not None:
        origin, origin_index = duplicate
        heading += (
            f"{styled(' [duplicate of ', STYLE_NOTE, color)}"
            f"{styled(str(origin), STYLE_PATH, color)}"
            f"{styled(', request ', STYLE_NOTE, color)}"
            f"{styled(f'#{origin_index}', STYLE_VALUE, color)}"
            f"{styled(']', STYLE_NOTE, color)}"
        )
    print(f"\n  {heading}")
    if detailed:
        print(f"     {styled(compact(message_text(request)), STYLE_PROMPT, color)}")
    statistics = usage_description(
        [request],
        total([request.get("copilotCredits")], compact_partial=True),
        model_names(request),
        color,
        costs,
        compact_partial=True,
    )
    print(f"     {statistics}")
    if len(model_usage(request)) > 1:
        for name, entries in model_groups(request).items():
            label = styled(
                (name or "unknown")
                + tier_suffix([request], compact_partial=True),
                STYLE_MODEL,
                color,
            )
            tokens = usage_totals(
                [{"modelTotals": entries}], color, compact_partial=True
            )
            print(f"       {label}: {tokens} input(cached)/output tokens")
    system = system_prompt(request)
    if detailed or system is not None:
        system_text = (
            f"{styled(f'≈{system:,}', STYLE_VALUE, color)} tokens (context estimate)"
            if system is not None
            else styled("unavailable", STYLE_NOTE, color)
        )
        print(f"     System prompt: {system_text}")

    # A missing response cannot be counted as zero tool calls or thoughts.
    if not responses_available:
        if detailed:
            print(
                f"     {styled('Tool calls and thoughts: unavailable', STYLE_NOTE, color)}"
            )
        return
    counts = tool_counts(tools)
    breakdown = (
        ", ".join(
            f"{name} {styled(count, STYLE_VALUE, color)}"
            for name, count in counts.most_common()
        )
        if detailed
        else None
    )
    print(
        f"     {styled(len(thoughts), STYLE_VALUE, color)} thoughts;"
        f" {styled(len(tools), STYLE_VALUE, color)} tool calls{': ' + breakdown if breakdown else ''}"
    )
    if detailed:
        for item in tools:
            print(f"       {tool_description(item, color)}")
        for item in thoughts:
            print(
                f"       {styled('thought:', STYLE_THOUGHT, color)} {thought_description(item)}"
            )


def chat_summary_has_partial_data(requests):
    """Return whether a chat summary has a metric with missing turn values."""
    if any(
        has_partial([token_values(request, field) for request in requests])
        for field in ("inputTokens", "cachedTokens", "outputTokens")
    ):
        return True
    if has_partial([request.get("copilotCredits") for request in requests]):
        return True
    activities = [activity_counts(request) for request in requests]
    if any(
        has_partial([activity[index] for activity in activities])
        for index in (0, 1)
    ):
        return True
    tiers = []
    for request in requests:
        config = request.get("modelConfiguration")
        tier = config.get("tier") if isinstance(config, dict) else None
        if isinstance(tier, str) and tier.strip():
            tiers.append(tier)
    return bool(tiers) and len(tiers) != len(requests)


def summarize(
    path,
    data,
    detailed=False,
    color=False,
    files=False,
    costs=False,
    responses=True,
    show_note=True,
    duplicates=None,
    partial_legend=None,
):
    """Validate an export and print its session and per-prompt summaries."""
    requests = export_requests(data)
    if partial_legend is None:
        partial_legend = chat_summary_has_partial_data(requests)

    starts = [r.get("timestamp") for r in requests]
    ends = [end for r in requests if (end := estimated_end(r)) is not None]
    known_starts = [s for s in starts if number(s)]
    start = min(known_starts) if known_starts else None
    end = max(ends) if ends else None
    timing_partial = len(known_starts) != len(requests) or len(ends) != len(requests)
    models = sorted({name for r in requests for name in model_names(r)})
    # Per-turn credits differ from the separately recorded session snapshot.
    credits = total(
        [r.get("copilotCredits") for r in requests], compact_partial=True
    )
    if show_note:
        print(
            styled(
                "Cached tokens are included in input; thought-token counts are unavailable.",
                STYLE_NOTE,
                color,
            )
        )
        print()
    if partial_legend:
        print(
            styled(
                "* = partial turn data (at least one turn is missing a value for this metric).",
                STYLE_NOTE,
                color,
            )
        )
        print()
    print("Chat:", styled(f"{path}", STYLE_PATH, color))
    span = end - start if end is not None and start is not None else None
    print(
        f"  {styled(timestamp(start), STYLE_TIME, color)} -- {styled(timestamp(end), STYLE_TIME, color)} (estimated end"
        f"{', partial' if timing_partial else ''}); span {styled(duration(span), STYLE_TIME, color)}"
    )
    statistics = usage_description(
        requests, credits, models, color, costs, compact_partial=True
    )
    activity = activity_description(
        [activity_counts(request) for request in requests],
        color,
        compact_partial=True,
    )
    print(
        f"  {styled(len(requests), STYLE_VALUE, color)} prompts; {activity}; {statistics}"
    )
    if duplicates:
        note = f"{len(duplicates)} duplicate requests excluded from overall totals."
        origins = defaultdict(list)
        for origin, origin_index in duplicates.values():
            origins[origin].append(origin_index)
        details = []
        for origin, indices in sorted(origins.items(), key=lambda item: str(item[0])):
            label = "request" if len(indices) == 1 else "requests"
            details.append(
                f"{styled(str(origin), STYLE_PATH, color)}"
                f"{styled(f', {label} ', STYLE_NOTE, color)}"
                f"{styled(request_ranges(indices), STYLE_VALUE, color)}"
            )
        separator = styled("; ", STYLE_NOTE, color)
        print(
            f"  {styled(note, STYLE_NOTE, color)}"
            f"{styled(' [duplicate of ', STYLE_NOTE, color)}"
            f"{separator.join(details)}{styled(']', STYLE_NOTE, color)}"
        )
    if responses:
        for index, request in enumerate(requests, 1):
            duplicate = duplicates.get(index - 1) if duplicates else None
            render_request(index, request, detailed, color, costs, duplicate)

    if files:
        accesses = file_accesses(requests)
        if any(accesses.values()):
            partial = any(
                not isinstance(request.get("response"), list) for request in requests
            )
            print(f"\n  Files (recorded resources{'; partial' if partial else ''}):")
            base = file_base_dir(accesses)
            if base:
                print(f"    Base directory: {styled(base, STYLE_PATH, color)}")
            for file_path, flags in sorted(accesses.items()):
                access = "".join(
                    styled(flag, code, color) if flag in flags else "-"
                    for flag, code in (
                        ("R", STYLE_READ),
                        ("W", STYLE_WRITE),
                        ("X", STYLE_EXECUTE),
                    )
                )
                display_path = posixpath.relpath(file_path, base) if base else file_path
                print(f"    {access} {styled(display_path, STYLE_PATH, color)}")


def activity_counts(request):
    """Return thought and tool counts, or missing values if no response was recorded."""
    response = request.get("response")
    if not isinstance(response, list):
        return None, None
    return tuple(
        sum(isinstance(item, dict) and item.get("kind") == kind for item in response)
        for kind in ("thinking", "toolInvocationSerialized")
    )


def activity_totals(activities, compact_partial=False):
    thoughts = (
        total(
            [activity[0] for activity in activities],
            compact_partial=compact_partial,
        )
        if activities
        else "0"
    )
    tools = (
        total(
            [activity[1] for activity in activities],
            compact_partial=compact_partial,
        )
        if activities
        else "0"
    )
    return thoughts, tools


def activity_description(activities, color, compact_partial=False):
    thoughts, tools = activity_totals(
        activities, compact_partial=compact_partial
    )
    return f"{styled(thoughts, STYLE_VALUE, color)} thoughts; {styled(tools, STYLE_VALUE, color)} tool calls"


def summarize_overall(
    chats,
    files_requested,
    color=False,
    detailed=False,
    costs=False,
    file_count=None,
    show_partial_legend=True,
):
    """Combine exports, attributing prompts, credits and activity to unambiguous models."""
    files_read = len(chats) if file_count is None else file_count
    requests = [request for chat in chats for request in chat]
    header = f"{files_read} files"
    if files_read != files_requested:
        header += f" (partial: {files_read}/{files_requested} files)"
    print("Overall:", styled(header, STYLE_PATH, color))
    model_requests = defaultdict(list)
    model_prompts = defaultdict(list)
    model_credits = defaultdict(list)
    model_activity = defaultdict(list)
    model_tools = defaultdict(Counter)
    unattributed_credits = []
    unattributed_activity = []
    missing_models = 0
    chat_models = []
    for chat in chats:
        names = set()
        incomplete = False
        for request in chat:
            models = model_usage(request)
            if not models:
                incomplete = True
            for name in model_groups(request):
                names.add(name)
                if name is None:
                    incomplete = True
        chat_models.append((names, incomplete))

    for request in requests:
        activity = activity_counts(request)
        models = model_usage(request)
        if not models:
            missing_models += 1
            unattributed_credits.append(request.get("copilotCredits"))
            unattributed_activity.append(activity)
            continue
        groups = model_groups(request)
        attributable = len(groups) == 1 and None not in groups
        if not attributable:
            unattributed_credits.append(request.get("copilotCredits"))
            unattributed_activity.append(activity)
        for name, entries in groups.items():
            model_requests[name].append(
                {
                    "modelTotals": entries,
                    "modelConfiguration": request.get("modelConfiguration"),
                }
            )
            model_prompts[name].append(1 if attributable else None)
            model_credits[name].append(
                request.get("copilotCredits") if attributable else None
            )
            model_activity[name].append(activity if attributable else (None, None))
            if detailed and attributable and isinstance(request.get("response"), list):
                model_tools[name].update(
                    tool_counts(
                        item
                        for item in request["response"]
                        if isinstance(item, dict)
                        and item.get("kind") == "toolInvocationSerialized"
                    )
                )

    if missing_models:
        print(
            f"  Per-model totals may be incomplete: {missing_models} turns without model totals."
        )
    if unattributed_credits:
        unattributed_cost = (
            credit_cost(unattributed_credits, compact_partial=True) if costs else ""
        )
        print(
            f"  Unattributed prompts: {styled(len(unattributed_credits), STYLE_VALUE, color)} (missing or multiple models)"
        )
        if has_nonzero_known_values(unattributed_credits):
            print(
                f"  Unattributed credits: {styled(total(unattributed_credits, compact_partial=True), STYLE_VALUE, color)}"
                f"{cost_suffix(unattributed_cost, color)}"
                " (missing or multiple models)"
            )
        if has_nonzero_activity(unattributed_activity):
            print(
                f"  Unattributed activity: {activity_description(unattributed_activity, color, compact_partial=True)}"
            )

    rows = []
    model_names_sorted = sorted(
        model_requests, key=lambda value: (value is None, value or "")
    )
    for name in model_names_sorted:
        thoughts, tools = activity_totals(
            model_activity[name], compact_partial=True
        )
        chat_count = str(sum(name in names for names, _ in chat_models))
        if any(incomplete and name not in names for names, incomplete in chat_models):
            chat_count += " (at least)"
        rows.append(
            (
                (name if name is not None else "(unknown model)")
                + (
                    tier_suffix(model_requests[name], compact_partial=True)
                    if detailed
                    else ""
                ),
                chat_count,
                total(model_prompts[name], compact_partial=True),
                model_requests[name],
                model_credits[name],
                thoughts,
                tools,
            )
        )
    thoughts, tools = activity_totals(
        [activity_counts(request) for request in requests],
        compact_partial=True,
    )
    rows.append(
        (
            "Total activity",
            str(len(chats)),
            str(len(requests)),
            requests,
            [request.get("copilotCredits") for request in requests],
            thoughts,
            tools,
        )
    )
    fields = ("inputTokens", "outputTokens", "cachedTokens")
    render_rows = [
        (
            label,
            chat_count,
            prompts,
            *(
                total(
                    [token_values(turn, field) for turn in turns],
                    compact_partial=True,
                )
                for field in fields
            ),
            total(credits, compact_partial=True),
            thoughts,
            tools,
            credit_cost(credits, compact_partial=True) if costs else "",
        )
        for label, chat_count, prompts, turns, credits, thoughts, tools in rows
    ]
    partial_present = any("*" in str(value) for row in render_rows for value in row)
    if unattributed_credits:
        partial_present = partial_present or has_partial(unattributed_credits)
    if detailed:
        for name in model_names_sorted:
            activities = model_activity[name]
            known = sum(activity[1] is not None for activity in activities)
            if known and known != len(activities):
                partial_present = True
    credit_cells = align_credit_values([row[6] for row in render_rows])
    widths = [max(len(value) for value in column) for column in zip(*render_rows)]

    def aligned(value, width, rendered):
        return " " * (width - len(value)) + rendered

    if partial_present and show_partial_legend:
        print(
            f"  {styled('* = partial turn data (at least one turn is missing a value for this metric).', STYLE_NOTE, color)}"
        )
    for index, (
        label,
        chat_count,
        prompts,
        inputs,
        outputs,
        cached,
        credits,
        thoughts,
        tools,
        cost,
    ) in enumerate(render_rows):
        model = styled(
            label, STYLE_TOTAL if index == len(render_rows) - 1 else STYLE_MODEL, color
        )
        tokens = format_tokens(
            aligned(inputs, widths[3], styled(inputs, STYLE_VALUE, color)),
            aligned(cached, widths[5], styled(cached, STYLE_VALUE, color)),
            aligned(outputs, widths[4], styled(outputs, STYLE_VALUE, color)),
        )
        print(
            f"  {model}:{' ' * (widths[0] - len(label))}"
            f" {aligned(chat_count, widths[1], styled(chat_count, STYLE_VALUE, color))} chats;"
            f" {aligned(prompts, widths[2], styled(prompts, STYLE_VALUE, color))} prompts;"
            f" {tokens} input(cached)/output tokens;"
            f" {styled(credit_cells[index], STYLE_VALUE, color)} credits{cost_suffix(cost, color)};"
            f"{' ' * (widths[9] - len(cost))}"
            f" {aligned(thoughts, widths[7], styled(thoughts, STYLE_VALUE, color))} thoughts;"
            f" {aligned(tools, widths[8], styled(tools, STYLE_VALUE, color))} tool calls"
        )
        if detailed and index < len(render_rows) - 1:
            name = model_names_sorted[index]
            activities = model_activity[name]
            known = sum(activity[1] is not None for activity in activities)
            if known:
                counts = model_tools[name].most_common()
                breakdown = (
                    ", ".join(
                        f"{styled(count, STYLE_VALUE, color)} {styled(tool, STYLE_TOOL, color)}"
                        for tool, count in counts
                    )
                    or "none"
                )
                if known != len(activities):
                    breakdown += "*"
            else:
                breakdown = "unavailable"
            print(f"    Tool calls by name: {breakdown}")


# ---------------------------------------------------------------------------
# Command-line interface


def chat_sort_key(export, sort_by):
    path, requests, _ = export
    name = (path.name.casefold(), str(path).casefold(), str(path))
    if sort_by == "name":
        return name
    if sort_by == "prompts":
        return (-len(requests), *name)
    if sort_by == "timestamp":
        starts = [request.get("timestamp") for request in requests]
        known = known_numbers(starts)
        return (not known, min(known) if known else 0, *name)
    if sort_by == "tokens":
        values = [
            token_values(request, field)
            for request in requests
            for field in ("inputTokens", "outputTokens")
        ]
    else:
        values = [request.get("copilotCredits") for request in requests]
    known = known_numbers(values)
    if not known:
        return (2, 0, *name)
    return (0 if len(known) == len(values) else 1, -sum(known), *name)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="show prompt text, individual tool calls and per-model tool counts",
    )
    parser.add_argument(
        "--files",
        action="store_true",
        help="show recorded file resources and read/write/execute access per chat",
    )
    parser.add_argument(
        "--costs",
        action="store_true",
        help="show approximate euro values for recorded AI credits",
    )
    parser.add_argument(
        "--responses",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="show individual request summaries (default: enabled)",
    )
    parser.add_argument(
        "--sort-by",
        choices=("name", "timestamp", "prompts", "tokens", "credits"),
        default="name",
        help="sort chats by name (default), start time, or descending prompts, tokens or credits",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="color output on a terminal (default: auto; respects NO_COLOR)",
    )
    parser.add_argument(
        "inputs", nargs="+", type=Path, help="VS Code JSON chat export files"
    )
    args = parser.parse_args()
    color = args.color == "always" or (
        args.color == "auto" and sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    )
    failed = False
    exports = []
    for path in args.inputs:
        try:
            with path.open(encoding="utf-8-sig") as source:
                data = json.load(source, parse_float=Decimal)
            requests = export_requests(data)
            try:
                modified = path.stat().st_mtime
            except OSError:
                modified = float("inf")
            exports.append((path, requests, modified))
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            failed = True
    duplicates, chats = deduplicate_chats(exports)
    order = sorted(
        range(len(exports)),
        key=lambda index: chat_sort_key(exports[index], args.sort_by),
    )
    first_partial_output = next(
        (
            output_index
            for output_index, index in enumerate(order)
            if chat_summary_has_partial_data(exports[index][1])
        ),
        None,
    )
    any_chat_partial = first_partial_output is not None
    for output_index, index in enumerate(order):
        path, requests, _ = exports[index]
        if output_index:
            print()
        summarize(
            path,
            {"requests": requests},
            detailed=args.detailed,
            color=color,
            files=args.files,
            costs=args.costs,
            responses=args.responses,
            show_note=output_index == 0,
            duplicates=duplicates[index],
            partial_legend=output_index == first_partial_output,
        )
    model_names_in_exports = {
        name
        for chat in chats
        for request in chat
        for name in model_names(request)
    }
    if len(args.inputs) > 1 or len(model_names_in_exports) > 1:
        print()
        summarize_overall(
            chats,
            len(args.inputs),
            color=color,
            detailed=args.detailed,
            costs=args.costs,
            file_count=len(exports),
            show_partial_legend=not any_chat_partial,
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
