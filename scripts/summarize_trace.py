#!/usr/bin/env python3
"""
Collapse a verbose `orchestrate observability traces export` JSON dump into a
readable, single-screen digest: a timeline of spans with durations, LLM
token usage, tool activity, and any errors found.

Usage:
    python scripts/summarize_trace.py --trace-id <TRACE_ID>
    python scripts/summarize_trace.py --last 5 --window 30m

--trace-id summarizes one specific trace (what you already know how to get
from `orchestrate observability traces search` or the debug UI).

--last N auto-discovers the N most recent trace IDs by shelling out to
`orchestrate observability traces search` and summarizes each in turn.
--window controls the search time range passed to that command (default 1h).

Requires the `orchestrate` CLI to be on PATH and already authenticated
against the environment you want to query (same as any other `orchestrate`
command — this script doesn't handle auth itself).
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

# Trace IDs are 32 contiguous lowercase hex chars, no dashes — distinct from
# the dashed UUIDs used everywhere else (agent IDs, thread IDs, run IDs),
# so this regex reliably pulls them out of the CLI's formatted table output
# without needing to parse the table structure itself.
TRACE_ID_RE = re.compile(r"\b[0-9a-f]{32}\b")


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def find_recent_trace_ids(window: str, limit: int) -> list[str]:
    result = subprocess.run(
        ["orchestrate", "observability", "traces", "search", "--last", window, "--limit", str(limit)],
        capture_output=True,
        text=True,
    )
    combined = result.stdout + result.stderr
    # dict.fromkeys preserves order while de-duplicating, in case a trace ID
    # legitimately appears twice in the table's wrapped column output.
    return list(dict.fromkeys(TRACE_ID_RE.findall(combined)))[:limit]


def export_trace(trace_id: str) -> list[dict]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["orchestrate", "observability", "traces", "export", "--trace-id", trace_id, "-o", str(tmp_path)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"export failed for {trace_id}:\n{result.stderr}")
        data = json.loads(tmp_path.read_text())
        return data.get("observations", [])
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_tokens(observation: dict) -> int | None:
    # Exact shape of "usage" isn't consistent across observation sources
    # (Langfuse-style vs. LangChain usage_metadata vs. absent entirely), so
    # this tries the common shapes and gives up gracefully rather than
    # crashing on an unfamiliar one.
    usage = observation.get("usage") or {}
    if not isinstance(usage, dict):
        return None
    for key in ("total", "total_tokens", "totalTokens"):
        if isinstance(usage.get(key), int):
            return usage[key]
    input_tok, output_tok = usage.get("input"), usage.get("output")
    if isinstance(input_tok, int) and isinstance(output_tok, int):
        return input_tok + output_tok
    return None


def summarize(observations: list[dict], trace_id: str) -> None:
    if not observations:
        print(f"Trace {trace_id}: no observations returned.")
        return

    timed = [o for o in observations if o.get("startTime")]
    timed.sort(key=lambda o: o["startTime"])
    trace_start = parse_time(timed[0]["startTime"])
    trace_end = max(
        (parse_time(o.get("endTime")) or parse_time(o["startTime"]) for o in timed),
        default=trace_start,
    )
    total_duration = (trace_end - trace_start).total_seconds()

    print(f"\n{'=' * 78}")
    print(f"Trace {trace_id}  —  {len(observations)} spans, {total_duration:.2f}s total")
    print(f"{'=' * 78}")

    llm_generations = 0
    total_tokens = 0
    tool_spans = []
    errors = []

    for obs in timed:
        start = parse_time(obs.get("startTime"))
        end = parse_time(obs.get("endTime")) or start
        offset = (start - trace_start).total_seconds()
        duration = (end - start).total_seconds()

        attrs = ((obs.get("metadata") or {}).get("attributes") or {})
        node_name = attrs.get("langchain.metadata.langgraph_node") or attrs.get("node_name")
        error_type = attrs.get("error.type")

        label = obs.get("name", "?")
        if node_name and node_name not in label:
            label += f"  [node={node_name}]"

        print(f"  +{offset:7.2f}s  ({duration:6.2f}s)  {obs.get('type', '?'):10s}  {label}")

        if error_type:
            errors.append((label, error_type, attrs.get("error.message", "")))

        if obs.get("type") == "GENERATION":
            llm_generations += 1
            tokens = extract_tokens(obs)
            if tokens:
                total_tokens += tokens

        # Confirmed via a real trace: tool calls show up as their own
        # observation type ("TOOL"). Also check the name/node as a fallback
        # in case some other trace shape doesn't tag it that way.
        if obs.get("type") == "TOOL" or "tool" in label.lower() or node_name == "tools":
            tool_spans.append(label)

    print(f"{'-' * 78}")
    print(f"LLM generations : {llm_generations}"
          + (f"  (~{total_tokens} tokens)" if total_tokens else "  (token counts not reported)"))
    print(f"Tool activity   : {len(tool_spans)}" + (f"  ({', '.join(tool_spans)})" if tool_spans else ""))
    if errors:
        print(f"Errors          : {len(errors)}")
        for label, etype, emsg in errors:
            print(f"  - {label}: {etype} {emsg}".rstrip())
    else:
        print("Errors          : none")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace-id", help="Summarize a single trace by ID")
    parser.add_argument("--last", type=int, metavar="N", help="Auto-discover and summarize the N most recent traces")
    parser.add_argument("--window", default="1h", help="Search window for --last, e.g. 30m, 2h, 1d (default: 1h)")
    args = parser.parse_args()

    if not args.trace_id and not args.last:
        parser.error("pass either --trace-id <ID> or --last <N>")

    trace_ids = [args.trace_id] if args.trace_id else find_recent_trace_ids(args.window, args.last)

    if not trace_ids:
        print(f"No traces found in the last {args.window}.", file=sys.stderr)
        sys.exit(1)

    for trace_id in trace_ids:
        summarize(export_trace(trace_id), trace_id)


if __name__ == "__main__":
    main()
