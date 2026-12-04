"""Map BFCL's single-turn and multi-step result shapes to ordered events."""

from typing import Any


def messages(value: Any, step: int | None = None) -> list[dict[str, Any]]:
    """Normalize saved chat records for display.

    Args:
        value: One message or a list of messages.
        step: Model step to associate with these events.

    Returns:
        Message events in their original order.
    """
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    return [{**item, "step": step} for item in value if isinstance(item, dict)]


def timeline(record: dict[str, Any] | None, question: Any, parsed: Any = None) -> list[list[dict[str, Any]]]:
    """Reconstruct the timeline from saved BFCL output.

    Args:
        record: Raw inference result for the case.
        question: Dataset question used when the run has no prompt trace.
        parsed: Stored parsed tool calls, if available.

    Returns:
        One list of events for each conversation turn.
    """
    if record is None:
        return []
    log = record.get("inference_log") or []
    output = record.get("result")
    turns = []
    pending = []
    for entry in log:
        if isinstance(entry, dict) and "begin_of_turn_query" in entry:
            events = [*pending, *messages(entry["begin_of_turn_query"])]
            pending = []
            for key, items in entry.items():
                if key.startswith("step_") and key[5:].isdigit():
                    events.extend(messages(items, int(key[5:])))
            turns.append(events)
        else:
            pending.extend(messages(entry))
    if turns:
        turns[-1].extend(pending)
        return turns

    if isinstance(output, list) and output and all(isinstance(turn, list) for turn in output):
        reasoning = record.get("reasoning_content")
        for turn, replies in enumerate(output):
            events = messages(question[turn]) if isinstance(question, list) and turn < len(question) else []
            for step, reply in enumerate(replies):
                event = {"role": "assistant", "step": step, "content": reply}
                if (
                    isinstance(reasoning, list)
                    and turn < len(reasoning)
                    and isinstance(reasoning[turn], list)
                    and step < len(reasoning[turn])
                ):
                    event["reasoning_content"] = reasoning[turn][step]
                events.append(event)
            turns.append(events)
        turns[0].extend(pending)
        return turns

    if isinstance(question, list) and question and isinstance(question[0], list):
        events = messages(question[0])
    else:
        events = messages(question)
    for event in events:
        event["origin"] = "dataset"
    events.extend(pending)
    if "traceback" in record:
        events.append({"role": "inference_error", "content": output})
    elif "result" in record:
        events.append(
            {
                "role": "assistant",
                "step": 0,
                "content": output,
                "reasoning_content": record.get("reasoning_content"),
            }
        )
        if parsed:
            events.append({"role": "tool_call", "step": 0, "content": parsed})
    return [events] if events else []
