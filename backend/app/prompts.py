"""Turn a project's own labels into the text prompts the model is asked for.

Everything comes from the user's project: label names, their optional prompts,
and the "ignore" prompts for look-alikes. Nothing here knows about any dataset.
"""


def default_prompt(label_name: str) -> str:
    """Used when a label has no prompt of its own: the name itself, in lower case.
    OWLv2 understands plain names, and this stays correct for plurals ("gloves")
    where "a <name>" would not."""
    return label_name.strip().lower()


def effective_prompts(label: dict) -> list[str]:
    return label["prompts"] or [default_prompt(label["name"])]


def build_prompts(labels: list[dict], ignore_prompts: list[str]) -> dict[str, str | None]:
    """Prompt text -> label name, or None for an ignore prompt.

    Ignore prompts come first, so if the same text is also a label's prompt the
    label wins: a project that labels caps must not throw "a cap" away.
    """
    prompts: dict[str, str | None] = {text: None for text in ignore_prompts}
    for label in labels:
        for text in effective_prompts(label):
            prompts[text] = label["name"]
    return prompts


def thresholds(labels: list[dict]) -> dict[str, float]:
    return {label["name"]: label["threshold"] for label in labels}
