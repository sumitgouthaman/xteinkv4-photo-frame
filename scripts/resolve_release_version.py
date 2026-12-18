#!/usr/bin/env python3
"""Resolve the next semantic release tag and formatted title for GitHub Releases.

Supports:
  - Automatic SemVer assignment starting at v0.1.0 when pushing to `main`
  - Patch (+0.0.1), Minor (`feat:` / `[minor]`), and Major (`BREAKING CHANGE` / `!:` / `[major]`) bumps
  - Idempotent workflow re-runs (reuses an existing vX.Y.Z tag already pointing at GITHUB_SHA)
  - Manual overrides via pushed `v*` git tags or `workflow_dispatch` `version` input
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
from typing import Any

PRODUCT_NAME = "Xteink X4 Photo Frame"
INITIAL_VERSION = (0, 1, 0)
SEMVER_RE = re.compile(r"^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
BREAKING_HEADER_RE = re.compile(r"^[a-zA-Z0-9_-]+(?:\([^)]*\))?!:")
FEAT_HEADER_RE = re.compile(r"^feat(?:\([^)]*\))?:", re.IGNORECASE)


def parse_semver(tag: str) -> tuple[int, int, int] | None:
    m = SEMVER_RE.fullmatch(tag.strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def format_semver(ver: tuple[int, int, int]) -> str:
    return f"v{ver[0]}.{ver[1]}.{ver[2]}"


def normalize_version_input(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned.startswith("v"):
        cleaned = f"v{cleaned}"
    if parse_semver(cleaned) is None:
        raise ValueError(
            f"Invalid semantic version {raw!r}; expected vMAJOR.MINOR.PATCH (e.g. v0.2.0 or v1.0.0)."
        )
    return cleaned


def detect_bump_kind(commit_message: str) -> str:
    msg = commit_message.strip()
    first_line = msg.splitlines()[0].strip() if msg else ""
    lower_msg = msg.lower()

    if (
        "BREAKING CHANGE" in msg
        or "[major]" in lower_msg
        or BREAKING_HEADER_RE.match(first_line) is not None
    ):
        return "major"
    if "[minor]" in lower_msg or FEAT_HEADER_RE.match(first_line) is not None:
        return "minor"
    return "patch"


def bump_semver(ver: tuple[int, int, int], kind: str) -> tuple[int, int, int]:
    major, minor, patch = ver
    if kind == "major":
        return (major + 1, 0, 0)
    if kind == "minor":
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def flatten_ref_items(raw_refs: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_refs, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_refs:
        if isinstance(item, list):
            out.extend(x for x in item if isinstance(x, dict))
        elif isinstance(item, dict):
            out.append(item)
    return out


def format_release_title(tag: str, release_date: str) -> str:
    return f"{PRODUCT_NAME} {tag} ({release_date})"


def resolve_release(
    raw_refs: Any,
    *,
    github_ref: str = "",
    input_version: str = "",
    github_sha: str = "",
    commit_message: str = "",
    release_date: str | None = None,
) -> tuple[str, str, str]:
    """Return `(tag, prev_tag, title)`."""
    if not release_date:
        release_date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

    parsed_tags: list[tuple[tuple[int, int, int], str, str]] = []
    for entry in flatten_ref_items(raw_refs):
        ref = str(entry.get("ref", ""))
        if not ref.startswith("refs/tags/"):
            continue
        tag_name = ref.removeprefix("refs/tags/")
        ver = parse_semver(tag_name)
        if ver is None:
            continue
        obj = entry.get("object") or {}
        sha = str(entry.get("commit_sha") or obj.get("sha") or "")
        parsed_tags.append((ver, tag_name, sha))

    parsed_tags.sort(key=lambda item: item[0])

    if github_ref.startswith("refs/tags/v"):
        chosen_tag = github_ref.removeprefix("refs/tags/")
        chosen_ver = parse_semver(chosen_tag)
    elif input_version.strip():
        chosen_tag = normalize_version_input(input_version)
        chosen_ver = parse_semver(chosen_tag)
    else:
        existing_for_sha = [t for v, t, sha in parsed_tags if github_sha and sha == github_sha]
        if existing_for_sha:
            chosen_tag = existing_for_sha[-1]
            chosen_ver = parse_semver(chosen_tag)
        elif not parsed_tags:
            chosen_ver = INITIAL_VERSION
            chosen_tag = format_semver(chosen_ver)
        else:
            highest_ver = parsed_tags[-1][0]
            chosen_ver = bump_semver(highest_ver, detect_bump_kind(commit_message))
            chosen_tag = format_semver(chosen_ver)

    prev_tag = ""
    if chosen_ver is not None:
        lower_tags = [t for v, t, _ in parsed_tags if v < chosen_ver]
        if lower_tags:
            prev_tag = lower_tags[-1]
    elif parsed_tags:
        prev_tag = parsed_tags[-1][1]

    title = format_release_title(chosen_tag, release_date)
    return chosen_tag, prev_tag, title


def main() -> int:
    refs_json_path = os.environ.get("REFS_JSON_PATH", "")
    if refs_json_path and os.path.isfile(refs_json_path):
        with open(refs_json_path, "r", encoding="utf-8") as f:
            raw_refs = json.load(f)
    else:
        raw_refs = json.loads(os.environ.get("REFS_JSON", "[]"))

    tag, prev_tag, title = resolve_release(
        raw_refs,
        github_ref=os.environ.get("GITHUB_REF", ""),
        input_version=os.environ.get("INPUT_VERSION", ""),
        github_sha=os.environ.get("GITHUB_SHA", ""),
        commit_message=os.environ.get("COMMIT_MESSAGE", ""),
        release_date=os.environ.get("RELEASE_DATE") or None,
    )

    print(f"Resolved release tag:   {tag}")
    print(f"Previous release tag:   {prev_tag or '(none)'}")
    print(f"Formatted release title: {title}")

    github_output = os.environ.get("GITHUB_OUTPUT", "")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as out:
            out.write(f"tag={tag}\n")
            out.write(f"prev_tag={prev_tag}\n")
            out.write(f"title={title}\n")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
