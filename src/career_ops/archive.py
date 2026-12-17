"""Immutable frozen Markdown archive of processed job offers for interview prep."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from career_ops.models import OfferData


def archive_offer(
    offer: OfferData,
    archive_dir: Path,
    *,
    archived_at: datetime | None = None,
) -> tuple[Path, bool]:
    """Save an immutable snapshot of the offer in data/archive/<offer_id>.md.

    Returns (archive_path, created_now). If the snapshot already exists, it is NOT
    overwritten so the original job posting remains frozen even if the source changes.
    """
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / f"{offer.offer_id}.md"

    if target.exists():
        return target, False

    ts = (archived_at or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    header_lines = [
        "<!-- career-ops frozen archive: immutable snapshot for interview preparation -->",
        f"<!-- offer_id: {offer.offer_id} -->",
        f"<!-- archived_at: {ts} -->",
        f"<!-- source: {offer.source} -->",
        f"<!-- title: {offer.title} -->",
        f"<!-- company: {offer.company} -->",
        f"<!-- location: {offer.location} -->",
        f"<!-- url: {offer.url} -->",
        "",
    ]
    snapshot_content = "\n".join(header_lines) + offer.raw_text
    if not snapshot_content.endswith("\n"):
        snapshot_content += "\n"

    target.write_text(snapshot_content, encoding="utf-8")
    return target, True
