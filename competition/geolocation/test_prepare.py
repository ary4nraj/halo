"""Regression checks for split integrity, sanitation and visual overlap detection."""

import io
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image
from prepare import (
    Frame,
    assign_splits,
    audit,
    contributor_components,
    excluded_creators,
    fingerprints,
    sanitized_image,
    similar,
)


def frame(i, region, longitude):
    return Frame(str(i), "US", region, 0.0, longitude, str(i), f"author-{i}", f"s-{i}")


def test_split_connects_sequence_creator_and_alias():
    rows = [frame(i, f"US/R{i // 20}", i / 10) for i in range(100)]
    baseline = assign_splits(rows, contributor_components(rows), set())
    anchors = [baseline[s]["US"][0] for s in ("train", "dev", "test")]
    aliases = [
        replace(anchors[0], username="bridge"),
        replace(anchors[1], username="BRIDGE"),
        replace(anchors[2], sequence=anchors[1].sequence),
    ]
    rows = [r for r in rows if r not in anchors] + aliases
    allocated = assign_splits(rows, contributor_components(rows), set())
    kept = {s for s, countries in allocated.items() for r in countries["US"] if r in aliases}
    assert len(kept) == 1
    by_split = {s: {r.region for r in countries["US"]} for s, countries in allocated.items()}
    assert not (
        by_split["train"] & by_split["test"]
        or by_split["dev"] & by_split["test"]
        or by_split["train"] & by_split["dev"]
    )


def test_overlay_exclusion_removes_linked_users_and_sequences_before_sampling():
    a, b, c, other = [frame(i, f"US/R{i}", i * 10.0) for i in range(4)]
    rows = [a, replace(b, username=a.username.upper()), replace(c, sequence=b.sequence), other]
    groups = contributor_components(rows)
    controls = [{"source_image_id": a.id, "creator_id": a.creator}]
    blocked = excluded_creators(rows, groups, controls)
    assert blocked == {a.creator, b.creator, c.creator}
    pools = assign_splits(rows, groups, blocked)
    assert [r.id for split in pools.values() for group in split.values() for r in group] == [other.id]


def test_location_metadata_is_removed_and_rights_are_separate():
    im = Image.fromarray(np.random.default_rng(1).integers(0, 256, (40, 80, 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "revealing place name"
    exif[315] = "photographer attribution"
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    data, exact, phash, dhash, notices = sanitized_image(buf.getvalue())
    assert notices == {"315": "photographer attribution"}
    with Image.open(io.BytesIO(data)) as clean:
        assert clean.size == (28, 56)
        assert not clean.getexif()
        assert b"revealing" not in data
        assert fingerprints(clean) == (exact, phash, dhash)


def test_camera_overlay_border_is_excluded_on_all_four_sides():
    image = Image.new("RGB", (100, 80), "red")
    image.paste("black", (15, 12, 85, 68))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    data, *_ = sanitized_image(buf.getvalue())
    with Image.open(io.BytesIO(data)) as clean:
        assert clean.size == (70, 56)
        assert clean.getextrema() == ((0, 0), (0, 0), (0, 0))


def test_near_duplicate_survives_recompression_screen():
    image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (140, 200, 3), dtype=np.uint8))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    with Image.open(io.BytesIO(buf.getvalue())) as decoded:
        a, p1, d1 = fingerprints(image)
        b, p2, d2 = fingerprints(decoded)
    assert a != b
    assert similar(p2, d2, [(p1, d1)])


@pytest.mark.parametrize("attr", ["id", "creator", "username", "sequence", "region"])
def test_serialized_audit_rejects_shared_groups(attr):
    a, b = frame(1, "US/Florida", 0.0), frame(2, "US/California", 30.0)
    with pytest.raises(ValueError, match=f"shared {attr}"):
        audit({"train": [a], "test": [replace(b, **{attr: getattr(a, attr)})]})


def test_geographic_buffer_crosses_the_antimeridian():
    with pytest.raises(ValueError, match="buffer violated"):
        audit({"train": [frame(1, "US/A", 179.995)], "test": [frame(2, "US/B", -179.995)]})
