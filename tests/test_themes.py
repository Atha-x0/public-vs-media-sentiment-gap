from stance_detector import compute_stance_verdict, extract_side_themes


def test_extract_side_themes_returns_exact_quotes_and_caps():
    items = [
        {"id": "1", "platform": "youtube", "stance": "SUPPORTS", "text": "Security audit proved reliability."},
        {"id": "2", "platform": "youtube", "stance": "SUPPORTS", "text": "Independent security audit is strong."},
        {"id": "3", "platform": "youtube", "stance": "SUPPORTS", "text": "Security audit matters most in voting."},
        {"id": "4", "platform": "youtube", "stance": "OPPOSES", "text": "No paper trail means zero trust."},
        {"id": "5", "platform": "youtube", "stance": "OPPOSES", "text": "Paper verification is missing completely."},
    ]
    sup = extract_side_themes(items, "SUPPORTS", max_themes=3, examples_per_theme=2)
    assert len(sup["themes"]) >= 1
    assert sup["themes"][0]["theme"] == "security audit"
    assert sup["themes"][0]["comment_count"] == 3
    assert len(sup["themes"][0]["quotes"]) == 2
    # Must be exact unmodified original comments.
    original_sup_texts = {x["text"] for x in items if x["stance"] == "SUPPORTS"}
    for q in sup["themes"][0]["quotes"]:
        assert q in original_sup_texts

    # When multi-word grouping isn't reliable, fall back to real comments without theme names.
    opp = extract_side_themes(items, "OPPOSES", max_themes=3, examples_per_theme=2)
    assert opp["themes"] == []
    assert len(opp["fallback_examples"]) == 2


def test_extract_side_themes_too_little_data():
    items = [
        {"id": "1", "platform": "youtube", "stance": "SUPPORTS", "text": "Only one comment here."},
    ]
    res = extract_side_themes(items, "SUPPORTS")
    assert res["themes"] == []
    assert "too little data" in res["message"].lower()


def test_compute_stance_verdict_includes_themes():
    items = [
        {"id": "1", "platform": "youtube", "stance": "SUPPORTS", "stance_confidence": 0.8, "text": "Great transparency in voting system"},
        {"id": "2", "platform": "youtube", "stance": "SUPPORTS", "stance_confidence": 0.9, "text": "Strong transparency in voting overall"},
    ]
    verdict = compute_stance_verdict(items, claim="Test claim")
    assert "supports_themes" in verdict
    assert "opposes_themes" in verdict
    assert verdict["supports_themes"]["themes"][0]["theme"] == "transparency voting"
    assert verdict["opposes_themes"]["themes"] == []
