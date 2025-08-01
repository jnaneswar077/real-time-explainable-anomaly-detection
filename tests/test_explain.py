from explain import rule_based_explanation

def test_rule_explanation_normal():
    text = rule_based_explanation({"temperature": False, "pressure": False, "vibration": False}, False, {"temperature":0, "pressure":0, "vibration":0})
    assert "All sensors normal" in text
