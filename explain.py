from typing import Dict

def rule_based_explanation(sensor_flags: Dict[str, bool], iso_anomaly: bool, z_scores):
    reasons = []
    if sensor_flags.get("temperature"):
        reasons.append(f"Temperature anomaly (z={z_scores['temperature']:.2f})")
    if sensor_flags.get("pressure"):
        reasons.append(f"Pressure anomaly (z={z_scores['pressure']:.2f})")
    if sensor_flags.get("vibration"):
        reasons.append(f"Vibration anomaly (z={z_scores['vibration']:.2f})")
    if iso_anomaly:
        reasons.append("Unusual multivariate pattern (IsolationForest)")
    explanation = "; ".join(reasons) if reasons else "All sensors normal"
    suggestions = []
    if sensor_flags.get("temperature"):
        suggestions.append("Check cooling system")
    if sensor_flags.get("pressure"):
        suggestions.append("Inspect pressure valves")
    if sensor_flags.get("vibration"):
        suggestions.append("Examine mechanical components")
    suggestion_text = " & ".join(suggestions) if suggestions else "Continue monitoring"
    return f"Explanation: {explanation}. Suggestion: {suggestion_text}."
