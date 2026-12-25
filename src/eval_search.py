"""Measure retrieval. Run with: python -m src.eval_search"""
from src.search import search

TESTS = [
    ("the fan is making a grinding noise", "cooling_fan_failure"),
    ("heat builds up slowly over weeks, filters look dirty", "blocked_airflow"),
    ("there is an oil leak and more vibration", "lubrication_failure"),
    ("it gets hot only when production increases", "overload"),
    ("all machines in the room are getting hot", "high_ambient_temperature"),
    ("the value jumped to 500 degrees for one second", "sensor_fault"),
    ("readings are frozen at the same value", "data_dropout"),
    ("temperature fell during scheduled maintenance", "planned_shutdown"),
    ("the breaker tripped and the machine restarted", "power_supply_problem"),
    ("temperature keeps swinging around the set point", "thermostat_control_fault"),
]

top1 = top3 = 0
for question, expected in TESTS:
    names = [name.removesuffix(".md") for name, _ in search(question)]
    top1 += names[0] == expected
    top3 += expected in names
    if names[0] != expected:
        print(f"MISS: {question!r} -> {names}")

print(f"Top-1: {top1}/{len(TESTS)}   Top-3: {top3}/{len(TESTS)}")