"""The train and evaluation contracts for the three R129 action formats."""
from decimal import Decimal
from fractions import Fraction
import re

from action_screen import literal
from compact_bytecode import decode, encode
from grounded_extensions import PATTERN, expand_number
from grounded_records import CONVENTION, NUM, execute
from math_data import parse_answer


CONDITIONS = ("brief", "expression", "bytecode")
STOP_TOKEN = "tokenizer.eos_token_id"


def question_numbers(question):
    normalized = PATTERN.sub(expand_number, question)
    return [literal(match.group()) for match in NUM.finditer(normalized)]


def prompt_text(tokenizer, row, condition):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown representation {condition}")
    question = row["question"].strip()
    text_rule = "Solve the math problem briefly. End with a new line containing #### followed by the numerical answer."
    if condition == "brief":
        instruction = text_rule
    else:
        numbers = question_numbers(question)
        if condition == "expression":
            table = " ".join(f"q{i}={value}" for i, value in enumerate(numbers))
            constants = " ".join(f"c{i}={value}" for i, value in enumerate(CONVENTION))
            rule = (
                "The one-line program uses infix + - * / and parentheses; separate steps with ;. "
                "Use q0, q1, ... for question numbers, r0, r1, ... for the results of earlier steps, "
                "and c0, c1, ... for constants. The last step is the answer. "
                "For input numbers 5, 7, 2 an example is P:(q0+q1);(r0*q2)."
            )
        else:
            table = " ".join(f"{chr(97+i)}={value}" for i, value in enumerate(numbers[:26]))
            constants = " ".join(f"{i}={value}" for i, value in enumerate(CONVENTION))
            rule = (
                "The one-line program uses prefix + - * / with two operands, and ~ for negation; "
                "separate steps with ;. Use a,b,... for question numbers, A,B,... for earlier result registers, "
                "and digits for constants. The last step is the answer. For input numbers 5, 7, 2 "
                "an example is P:+ab;*Ac."
            )
        instruction = (
            "Solve the math problem. Output P: followed by an exact program when possible. "
            "Otherwise output T: followed by a brief solution ending in #### and the numerical answer.\n"
            f"{rule}\nQuestion numbers in order: {table}\nConstants: {constants}"
        )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question + "\n\n" + instruction}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def score_completion(row, condition, text):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown representation {condition}")
    expected = literal(str(row["gold"]))
    if expected is None:
        raise ValueError(f"Invalid gold on {row['id']}")
    text = text.strip()
    value = None
    route = "invalid"
    if condition == "brief" or text.startswith("T:"):
        parsed = parse_answer(text if condition == "brief" else text[2:].lstrip())
        if parsed is not None:
            value = Fraction(Decimal(parsed))
            route = "text"
    elif text.startswith("P:"):
        program = text[2:].strip()
        if len(program) <= 1024 and program and len(program.split(";")) <= 26 and re.fullmatch(r"[a-zA-Z0-9~+*/(); .-]+", program):
            try:
                instructions = decode(encode(program) if condition == "expression" else program)
                inputs = question_numbers(row["question"])
                registers = []
                for action in instructions:
                    result, _, _ = execute(action, inputs, registers, CONVENTION)
                    registers.append(result)
                value, route = registers[-1], "program"
            except (ValueError, SyntaxError, ArithmeticError, RecursionError):
                pass
    return {"correct": value == expected, "valid": value is not None,
            "route": route, "value": None if value is None else str(value)}


def self_test():
    row = {"id": "dummy", "question": "Ana adds 5 to seven. Then she multiplies by 2.", "gold": "24"}
    assert question_numbers(row["question"]) == [Fraction(5), Fraction(7), Fraction(2)]
    for condition, text in [
        ("brief", "Five plus seven times two.\n#### 24"),
        ("expression", "P:(q0+q1);(r0*q2)"),
        ("bytecode", "P:+ab;*Ac"),
        ("bytecode", "T: Multiply the sum by two.\n#### 24"),
    ]:
        assert score_completion(row, condition, text)["correct"], (condition, text)
    for text in ("P:/a0", "P:+aZ", "P:+ab;*Ad", "P:+ab\n#### 24", "24"):
        assert not score_completion(row, "bytecode", text)["valid"], text
    for text in ("P:q0**q1", "P:q0;__import__('os')", "P:17"):
        assert not score_completion(row, "expression", text)["valid"], text
    assert score_completion(row, "bytecode", "P:+ab") == {
        "correct": False, "valid": True, "route": "program", "value": "12"}
    print("PASS exact program execution and shared fallback scoring")


if __name__ == "__main__":
    self_test()
