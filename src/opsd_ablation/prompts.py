"""Prompt construction. Student and teacher differ ONLY in the privileged reference block."""

from __future__ import annotations

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

TEACHER_TEMPLATE = (
    "{problem}\n\n"
    "Here is a verified reference solution to this problem:\n"
    "<reference>\n{reference}\n</reference>\n\n"
    "Now write your own complete solution. Do not mention the reference. "
    + INSTRUCTION
)

STUDENT_TEMPLATE = "{problem}\n\n" + INSTRUCTION

# Rewrites that refer to the privileged context would teach the student to cite
# something it never sees, so they are filtered out.
BANNED_PHRASES = (
    "reference solution",
    "the reference",
    "given solution",
    "provided solution",
    "<reference>",
    "</reference>",
)


def _chat(tokenizer, user_text: str, enable_thinking: bool) -> str:
    messages = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:  # tokenizers whose template has no enable_thinking switch
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def student_prompt(tokenizer, problem: str, enable_thinking: bool = False) -> str:
    return _chat(tokenizer, STUDENT_TEMPLATE.replace("{problem}", problem), enable_thinking)


def teacher_prompt(tokenizer, problem: str, reference: str, enable_thinking: bool = False) -> str:
    # str.replace, not str.format: the instruction contains literal braces (boxed{}).
    text = TEACHER_TEMPLATE.replace("{reference}", reference).replace("{problem}", problem, 1)
    return _chat(tokenizer, text, enable_thinking)


def mentions_reference(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in BANNED_PHRASES)
