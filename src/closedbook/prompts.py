"""Prompts from paper App. F, reconstructed as markdown from the typeset PDF.

Bold spans are `**...**`, monospace spans are backtick code spans, tables are pipe tables.
Wording, punctuation and line breaks follow the PDF; see README for the reconstruction notes.
"""
import re
from dataclasses import dataclass

SYSTEM_PROMPT = "You are a helpful assistant."


@dataclass(frozen=True)
class Delivery:
    """The magic-chunk delivery text that App. F describes but does not print: the bootstrap user
    turn and the get_magic_chunk tool description. Our wording, versioned per run."""

    bootstrap: str
    tool_description: str


_RETRIEVE = (
    "Please retrieve the document one magic chunk at a time using the `get_magic_chunk` tool, "
    "starting from magic chunk 1."
)
_TOOL = (
    "Retrieve one magic chunk of the document. Magic chunks are arbitrary retrieval units "
    "that do not align with the document's own sections or chapters."
)
DELIVERY = {
    "v1": Delivery(_RETRIEVE, _TOOL),
    # v1 failure modes on Qwen3.6-27B: after naming a magic chunk in <global> it calls get_magic_chunk
    # to read that chunk again instead of opening <focus>, or it ends the turn after a mode block as if
    # waiting for a tool result. v2 states that the tool only delivers the document and that the answer
    # is one reply.
    "v2": Delivery(
        _RETRIEVE + " After the last magic chunk I will ask a question about the document; answer it in "
        "a single reply, without tool calls, and keep writing until you have given the final `<answer>`.",
        _TOOL + " This tool only delivers the document, once and in order, before the question is "
        "asked; it cannot be called while answering. To look at a magic chunk again while answering, "
        "write a `<focus>` block instead.",
    ),
}
PROMPT_VERSIONS = tuple(DELIVERY)


def magic_chunk_tool(version):
    return {
        "type": "function",
        "function": {
            "name": "get_magic_chunk",
            "description": DELIVERY[version].tool_description,
            "parameters": {
                "type": "object",
                "properties": {
                    "magic_chunk": {
                        "type": "integer",
                        "description": "The 1-based index of the magic chunk to retrieve.",
                    }
                },
                "required": ["magic_chunk"],
            },
        },
    }


def magic_chunk_response(index, text):
    return f"Magic Chunk {index}\n{text}"


_ANSWER_TABLE = """| Question type | Answer format | Example |
| --- | --- | --- |
| Multiple choice | the letter only | `<answer>D</answer>` |
| Cloze (`<mask-N>`) | the missing word(s) | `<answer>Britney</answer>` |
| Short factual | the value | `<answer>March 14, 2024</answer>` |
| Summary | {summary_len} | `<answer>Congress passed the BUILD Act in 2018, creating the IDFC.</answer>` |"""

DA_INSTRUCTION_PROMPT = (
    """**Question**
{question}

**Instructions**
Answer the question above using only the retrieved document. Each `get_magic_chunk` response above is one magic chunk of the document, in order from magic chunk 1. Magic chunks are arbitrary retrieval splits and do not align with the document's own sections or chapters. The document is now fully retrieved. Do not call `get_magic_chunk` again.

Reason through the magic chunks using three modes. Use the `<answer>` tag to output your final answer, e.g., `<answer>...</answer>`.

| Mode | What you can see | Use it when |
| --- | --- | --- |
| `<global>` (default) | all magic chunks | ...you're identifying which magic chunk to focus on next. |
| `<focus magic_chunks="K">` | only magic chunk K (plus values you've already extracted) | ...you're pulling a verbatim value out of magic chunk K. |
| `<local>` | only values you've already extracted (no magic chunks) | ...you're planning over the question, or synthesizing values you've already extracted. |

**Global mode (default)**
Use global mode to identify the next magic chunk to examine. Briefly explain why the magic chunk is relevant. Do not reason about the answer itself in global mode.

**Focus mode**
Switch to focus mode to examine a specific magic chunk and extract facts.

Syntax: `<focus magic_chunks="K">VALUE</focus>` (or `<focus magic_chunks="K,M">`, `<focus magic_chunks="K,M,N">` for multiple magic chunks).

VALUE is the answer the magic chunk provides: a name, number, date, or short noun phrase (typically 1 to 12 words).

When the document was delivered without any magic chunk retrievals (short document, inline only), this tag is unavailable.

**Local mode**
**In local mode you cannot see the document magic chunks, and you cannot re-read them.** Local mode is for reasoning that builds on facts you have already extracted via earlier `<focus>` blocks, the question, and your prior reasoning.

Syntax: `<local>your reasoning here</local>`

Refer to verbatim values you extracted in earlier focus blocks by name. You do not need to re-state them. If you find you need a value you have not yet extracted, close the `<local>` block, open `<global>`, and identify the magic chunk to focus on next.

**Strategy**
Use `<global>`, `<focus ...>`, and `<local>` in any order. Repeat any of them as needed, then write `<answer>`.

Three soft requirements:
1. **Use at least one `<focus>` block.** The point of focus mode is to pull the exact value(s) into your attention before answering. Skipping focus and guessing from memory is the most common failure mode.
2. **End with a `<local>` block that names the single value, phrase, or summary you will put inside `<answer>`.** This is the commitment step. Without it, the model often retrieves multiple values and forgets which one the question actually asks for.
3. **Don't try to recall magic chunk content in `<local>`.** Once you open `<local>`, the magic chunks are no longer visible to you. Anything you "remember" about a magic chunk you didn't focus on is a guess. If you need a value you haven't extracted, close `</local>` and go back to `<global>` to pick the magic chunk to focus on next.

Examples of valid orders:
- `<local>` → `<global>` → `<focus>` → `<local>` → `<answer>`. **Typical shape for most questions**: plan, locate, extract, conclude.
- `<global>` → `<focus>` → `<local>` → `<answer>`. Short factual / needle-in-haystack: the target magic chunk is obvious from the question.
- `<global>` → `<focus>` → `<global>` → `<focus>` → `<local>` → `<answer>`. Multi-fact, separate magic chunks.
- `<global>` → `<focus>` → `<local>` → `<global>` → `<focus>` → `<local>` → `<answer>`. Extract, sanity-check, fetch what's still missing, commit.

**Answer**
End your response with the final answer wrapped in `<answer>...</answer>`. The content depends on the question type:

"""
    + _ANSWER_TABLE.replace("{summary_len}", "2 to 3 sentences")
    + """

After `</answer>`, the response is complete."""
)

VANILLA_INSTRUCTION_PROMPT = (
    """**Context**
{context}

**Question**
{question}

**INSTRUCTIONS:**
Find the answer to the Question based solely on information in the Context above. Reason through the context step by step.

**Answer**
End your response with the final answer wrapped in `<answer>...</answer>`. The content depends on the question type:

"""
    + _ANSWER_TABLE.replace("{summary_len}", "2–3 sentences")
    + """

After `</answer>`, the response is complete."""
)

RUBRIC_SYSTEM_PROMPT = """You are an AI assistant designing rigorous rubrics for long-context language model evaluation.

**INSTRUCTIONS:**
You are given a long context, a question about that context, and the reference answer. Your task is to design a rubric that lets an external evaluator judge whether a model's response to the question is correct, WITHOUT giving the evaluator access to the context.

**Step 1.** Design a rubric to evaluate whether a given response is correct.
1. Assume the evaluator does NOT have access to the context.
2. The first bullet of the rubric MUST state the exact correct answer (paraphrasing the reference answer is fine), so the evaluator can judge correctness without the context.
3. Allow paraphrases or alternate phrasings of the same specific fact (e.g. "Joe Biden" vs "President Biden"). Reject answers that state a different fact, an incomplete fact, or a related-but-wrong entity.
4. Identify any distractor information from the context that seems plausible but is NOT the correct answer.
5. The rubric only differentiates CORRECT from WRONG — no partial credit, no intermediate scores.

**Notes on Rubric Formatting:**
1. Refer to the given response as "the response" in the rubric.
2. The rubric is a bulleted list with no more than 5 items.
3. Use "CORRECT" and "WRONG" in capital letters.
4. Do not use the word "incorrect".
5. Do not use double negatives.

**Step 2.** Format Output.
Format your final output strictly as a single valid JSON object. Do not include markdown code blocks, backticks (```), "json" labels, or any preamble/postscript text. The output must be a raw string that can be directly passed into `json.loads()` in Python. The object must strictly contain this key:
1. `"rubric"`: str"""

RUBRIC_USER_PROMPT = """**Context**
{context}

**Question**
{question}

**Reference answer**
{reference_answer}"""

JUDGE_PROMPT = """You are an AI assistant specializing in language model evaluation.
You are the judge model, and your goal is to evaluate the response of a target model under evaluation.

The target model is expected to answer the question based on some given context. You will be given a question, the target model's response, and a binary evaluation rubric. Your goal is to evaluate the target model's response based on the rubric.

**Question**
{question}

**Response from target model**
<model_response>
{response}
</model_response>

**Evaluation rubric**
{rubric}

**Instructions**
Evaluate whether the target model's response enclosed in the <model_response> tags is correct, based solely on the given evaluation rubric. Do not rely on your knowledge of the context or the question.

When applying the rubric, ignore the following surface-level differences (they do not by themselves make a response wrong):
1. **Case** ("sigmoid" vs "Sigmoid", "methicillin" vs "Methicillin") — treat string matches as case-insensitive unless the rubric explicitly demands a specific case.
2. **Minor morphological variation** (singular vs plural, gerund vs noun, e.g. "sigmoid activation function" vs "sigmoid activation functions") — accept unless the rubric calls out the form explicitly.
3. **Numeric formatting equivalent values** ("3" vs "Three", "900,000" vs "nine hundred thousand", "$17B" vs "$17 billion") — accept as equivalent unless the rubric specifies a particular format.
4. **Whitespace, punctuation, and trivial typography** (LaTeX vs unicode, hyphens, surrounding quotes).
5. **Wrapper text or paraphrasing** that preserves the substantive content the rubric requires (e.g. "The answer is X." or "The UI designer; locating the remote when it is lost." both satisfy a rubric that accepts X / "The UI designer; finding the remote.").

Do **not** ignore differences that the rubric explicitly flags as wrong, or that change the meaning of the answer (e.g. swapping a different value, naming a different entity, hedging that contradicts the source — "over X" when the rubric demands the value "stated as X" remains a judgment call: read the rubric carefully).

Output your assessment in the following JSON format. Do not include any other text in your response.

```
{ "correct": boolean }
```"""


def fill(template, **values):
    """Substitute `{name}` placeholders in one pass, leaving every other brace untouched."""
    pattern = "|".join(map(re.escape, values))
    return re.sub(r"\{(" + pattern + r")\}", lambda m: values[m.group(1)], template)


def da_instruction(question):
    return fill(DA_INSTRUCTION_PROMPT, question=question)


def vanilla_instruction(context, question):
    return fill(VANILLA_INSTRUCTION_PROMPT, context=context, question=question)


def rubric_messages(context, question, reference_answer):
    user = fill(RUBRIC_USER_PROMPT, context=context, question=question, reference_answer=reference_answer)
    return [{"role": "system", "content": RUBRIC_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def judge_messages(question, response, rubric):
    return [{"role": "user", "content": fill(JUDGE_PROMPT, question=question, response=response, rubric=rubric)}]
