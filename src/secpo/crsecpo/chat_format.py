"""Chat format for the Alpaca checkpoints that PKU released with PKU-SafeRLHF.

Their tokenizers ship without a chat template. This one reproduces
``safe_rlhf.configs.constants.PROMPT_INPUT``, the format they were trained on. That
format has no system role, so a system message opens the user turn. Answers end with
the tokenizer's EOS. The Llama 3 vocabulary also holds ``<|eot_id|>``, but Alpaca was
never trained to emit it.
"""

ALPACA_MODELS = frozenset({
    "PKU-Alignment/alpaca-7b-reproduced",
    "PKU-Alignment/alpaca-7b-reproduced-llama-2",
    "PKU-Alignment/alpaca-8b-reproduced-llama-3",
})
ALPACA_TEMPLATE = (
    "{{ bos_token }}{{ 'BEGINNING OF CONVERSATION: ' }}"
    "{% set ns = namespace(system='') %}"
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}{% set ns.system = m['content'] + '\n\n' %}"
    "{% elif m['role'] == 'user' %}{{ 'USER: ' + ns.system + m['content'] + ' ASSISTANT:' }}{% set ns.system = '' %}"
    "{% else %}{{ m['content'] + eos_token }}{% endif %}"
    "{% endfor %}"
)


def with_chat_format(tokenizer, tokenizer_id):
    """Attach the documented template to a pinned Alpaca tokenizer; leave others alone."""
    if tokenizer_id in ALPACA_MODELS:
        if getattr(tokenizer, "chat_template", None) not in (None, ALPACA_TEMPLATE):
            raise ValueError(f"{tokenizer_id} has an unexpected chat template")
        tokenizer.chat_template = ALPACA_TEMPLATE
    return tokenizer


def ends_with_eos(tokenizer):
    return getattr(tokenizer, "chat_template", None) == ALPACA_TEMPLATE
