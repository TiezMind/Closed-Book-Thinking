"""Exact byte string of every token id, so the state machine sees the model's output verbatim."""


def token_bytes_table(tokenizer, vocab_size=None):
    import xgrammar

    kwargs = {"vocab_size": vocab_size} if vocab_size else {}
    return xgrammar.TokenizerInfo.from_huggingface(tokenizer, **kwargs).decoded_vocab
