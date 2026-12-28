"""Token allocation for observation, query and state embeddings."""

TOKEN_LAYOUTS = ("legacy_replace_v1", "append_query_v1")


def native_token_count(layout, condition_tokens, action_query_tokens):
    if layout not in TOKEN_LAYOUTS:
        raise ValueError(f"Unknown Qwen token layout: {layout}")
    if not 1 <= action_query_tokens < condition_tokens - 1:
        raise ValueError("condition_tokens must hold Qwen features, query slots and one state token")
    return condition_tokens - 1 - (action_query_tokens if layout == "append_query_v1" else 0)
