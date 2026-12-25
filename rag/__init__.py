"""Independent historical-email retrieval; not wired into EmailTriage."""

__all__ = ["EmailRetriever", "EmailReplyGenerator", "IncomingEmail"]


def __getattr__(name):
    """Expose existing classes without loading retrieval for generation-only imports."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    module = ".email_retriever" if name == "EmailRetriever" else ".reply_generator"
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
