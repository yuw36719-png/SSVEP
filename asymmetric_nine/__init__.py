"""Selected asymmetric nine-electrode SSVEP200 decoder."""

__all__ = ["ROWS", "NineChannel400Decoder"]


def __getattr__(name):
    # Let the cache CLI run independently of the inference entry point.
    if name == "ROWS":
        from .cache import ROWS
        return ROWS
    if name == "NineChannel400Decoder":
        from .decoder import NineChannel400Decoder
        return NineChannel400Decoder
    raise AttributeError(name)
