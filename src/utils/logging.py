import logging


def setup_logging(name: str = "protein_disorder") -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    return logging.getLogger(name)
