"""Errores del dominio."""


class StaleIndexError(Exception):
    """El índice no corresponde a la versión actual del documento."""
