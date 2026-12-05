"""Small, dependency-free, explicit unit-expression algebra.

This module deliberately recognises a finite unit vocabulary.  Unknown names
are errors, and count/amount units never become concentration units without an
explicit volume/length dimension in the expression.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import re
from typing import Iterator


class UnitParseError(ValueError):
    """Raised when an expression is malformed or contains an unknown unit."""


# dimension -> (scale to the canonical SI-like base, dimensions)
def _unit(scale: float, **dimensions: int) -> tuple[float, dict[str, Fraction]]:
    return float(scale), {key: Fraction(value) for key, value in dimensions.items() if value}


_BASE_UNITS: dict[str, tuple[float, dict[str, Fraction]]] = {}


def _register(names: str, scale: float, **dimensions: int) -> None:
    value = _unit(scale, **dimensions)
    for name in names.split():
        _BASE_UNITS[name] = value


_register("1", 1.0)
_register("count counts molecule molecules", 1.0, amount=1)
_register("mol mole moles", 6.02214076e23, amount=1)
_register("s sec secs second seconds time", 1.0, time=1)
_register("min mins minute minutes", 60.0, time=1)
_register("h hr hrs hour hours", 3600.0, time=1)
_register("day days", 86400.0, time=1)
_register("m meter meters metre metres", 1.0, length=1)
_register("cm", 1e-2, length=1)
_register("mm", 1e-3, length=1)
_register("um µm μm micrometer micrometers micrometre micrometres", 1e-6, length=1)
_register("nm", 1e-9, length=1)
_register("L l liter liters litre litres", 1e-3, length=3)
_register("mL ml milliliter milliliters millilitre millilitres", 1e-6, length=3)
_register("uL µL μL microliter microliters microlitre microlitres", 1e-9, length=3)
_register("kg kilogram kilograms", 1.0, mass=1)
_register("g gram grams", 1e-3, mass=1)
_register("mg", 1e-6, mass=1)

# Common explicit molar concentration spellings.  Uppercase M is recognised
# only as a complete atom; lowercase m remains metre.
for _name, _scale in {
    "M": 6.02214076e26,
    "mM": 6.02214076e23,
    "uM": 6.02214076e20,
    "µM": 6.02214076e20,
    "μM": 6.02214076e20,
    "nM": 6.02214076e17,
    "pM": 6.02214076e14,
}.items():
    _BASE_UNITS[_name] = _unit(_scale, amount=1, length=-3)

_DIMENSION_SYMBOLS = {
    "amount": "molecule",
    "time": "s",
    "length": "m",
    "mass": "kg",
}


def _clean_dimensions(values: dict[str, Fraction]) -> tuple[tuple[str, Fraction], ...]:
    return tuple(sorted((key, value) for key, value in values.items() if value))


@dataclass(frozen=True)
class Unit:
    """A unit represented by rational dimensions and a positive scale."""

    dimensions: tuple[tuple[str, Fraction], ...] = ()
    scale: float = 1.0
    expression: str = field(default="1", compare=False)

    def __post_init__(self) -> None:
        dimensions = _clean_dimensions({key: Fraction(value) for key, value in self.dimensions})
        object.__setattr__(self, "dimensions", dimensions)
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("unit scale must be finite and positive")
        if not self.expression:
            object.__setattr__(self, "expression", self.canonical)

    @classmethod
    def parse(cls, expression: str | "Unit") -> "Unit":
        return parse_unit(expression)

    @classmethod
    def from_expression(cls, expression: str | "Unit") -> "Unit":
        return parse_unit(expression)

    @property
    def is_dimensionless(self) -> bool:
        return not self.dimensions

    def compatible_with(self, other: str | "Unit") -> bool:
        return self.dimensions == parse_unit(other).dimensions

    def conversion_factor_to(self, other: str | "Unit") -> float:
        """Return the explicit numerical factor to the other compatible unit."""

        target = parse_unit(other)
        if not self.compatible_with(target):
            raise ValueError(f"incompatible units: {self} and {target}")
        return self.scale / target.scale

    def __mul__(self, other: str | "Unit") -> "Unit":
        rhs = parse_unit(other)
        dimensions = dict(self.dimensions)
        for key, power in rhs.dimensions:
            dimensions[key] = dimensions.get(key, Fraction(0)) + power
        return Unit(_clean_dimensions(dimensions), self.scale * rhs.scale, _combine(self, "*", rhs))

    def __truediv__(self, other: str | "Unit") -> "Unit":
        rhs = parse_unit(other)
        dimensions = dict(self.dimensions)
        for key, power in rhs.dimensions:
            dimensions[key] = dimensions.get(key, Fraction(0)) - power
        return Unit(_clean_dimensions(dimensions), self.scale / rhs.scale, _combine(self, "/", rhs))

    def __pow__(self, power: int | Fraction | str) -> "Unit":
        exponent = Fraction(power)
        dimensions = {key: value * exponent for key, value in self.dimensions}
        return Unit(
            _clean_dimensions(dimensions),
            self.scale ** float(exponent),
            f"({self.expression})^{exponent}",
        )

    @property
    def canonical(self) -> str:
        if not self.dimensions:
            return "1"
        atoms = []
        for dimension, power in self.dimensions:
            symbol = _DIMENSION_SYMBOLS.get(dimension, dimension)
            atoms.append(symbol if power == 1 else f"{symbol}^{power}")
        body = "*".join(atoms)
        return body if self.scale == 1 else f"{self.scale:.17g}*{body}"

    def __str__(self) -> str:
        return self.expression


def _combine(left: Unit, operator: str, right: Unit) -> str:
    return f"{left.expression}{operator}{right.expression}"


def compatible(left: str | Unit, right: str | Unit) -> bool:
    return parse_unit(left).dimensions == parse_unit(right).dimensions


def unit_multiply(left: str | Unit, right: str | Unit) -> Unit:
    return parse_unit(left) * parse_unit(right)


def unit_divide(left: str | Unit, right: str | Unit) -> Unit:
    return parse_unit(left) / parse_unit(right)


def unit_power(unit: str | Unit, power: int | Fraction | str) -> Unit:
    return parse_unit(unit) ** power


def parse_unit(expression: str | Unit) -> Unit:
    if isinstance(expression, Unit):
        return expression
    if not isinstance(expression, str) or not expression.strip():
        raise UnitParseError("unit must be a non-empty explicit expression; use '1' for dimensionless")
    parser = _Parser(expression)
    return parser.parse()


_TOKEN_RE = re.compile(
    r"\s*(?:(?P<op>\*\*|[*/^()·])|(?P<number>[+-]?(?:\d+(?:\.\d*)?|\.\d+))|(?P<name>[^\s*/^()·]+))"
)


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str


def _lex(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            if expression[position:].strip() == "":
                break
            raise UnitParseError(f"invalid unit syntax near {expression[position:]!r}")
        position = match.end()
        if match.group("op") is not None:
            text = match.group("op")
            kind = "pow" if text in {"^", "**"} else text
            if text == "·":
                kind = "*"
        elif match.group("number") is not None:
            text = match.group("number")
            kind = "number"
        else:
            text = match.group("name")
            kind = "name"
        tokens.append(_Token(kind, text))
    tokens.append(_Token("eof", ""))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self.expression = expression
        self.tokens = _lex(expression)
        self.index = 0

    @property
    def current(self) -> _Token:
        return self.tokens[self.index]

    def advance(self) -> _Token:
        token = self.current
        self.index += 1
        return token

    def parse(self) -> Unit:
        unit = self.product()
        if self.current.kind != "eof":
            raise UnitParseError(f"unexpected token {self.current.text!r} in {self.expression!r}")
        return unit

    def product(self) -> Unit:
        unit = self.power()
        while True:
            kind = self.current.kind
            if kind in {"*", "/"}:
                self.advance()
                rhs = self.power()
                unit = unit * rhs if kind == "*" else unit / rhs
            elif kind in {"name", "number", "("}:  # explicit whitespace multiplication
                unit = unit * self.power()
            else:
                return unit

    def power(self) -> Unit:
        unit = self.atom()
        if self.current.kind == "pow":
            self.advance()
            sign = ""
            if self.current.kind == "number" and self.current.text.startswith(("+", "-")):
                sign = self.advance().text
            elif self.current.kind == "op":
                raise UnitParseError("invalid exponent")
            if sign:
                exponent_text = sign
                if self.current.kind == "number" or not exponent_text[1:]:
                    if self.current.kind == "number":
                        exponent_text += self.advance().text
            else:
                if self.current.kind != "number":
                    raise UnitParseError("unit exponent must be a rational number")
                exponent_text = self.advance().text
            try:
                exponent = Fraction(exponent_text)
            except (ValueError, ZeroDivisionError) as exc:
                raise UnitParseError(f"invalid unit exponent {exponent_text!r}") from exc
            unit = unit ** exponent
        return unit

    def atom(self) -> Unit:
        token = self.advance()
        if token.kind == "number":
            if token.text not in {"1", "1.0", "+1"}:
                raise UnitParseError("only the numeric literal 1 is a unit (dimensionless)")
            return Unit((), 1.0, "1")
        if token.kind == "(":
            unit = self.product()
            if self.current.kind != ")":
                raise UnitParseError("unclosed parenthesis in unit expression")
            self.advance()
            return unit
        if token.kind != "name":
            raise UnitParseError(f"expected a unit, got {token.text!r}")
        try:
            scale, dimensions = _BASE_UNITS[token.text]
        except KeyError as exc:
            raise UnitParseError(f"unknown unit {token.text!r}; no unit inference is performed") from exc
        return Unit(tuple(dimensions.items()), scale, token.text)


__all__ = [
    "Unit",
    "UnitParseError",
    "compatible",
    "parse_unit",
    "unit_divide",
    "unit_multiply",
    "unit_power",
]
