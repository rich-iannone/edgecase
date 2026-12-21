"""
Name the argument of the wrong type when a public method fails.

`check_arguments()` wraps each public method of a class (and `check_module()` each public
function of a module) so that a call which raises has its arguments checked against the
annotations. If one is of the wrong type, a `TypeError` that names it (`k= must be an integer;
got str`) is raised from the original error, which would otherwise come from deep inside the
method (`'<' not supported between instances of 'str' and 'int'`), from the Rust core under
another name, or as a `ValueError` about the value (`No node attribute named 3`). A call that
succeeds costs only the wrapper, and the original error is raised unchanged when every argument
is of the right type, when its message already names the argument, and when it is a `KeyError`
(a node or an edge not found, by a key of the right type).

The checks are shallow and lenient, since they only run once something has failed and must not
blame an argument the method would have taken: any iterable but a string passes for a list,
any `numbers.Real` for a float, and anything but a number or a string for a class from outside
Python and edgecase (such as `pl.DataFrame`, where a method may convert a pandas frame).
"""

from __future__ import annotations

import functools
import inspect
import numbers
import os
import pathlib
import re
import sys
import types
import typing
from collections import abc
from typing import Any, Callable, Literal, Union

_PACKAGE_DIR = os.path.dirname(__file__) + os.sep

# Containers whose items can be checked without using up an iterator
_CONTAINERS = (list, tuple, set, frozenset)

_NOUNS = {
    bool: "True or False",
    int: "an integer",
    float: "a number",
    complex: "a number",
    str: "a string",
    bytes: "bytes",
    list: "a list",
    tuple: "a tuple",
    set: "a set",
    frozenset: "a set",
    dict: "a dict",
}

_SEQUENCES = {
    list,
    tuple,
    set,
    frozenset,
    abc.Iterable,
    abc.Collection,
    abc.Sequence,
    abc.MutableSequence,
    abc.Set,
    abc.MutableSet,
    abc.Iterator,
}
_MAPPINGS = {dict, abc.Mapping, abc.MutableMapping}


def _is_bool(value: Any) -> bool:
    # `numpy.bool_` is neither a `bool` nor a `numbers.Integral`
    return isinstance(value, (bool, numbers.Integral)) or type(value).__name__ in ("bool", "bool_")


def _own_class(hint: Any) -> bool:
    """True for a built-in class or one edgecase defines, which an argument must be an instance
    of."""
    return isinstance(hint, type) and hint.__module__.split(".")[0] in ("builtins", "edgecase")


def _matches(value: Any, hint: Any) -> bool:
    """Whether `value` could be of the type `hint`, looking only at its outside."""
    origin = typing.get_origin(hint)
    if origin is Union or origin is types.UnionType:
        return any(_matches(value, h) for h in typing.get_args(hint))
    if hint is Any:  # a class since Python 3.11, but not one to check against
        return True
    if hint is None or hint is type(None):
        return value is None
    if origin is Literal:
        # a value of the right type but not among the choices is the method's `ValueError`
        return any(isinstance(value, type(choice)) for choice in typing.get_args(hint))
    base = origin or hint
    if base is bool:
        return _is_bool(value)
    if base in (int, float, complex):  # a bool is an int to Python, but not a number here
        kind = {int: numbers.Integral, float: numbers.Real, complex: numbers.Number}[base]
        return isinstance(value, kind) and not isinstance(value, bool)
    if base in (str, bytes):
        return isinstance(value, base)
    if base in _SEQUENCES:
        return isinstance(value, abc.Iterable) and not isinstance(value, (str, bytes))
    if base in _MAPPINGS:
        return isinstance(value, abc.Mapping)
    if base is abc.Callable:
        return callable(value)
    if base is type:
        return isinstance(value, type)
    if base is os.PathLike or base is pathlib.Path:  # where a path is taken, so is its `str`
        return isinstance(value, (str, os.PathLike))
    if _own_class(base):
        return isinstance(value, base)
    if isinstance(base, type):  # a class from elsewhere, which a method may make from another
        return isinstance(value, base) or not isinstance(value, (numbers.Number, str, bytes))
    return True  # `Any` or a type variable


def _noun(hint: Any) -> str:
    """`hint` in words: "an integer or None"."""
    origin = typing.get_origin(hint)
    if origin is Union or origin is types.UnionType:
        return " or ".join(dict.fromkeys(_noun(h) for h in typing.get_args(hint)))
    if hint is None or hint is type(None):
        return "None"
    if origin is Literal:
        return "one of " + ", ".join(repr(choice) for choice in typing.get_args(hint))
    base = origin or hint
    if base in _NOUNS:
        return _NOUNS[base]
    if base in _SEQUENCES:
        return "a list"
    if base in _MAPPINGS:
        return "a dict"
    if base is abc.Callable:
        return "a function"
    if base is os.PathLike or base is pathlib.Path:
        return "a path"
    name = getattr(base, "__name__", str(base))
    return f"{'an' if name[:1] in 'AEIOU' else 'a'} {name}"


def _item_problem(value: Any, hint: Any) -> str | None:
    """What is wrong with the items of a container `value` that matches `hint` outside."""
    origin = typing.get_origin(hint)
    if origin is Union or origin is types.UnionType:
        fits = [h for h in typing.get_args(hint) if _matches(value, h)]
        problems = [_item_problem(value, h) for h in fits]
        return None if None in problems or not problems else problems[0]
    args = typing.get_args(hint)
    if not args or not isinstance(value, (*_CONTAINERS, dict)):
        return None
    if origin in _MAPPINGS and len(args) == 2 and isinstance(value, dict):
        for part, hint_of, items in (("keys", args[0], value), ("values", args[1], value.values())):
            for item in items:
                if not _matches(item, hint_of):
                    return f"{part} must each be {_noun(hint_of)}; got {type(item).__name__}"
        return None
    if origin in _SEQUENCES and isinstance(value, _CONTAINERS):
        if origin is tuple and not (len(args) == 2 and args[1] is Ellipsis):
            if len(value) != len(args):
                return f"must have {len(args)} items; got {len(value)}"
            pairs = zip(value, args)
        else:
            pairs = ((item, args[0]) for item in value)
        for item, hint_of in pairs:
            if not _matches(item, hint_of):
                return f"items must each be {_noun(hint_of)}; got {type(item).__name__}"
    return None


def _problem(value: Any, hint: Any) -> str | None:
    """What is wrong with `value` as an argument of type `hint`, or `None`."""
    if not _matches(value, hint):
        return f"must be {_noun(hint)}; got {type(value).__name__}"
    return _item_problem(value, hint)


@functools.cache
def _hints(func: Callable) -> dict[str, Any]:
    """The resolved annotations of `func`'s parameters, leaving out any that can't be resolved
    (a name imported only for type checkers)."""
    try:
        return typing.get_type_hints(func)
    except Exception:  # resolve one at a time
        pass
    hints = {}
    namespace = getattr(func, "__globals__", None)
    for name, annotation in getattr(func, "__annotations__", {}).items():
        holder = types.SimpleNamespace(__annotations__={name: annotation})
        try:
            hints[name] = typing.get_type_hints(holder, globalns=namespace)[name]
        except Exception:
            pass
    return hints


def _blame(func: Callable, args: tuple, kwargs: dict, error: Exception) -> TypeError | None:
    """The `TypeError` naming the first argument of the wrong type, if `error` doesn't already
    name it."""
    if isinstance(error, KeyError):  # a node or edge not found, by a key of the right type
        return None
    try:
        bound = inspect.signature(func).bind(*args, **kwargs)
    except TypeError:  # the call itself was wrong, and `error` says how
        return None
    hints = _hints(func)
    params = inspect.signature(func).parameters
    for name, value in bound.arguments.items():
        if name not in hints or params[name].kind in (
            params[name].VAR_POSITIONAL,
            params[name].VAR_KEYWORD,
        ):
            continue
        try:
            problem = _problem(value, hints[name])
        except Exception:  # an annotation these checks can't read, which mustn't hide `error`
            continue
        if problem is None:
            continue
        if isinstance(error, (TypeError, ValueError)) and re.search(
            rf"(?<![\w.]){re.escape(name)}(?!\w)", str(error)
        ):
            return None  # the method's own message is about this argument
        return TypeError(f"{name}= {problem}")
    return None


def _wrap(func: Callable) -> Callable:
    if inspect.isgeneratorfunction(func):

        @functools.wraps(func)
        def generate(*args, **kwargs):
            try:
                return (yield from func(*args, **kwargs))
            except Exception as error:
                blamed = _blame(func, args, kwargs, error)
                if blamed is None:
                    raise
                raise blamed from error

        return generate

    @functools.wraps(func)
    def call(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as error:
            blamed = _blame(func, args, kwargs, error)
            if blamed is None:
                raise
            raise blamed from error

    return call


def check_arguments(cls: type, skip: frozenset[str] = frozenset()) -> type:
    """Wrap the public methods of `cls`, except those in `skip`, to name an argument of the
    wrong type when a call fails (see the module's docstring)."""
    for name, member in list(vars(cls).items()):
        if name.startswith("_") or name in skip:
            continue
        if isinstance(member, (staticmethod, classmethod)):
            setattr(cls, name, type(member)(_wrap(member.__func__)))
        elif inspect.isfunction(member) and len(inspect.signature(member).parameters) > 1:
            setattr(cls, name, _wrap(member))
    return cls


def check_module(module: str, names: list[str] | None = None) -> None:
    """Wrap the public functions `names` that `module` defines (by default those in its
    `__all__`, or all of them) as `check_arguments()` does methods. Call it at the end of the
    module, so that the names other modules import from it are the wrapped functions."""
    namespace = vars(sys.modules[module])
    if names is None:
        names = namespace.get("__all__") or [n for n in namespace if not n.startswith("_")]
    for name in names:
        func = namespace.get(name)
        if (
            inspect.isfunction(func)
            and func.__module__ == module
            and inspect.signature(func).parameters
        ):
            namespace[name] = _wrap(func)


def user_stacklevel() -> int:
    """The `stacklevel` that points the caller's warning at the code that called into edgecase,
    however deep in it (and however many wrappers down) the warning comes from."""
    level, frame = 1, sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        level += 1
        frame = frame.f_back
    return level
