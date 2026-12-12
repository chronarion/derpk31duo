"""A static check of Python files before a GPU slot, standard library only (the serving image has no pyflakes):
  syntax       every file compiles
  shadowing    a function binds a name (an import, an assignment, a loop or with target...) that the module also
               defines, and reads it on an earlier line: Python makes the name local to the whole function, so that
               earlier read raises UnboundLocalError at run time (lockstep.py 12-10: a local `import ctypes` further
               down __init__ broke the module's ctypes above it)
  before       the same read-before-binding for a name the module does not define (a warning: loops can make it fine)
  undefined    a name read in a scope that nothing binds: no assignment or import there or in an enclosing function,
               not in the module, not a builtin (star imports and module __getattr__ make this check stand down)
Exit status 1 when a file fails to compile or has a shadowing or undefined-name finding.
   python3 -I tools/pycheck.py FILE.py ...       (e.g. engine/k31_engine/*.py duo/*.py)"""
import ast
import builtins
import symtable
import sys

BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__loader__", "__package__",
                                 "__builtins__", "__path__", "__annotations__", "__dict__", "__class__"}


def _lines(func: ast.AST) -> tuple[dict, dict]:
    """First line each name is read / bound in `func`'s own body (nested functions and classes excluded)."""
    reads, binds = {}, {}

    def note(d, name, line):
        if name not in d or line < d[name]:
            d[name] = line

    def visit(node, top=False):
        if not top and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            if not isinstance(node, ast.Lambda):
                note(binds, node.name, node.lineno)
                for d in node.decorator_list:
                    visit(d)
            for d in getattr(node.args, "defaults", []) if hasattr(node, "args") else []:
                visit(d)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and not top:
            # a comprehension's targets are its own; its first iterable is read in this scope
            visit(node.generators[0].iter)
            return
        if isinstance(node, ast.Name):
            note(reads if isinstance(node.ctx, ast.Load) else binds, node.id, node.lineno)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                if a.name != "*":
                    note(binds, (a.asname or a.name).split(".")[0], node.lineno)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            note(binds, node.name, node.lineno)
        elif isinstance(node, ast.arg):
            note(binds, node.arg, node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child)
    visit(func, top=True)
    return reads, binds


def _funcs(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def check(path: str) -> int:
    src = open(path, encoding="utf-8").read()
    try:
        compile(src, path, "exec")
    except SyntaxError as ex:
        print(f"{path}:{ex.lineno}: syntax: {ex.msg}")
        return 1
    tree = ast.parse(src, path)
    top = symtable.symtable(src, path, "exec")
    module_names = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported()}
    star = any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in tree.body)
    star |= any(isinstance(n, ast.FunctionDef) and n.name == "__getattr__" for n in tree.body)
    errors = 0

    # shadowing / read before binding, per function (symtable says which names are local to it)
    tables = {}

    def walk(t):
        if t.get_type() == "function":
            tables.setdefault((t.get_name(), t.get_lineno()), t)
        for c in t.get_children():
            walk(c)
    walk(top)
    for f in _funcs(tree):
        t = tables.get((f.name, f.lineno)) or next((v for (n, ln), v in tables.items() if n == f.name and
                                                    abs(ln - f.lineno) <= len(f.decorator_list) + 1), None)
        if t is None:
            continue
        reads, binds = _lines(f)
        params = set(t.get_parameters())
        for s in t.get_symbols():
            n = s.get_name()
            if not s.is_local() or n in params or n not in reads or n not in binds:
                continue
            if s.is_global() or s.is_nonlocal():
                continue
            if reads[n] < binds[n]:
                if n in module_names:
                    print(f"{path}:{reads[n]}: shadowing: {f.name}() reads {n} here, but binds it on line {binds[n]}, "
                          f"which makes it local to the whole function and hides the module's {n} "
                          f"(UnboundLocalError)")
                    errors += 1
                else:
                    print(f"{path}:{reads[n]}: before: {f.name}() reads {n} before binding it on line {binds[n]}")

    # undefined names: read in some scope, bound nowhere that scope can see
    if not star:
        def undefined(t, enclosing):
            nonlocal errors
            own = {s.get_name() for s in t.get_symbols() if s.is_assigned() or s.is_imported() or s.is_parameter()
                   or s.is_namespace()}
            visible = enclosing | own if t.get_type() == "function" else enclosing
            for s in t.get_symbols():
                n = s.get_name()
                if not s.is_referenced() or n in BUILTINS:
                    continue
                if t.get_type() == "module":
                    if n not in own:
                        print(f"{path}: undefined: {n} (module level)")
                        errors += 1
                elif s.is_global() or s.is_free():
                    if n not in module_names and n not in enclosing:
                        print(f"{path}:{t.get_lineno()}: undefined: {n} in {t.get_name()}()")
                        errors += 1
            for c in t.get_children():
                undefined(c, visible if t.get_type() == "function" else enclosing)
        undefined(top, set())
    return errors


def main() -> int:
    bad = 0
    for p in sys.argv[1:]:
        bad += check(p) > 0
    print(f"pycheck: {len(sys.argv) - 1} file(s), {bad} with errors")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
