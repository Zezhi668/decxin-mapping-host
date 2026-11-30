#!/usr/bin/env python3
"""Invalidate affected generated ORB_SLAM3 objects without relying on mtimes."""
import argparse
import shlex
from pathlib import Path

SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx"}
# These code paths read the cross-thread failure latch or allocate LocalMapping.
# Keep their rebuild guaranteed even if copied/missing depfiles omit a header.
HEADER_FALLBACKS = {
    "include/LocalMapping.h": ("src/LocalMapping.cc", "src/Tracking.cc", "src/System.cc"),
}


def dependency_tokens(depfile):
    text = depfile.read_text().replace("\\\n", " ")
    # GCC/Clang Make depfiles escape spaces and other filename punctuation.
    # shlex treats those backslash escapes as part of the filename, not tokens.
    return [token.replace("$$", "$") for token in shlex.split(text, comments=False)]


def plan(root, changed_paths, required_sources=()):
    root = Path(root).resolve()
    changed = set()
    for item in changed_paths:
        path = Path(item)
        if not path.is_absolute(): path = root / path
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Changed source/header is outside the selected core: {path}")
        relative = resolved.relative_to(root).as_posix()
        if not relative.startswith(("src/", "include/")):
            raise ValueError(f"Expected a core src/ or include/ file: {path}")
        changed.add(relative)

    target = root / "build/CMakeFiles/ORB_SLAM3.dir"
    if not target.exists(): return []
    # Never follow a copied build/object symlink into another directory.
    if target.resolve() != target:
        raise ValueError(f"Refusing symlinked ORB_SLAM3 target directory: {target}")
    objects = sorted(target.rglob("*.o"))
    for obj in objects:
        if obj.is_symlink() or obj.resolve() != obj:
            raise ValueError(f"Refusing symlinked generated object: {obj}")
        if not obj.is_file():
            raise ValueError(f"Expected a regular generated object: {obj}")

    required = set(required_sources)
    for relative in changed:
        if Path(relative).suffix in SOURCE_SUFFIXES: required.add(relative)
        required.update(HEADER_FALLBACKS.get(relative, ()))
    for relative in required:
        if not relative.startswith("src/") or ".." in Path(relative).parts:
            raise ValueError(f"Invalid required core source: {relative}")

    selected = []
    for obj in objects:
        relative_object = obj.relative_to(target).as_posix()
        if relative_object.removesuffix(".o") in required:
            selected.append(obj)
            continue
        depfile = obj.with_name(obj.name + ".d")
        if not depfile.is_file(): continue
        tokens = dependency_tokens(depfile)
        # Matching the root-relative suffix also covers depfiles copied from a
        # different checkout path. Rebuild their affected objects conservatively.
        if any(token == str(root / relative) or token == relative or
               token.endswith("/" + relative)
               for token in tokens for relative in changed):
            selected.append(obj)
    return selected


def invalidate(root, changed_paths, required_sources=()):
    objects = plan(root, changed_paths, required_sources)
    for path in objects:
        path.unlink()
        print(f"Invalidated generated object: {path}")
    return objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "ORB_SLAM3")
    parser.add_argument("--apply", action="store_true", help="Remove only affected target .o files")
    parser.add_argument("--required-source", action="append", default=[], metavar="src/FILE.cc")
    parser.add_argument("changed", nargs="+", help="Changed src/ or include/ paths, relative to the core")
    args = parser.parse_args()
    if args.apply:
        objects = invalidate(args.root, args.changed, args.required_source)
    else:
        objects = plan(args.root, args.changed, args.required_source)
        for path in objects: print(f"Would invalidate generated object: {path}")
    print(f"Affected ORB_SLAM3 objects: {len(objects)}")


if __name__ == "__main__":
    main()
