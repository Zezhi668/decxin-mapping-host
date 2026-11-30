#!/usr/bin/env python3
"""Copy a time window from a completed DECXIN SQLite bag, without ROS setup.

Defaults to the first 140 seconds of decxin_bag_20261015_075402_593.
Times are seconds from the first recorded bag timestamp, using [start, end).
All topics, serialized payloads, original timestamps, QoS, and the saved decxin/
calibration/log directory are preserved. Output metadata is rebuilt for the cut.
Requires Python 3 and PyYAML (available with the workspace's system Python).
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile

from decxin_bag_metadata import finalize_bag, read_metadata


DEFAULT_BAG = (Path(__file__).resolve().parents[1] / "datasets_decxin" /
               "decxin_bag_20261015_075402_593")


def seconds(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("seconds must be finite and nonnegative")
    return number


def copy_window(database, target, first, stop):
    """Copy matching rows directly in SQLite; never deserialize sensor data."""
    connection = sqlite3.connect(target, uri=True)
    try:
        connection.execute("ATTACH DATABASE ? AS original",
                           (database.as_uri() + "?mode=ro",))
        tables = dict(connection.execute(
            "SELECT name,sql FROM original.sqlite_master WHERE type='table'"))
        if set(tables) != {"schema", "topics", "messages", "metadata"}:
            raise ValueError(f"Unsupported ROS 2 SQLite schema in {database}")
        count = connection.execute(
            "SELECT COUNT(*) FROM original.messages WHERE timestamp>=? AND timestamp<?",
            (first, stop)).fetchone()[0]
        if not count:
            return 0
        with connection:
            for statement in tables.values():
                connection.execute(statement)
            connection.execute("INSERT INTO schema SELECT * FROM original.schema")
            connection.execute("INSERT INTO topics SELECT * FROM original.topics")
            connection.execute(
                "INSERT INTO messages SELECT * FROM original.messages "
                "WHERE timestamp>=? AND timestamp<? ORDER BY id", (first, stop))
            # Embedded metadata describes the full recording; leave it empty.
            indexes = list(connection.execute(
                "SELECT sql FROM original.sqlite_master WHERE type='index' AND sql IS NOT NULL"))
            for (statement,) in indexes:
                connection.execute(statement)
        return count
    finally:
        connection.close()


def cut_bag(source, output, start=0.0, end=140.0):
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if not all(math.isfinite(value) and value >= 0 for value in (start, end)) or end <= start:
        raise ValueError("Require 0 <= start < end, with finite times")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if output.is_relative_to(source):
        raise ValueError("Output must be outside the source bag directory")
    if (source / ".recording_incomplete").exists():
        raise ValueError("Source is marked incomplete; finish/recover recording before cutting")
    info = read_metadata(source)
    origin = info["starting_time"]["nanoseconds_since_epoch"]
    first, stop = origin + round(start * 1e9), origin + round(end * 1e9)
    if first > origin + info["duration"]["nanoseconds"]:
        raise ValueError("Start time is beyond the recording")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + output.name + ".building_", dir=output.parent))
    try:
        total = 0
        for filename in info["relative_file_paths"]:
            database = (source / filename).resolve()
            if not database.is_relative_to(source) or Path(filename).name != filename:
                raise ValueError(f"Invalid source database path: {filename}")
            print(f"Checking/copying {filename}", flush=True)
            target = temporary / filename
            count = copy_window(database, target, first, stop)
            if count:
                total += count
                print(f"  Copied {count} messages", flush=True)
            else:
                target.unlink()
        if not total:
            raise ValueError("No messages in the requested interval")
        if (source / "decxin").is_dir():
            shutil.copytree(source / "decxin", temporary / "decxin")
        else:
            (temporary / "decxin").mkdir()
        report = {
            "source": str(source), "output": str(output),
            "start_seconds": start, "end_seconds": end,
            "time_basis": "recorded bag timestamps; offsets from original bag start; [start, end)",
            "first_allowed_timestamp_ns": first, "stop_timestamp_ns_exclusive": stop,
            "message_count": total,
            "serialized_payloads_and_timestamps": "unchanged",
            "source_logs": "Copied logs describe the full original recording, not just this cut.",
        }
        (temporary / "decxin/cut_report.json").write_text(json.dumps(report, indent=2) + "\n")
        metadata = finalize_bag(temporary)
        assert metadata["message_count"] == total
        # Publish only after all splits and metadata have been written successfully.
        if output.exists():
            raise ValueError(f"Output appeared while copying: {output}")
        temporary.rename(output)
        print(f"Saved: {output}\nMessages: {total}; actual duration: "
              f"{metadata['duration']['nanoseconds'] / 1e9:.6f} s", flush=True)
        return metadata
    except BaseException:
        shutil.rmtree(temporary)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", type=Path, default=DEFAULT_BAG)
    parser.add_argument("--start", type=seconds, default=0.0, help="start offset in seconds (default: 0)")
    parser.add_argument("--end", type=seconds, default=140.0, help="end offset in seconds, exclusive (default: 140)")
    parser.add_argument("--output", type=Path, help="new bag directory (default: SOURCE_cut_STARTs_ENDs)")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    output = args.output or source.with_name(f"{source.name}_cut_{args.start:g}s_{args.end:g}s")
    try:
        cut_bag(source, output, args.start, args.end)
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
