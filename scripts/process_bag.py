#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from rosbags.highlevel import AnyReader


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "out"


def read_topic_rows(bag_path: Path, topic: str) -> list[dict]:
    rows: list[dict] = []
    with AnyReader([bag_path]) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns:
            available = sorted({c.topic for c in reader.connections})
            raise RuntimeError(f"Topic {topic} not found. Available: {available}")

        for conn, t_ns, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            t = float(t_ns) * 1e-9
            row = {"t": t}

            # Example extraction patterns (adapt per your msg type)
            if hasattr(msg, "pose") and hasattr(msg.pose, "position"):
                row["x"] = float(msg.pose.position.x)
                row["y"] = float(msg.pose.position.y)
                row["z"] = float(msg.pose.position.z)

            if hasattr(msg, "twist") and hasattr(msg.twist, "linear"):
                row["vx"] = float(msg.twist.linear.x)
                row["vy"] = float(msg.twist.linear.y)
                row["vz"] = float(msg.twist.linear.z)

            rows.append(row)
    return rows


def to_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    df["t0"] = df["t"] - df["t"].iloc[0]
    if {"vx", "vy", "vz"}.issubset(df.columns):
        df["speed"] = np.sqrt(df["vx"] ** 2 + df["vy"] ** 2 + df["vz"] ** 2)
    return df


def export_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.9f")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bag", help="Path to bag (ROS2: folder, ROS1: .bag file)")
    parser.add_argument("--topic", required=True, help="Topic to extract, e.g. /klopsi00/odometry")
    args = parser.parse_args()

    bag_path = Path(args.bag).expanduser().resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = read_topic_rows(bag_path, args.topic)
    df = to_df(rows)

    # Export
    csv_path = OUT_DIR / "export.csv"
    export_csv(df, csv_path)
    print(f"Wrote {csv_path}")

    # Quick sanity plot
    if {"x", "y", "z"}.issubset(df.columns):
        plt.figure()
        plt.plot(df["t0"], df["x"], label="x")
        plt.plot(df["t0"], df["y"], label="y")
        plt.plot(df["t0"], df["z"], label="z")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()