"""Puts backend/ on sys.path and forces stub mode for the whole suite."""
import os

os.environ["WAN_STUB"] = "1"
os.environ.setdefault("WAN_MOUNT_UI", "0")
