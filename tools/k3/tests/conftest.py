"""Ensure portable sys.path setup when pytest collects tools/k3/tests."""

from _k3_test_env import ensure_k3_syspath

ensure_k3_syspath()
