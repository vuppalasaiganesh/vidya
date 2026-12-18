"""Unified plugin & connector registry for Vidya with health checks, retries, and circuit breakers.

Load Python or MCP-backed plugins from a manifest file or directory:

    {
      "plugins": [
        {
          "name": "jira",
          "version": "1.0.0",
          "description": "Issue tracker connector",
          "entry": "my_jira_plugin:build",
          "enabled": true,
          "config": {"token": "$JIRA_TOKEN"},
          "risk": {"search_issues": "read", "create_issue": "send"}
        }
      ]
    }

Safety rules:
* Unknown risk levels default to `send` (requires human approval).
* Retries apply ONLY to read-only / network tools (`read`, `network`), never to
  side-effect tools (`write`, `exec`, `control`, `send`, `cloud`, `self`).
* A per-plugin circuit breaker trips after repeated failures so a broken
  connector never stalls an agent loop.
"""
from dataclasses import dataclass, field
import importlib
import json
import os
from pathlib import Path
import time
from typing import Callable

from agents import RISKS, Tool

RETRYABLE_RISKS = ("read", "network")
TRANSIENT_ERRORS = (TimeoutError, ConnectionError, OSError)


class CircuitBreaker:
    """Trips open after consecutive failures and probes again after cooldown."""

    def __init__(self, failure_threshold=3, recovery_seconds=30.0, clock=time.monotonic):
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_seconds = max(0.0, float(recovery_seconds))
        self._clock = clock
        self.failures = 0
        self.opened_at = None

    @property
    def is_open(self):
        if self.opened_at is None:
            return False
        if self._clock() - self.opened_at >= self.recovery_seconds:
            return False  # half-open: allow one probe
        return True

    def record_success(self):
        self.failures = 0
        self.opened_at = None

    def record_failure(self):
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = self._clock()


def _expand_config(obj):
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    if isinstance(obj, list):
        return [_expand_config(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _expand_config(v) for k, v in obj.items()}
    return obj


def resilient_tool(tool, breaker=None, retries=2, backoff=0.05, sleep=time.sleep):
    """Wrap a Tool with circuit-breaker protection and safe retries for read/network risks."""
    max_attempts = (1 + max(0, int(retries))) if tool.risk in RETRYABLE_RISKS else 1

    def wrapped(**kwargs):
        if breaker is not None and breaker.is_open:
            raise RuntimeError(f"Connector for {tool.name} is temporarily paused after repeated failures.")
        last_exc = None
        for attempt in range(max_attempts):
            try:
                out = tool.run(**kwargs)
                if breaker is not None:
                    breaker.record_success()
                return out
            except TRANSIENT_ERRORS as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    sleep(backoff * (2 ** attempt))
                    continue
                if breaker is not None:
                    breaker.record_failure()
                raise
            except Exception:
                if breaker is not None:
                    breaker.record_failure()
                raise
        raise last_exc  # pragma: no cover

    return Tool(
        name=tool.name,
        description=tool.description,
        parameters=tool.parameters,
        run=wrapped,
        risk=tool.risk if tool.risk in RISKS else "send",
        untrusted=tool.untrusted,
        check=tool.check,
        explain=tool.explain,
    )


@dataclass
class RegisteredPlugin:
    name: str
    version: str
    description: str
    tools: list
    breaker: CircuitBreaker
    health_fn: Callable = None
    close_fn: Callable = None
    enabled: bool = True
    meta: dict = field(default_factory=dict)


class PluginRegistry:
    """Discovers, validates, monitors, and exposes tools from plugins and connectors."""

    def __init__(self, clock=time.monotonic, sleep=time.sleep):
        self._plugins = {}
        self._clock = clock
        self._sleep = sleep

    def register(self, name, tools, version="1.0.0", description="", health=None, close=None,
                 enabled=True, retries=2, failure_threshold=3, recovery_seconds=30.0,
                 risk_overrides=None, prefix=True, untrusted=None, meta=None):
        if not name or not isinstance(name, str):
            raise ValueError("Plugin name must be a non-empty string.")
        overrides = dict(risk_overrides or {})
        for tname, risk in overrides.items():
            if risk not in RISKS:
                raise ValueError(f"Risk for {tname} must be one of {RISKS}.")
        breaker = CircuitBreaker(failure_threshold, recovery_seconds, clock=self._clock)
        wrapped = []
        for t in tools:
            raw_name = t.name
            full_name = (f"{name}.{raw_name}" if prefix and not raw_name.startswith(f"{name}.") else raw_name)[:64]
            risk = overrides.get(raw_name, overrides.get(full_name, t.risk))
            if risk not in RISKS:
                risk = "send"
            cloned = Tool(
                name=full_name,
                description=t.description[:500],
                parameters=t.parameters,
                run=t.run,
                risk=risk,
                untrusted=t.untrusted if untrusted is None else bool(untrusted),
                check=t.check,
                explain=t.explain,
            )
            wrapped.append(resilient_tool(cloned, breaker=breaker, retries=retries, sleep=self._sleep))
        self._plugins[name] = RegisteredPlugin(
            name=name, version=version, description=description, tools=wrapped,
            breaker=breaker, health_fn=health, close_fn=close, enabled=enabled, meta=dict(meta or {}),
        )
        return self._plugins[name]

    def load_entry(self, entry_spec, config=None):
        if ":" not in str(entry_spec):
            raise ValueError("Plugin entry must be in 'module.path:callable' format.")
        mod_name, attr = str(entry_spec).split(":", 1)
        mod = importlib.import_module(mod_name)
        factory = getattr(mod, attr)
        result = factory(_expand_config(config or {}))
        if isinstance(result, dict):
            return result.get("tools", []), result.get("health"), result.get("close")
        return list(result), None, None

    def load_manifest(self, path):
        raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        entries = raw["plugins"] if isinstance(raw, dict) and "plugins" in raw else [raw]
        loaded = []
        for item in entries:
            if not isinstance(item, dict) or not item.get("name"):
                raise ValueError(f"Invalid plugin manifest entry in {path}.")
            if item.get("enabled", True) is False:
                continue
            name = item["name"]
            if "mcp" in item:
                from mcp_client import connect_entry
                tools, server = connect_entry(name, item["mcp"])
                reg = self.register(
                    name, tools,
                    version=item.get("version", "1.0.0"),
                    description=item.get("description", f"MCP connector {name}"),
                    health=server.alive, close=server.close,
                    retries=item.get("retries", 2),
                    failure_threshold=item.get("failure_threshold", 3),
                    recovery_seconds=item.get("recovery_seconds", 30.0),
                    risk_overrides=item.get("risk"), prefix=False, untrusted=True,
                )
            else:
                tools, health_fn, close_fn = self.load_entry(item["entry"], item.get("config"))
                reg = self.register(
                    name, tools,
                    version=item.get("version", "1.0.0"),
                    description=item.get("description", ""),
                    health=health_fn, close=close_fn,
                    retries=item.get("retries", 2),
                    failure_threshold=item.get("failure_threshold", 3),
                    recovery_seconds=item.get("recovery_seconds", 30.0),
                    risk_overrides=item.get("risk"),
                    prefix=item.get("prefix", True),
                    untrusted=item.get("untrusted"),
                )
            loaded.append(reg)
        return loaded

    def load_path(self, path):
        p = Path(path).expanduser()
        if p.is_dir():
            loaded = []
            for file in sorted(p.glob("*.plugin.json")):
                loaded += self.load_manifest(file)
            return loaded
        return self.load_manifest(p)

    def tools(self, only=()):
        allowed = set(only)
        out, seen = [], set()
        for name, plug in self._plugins.items():
            if not plug.enabled or (allowed and name not in allowed):
                continue
            for t in plug.tools:
                if t.name not in seen:
                    seen.add(t.name)
                    out.append(t)
        return out

    def health(self):
        report = {}
        for name, plug in self._plugins.items():
            ok, detail = True, "ok"
            if plug.health_fn is not None:
                try:
                    res = plug.health_fn()
                    if isinstance(res, dict):
                        ok = bool(res.get("ok", True))
                        detail = str(res.get("detail", "ok" if ok else "unhealthy"))
                    else:
                        ok = bool(res)
                        detail = "ok" if ok else "unhealthy"
                except Exception as exc:
                    ok, detail = False, f"{type(exc).__name__}: {exc}"
            report[name] = dict(
                ok=ok and not plug.breaker.is_open,
                enabled=plug.enabled,
                version=plug.version,
                description=plug.description,
                tools=[t.name for t in plug.tools],
                circuit_open=plug.breaker.is_open,
                failures=plug.breaker.failures,
                detail=detail,
            )
        return report

    def close(self):
        for plug in self._plugins.values():
            if plug.close_fn is not None:
                try:
                    plug.close_fn()
                except Exception:
                    pass
