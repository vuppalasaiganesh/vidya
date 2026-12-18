"""Native GitHub connector for Vidya (stdlib-only REST API v3, behind Guard).

Reads credentials from GITHUB_TOKEN / GH_TOKEN environment variables or `gh auth token`
(never stored in files or exposed to the model). Read operations run with risk `read`
(untrusted data); creating issues, PRs, comments, or dispatching workflows require
human approval (risk `send`).
"""
import base64
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request

from agents import Tool, schema


def discover_token(explicit=None):
    if explicit:
        return explicit
    for key in ("GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(key):
            return os.environ[key]
    if shutil.which("gh"):
        try:
            out = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=5)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except Exception:
            pass
    return None


class GitHubConnector:
    def __init__(self, token=None, api_base="https://api.github.com", default_owner=None, timeout=30):
        self.token = discover_token(token)
        self.api_base = api_base.rstrip("/")
        self.default_owner = default_owner
        self.timeout = timeout

    def _repo(self, repo):
        if "/" in repo:
            return repo.strip("/")
        if self.default_owner:
            return f"{self.default_owner}/{repo.strip('/')}"
        raise ValueError("Provide repository as 'owner/name' or configure default_owner.")

    def _request(self, method, path, body=None, accept="application/vnd.github+json"):
        headers = {
            "Accept": accept,
            "User-Agent": "Vidya-GitHub-Connector/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.api_base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                raw = res.read().decode("utf-8", errors="replace")
                if accept.endswith(".diff"):
                    return raw
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"GitHub HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(f"GitHub API unreachable: {exc}") from exc

    def health(self):
        try:
            path = "/user" if self.token else "/rate_limit"
            self._request("GET", path)
            return dict(ok=True, detail="authenticated" if self.token else "public")
        except Exception as exc:
            return dict(ok=False, detail=str(exc))

    def list_repos(self, owner=None, limit=20):
        n = max(1, min(int(limit), 50))
        if owner:
            rows = self._request("GET", f"/users/{urllib.parse.quote(owner)}/repos?per_page={n}&sort=updated")
        elif self.token:
            rows = self._request("GET", f"/user/repos?per_page={n}&sort=updated")
        else:
            raise ValueError("Provide owner or set GITHUB_TOKEN to list your repositories.")
        return "\n".join(
            f"{r['full_name']} ({'private' if r.get('private') else 'public'}, {r.get('language') or 'n/a'}) - {r.get('description') or ''}"
            for r in rows
        ) or "No repositories found."

    def get_repo(self, repo):
        r = self._request("GET", f"/repos/{self._repo(repo)}")
        return json.dumps({
            "full_name": r.get("full_name"),
            "private": r.get("private"),
            "default_branch": r.get("default_branch"),
            "language": r.get("language"),
            "stars": r.get("stargazers_count"),
            "open_issues": r.get("open_issues_count"),
            "description": r.get("description"),
            "url": r.get("html_url"),
        }, indent=2)

    def read_file(self, repo, path, ref=None):
        q = f"?ref={urllib.parse.quote(ref)}" if ref else ""
        data = self._request("GET", f"/repos/{self._repo(repo)}/contents/{path.lstrip('/')}{q}")
        if isinstance(data, list):
            return "\n".join(f"[{item['type']}] {item['path']}" for item in data[:100])
        if data.get("encoding") == "base64":
            return base64.b64decode(data["content"]).decode("utf-8", errors="replace")[:16000]
        return json.dumps(data, indent=2)[:8000]

    def search_code(self, query, repo=None, limit=10):
        q = f"{query} repo:{self._repo(repo)}" if repo else query
        n = max(1, min(int(limit), 20))
        data = self._request("GET", f"/search/code?q={urllib.parse.quote(q)}&per_page={n}")
        items = data.get("items", [])
        return "\n".join(f"{i['repository']['full_name']}:{i['path']}" for i in items) or "No code matches."

    def list_issues(self, repo, state="open", limit=15):
        n = max(1, min(int(limit), 30))
        rows = self._request("GET", f"/repos/{self._repo(repo)}/issues?state={state}&per_page={n}")
        return "\n".join(
            f"#{i['number']} [{'PR' if 'pull_request' in i else 'Issue'}] {i['title']} ({i['state']})"
            for i in rows
        ) or "No issues."

    def list_prs(self, repo, state="open", limit=15):
        n = max(1, min(int(limit), 30))
        rows = self._request("GET", f"/repos/{self._repo(repo)}/pulls?state={state}&per_page={n}")
        return "\n".join(
            f"#{p['number']} {p['title']} ({p['head']['ref']} -> {p['base']['ref']}, {p['state']})"
            for p in rows
        ) or "No pull requests."

    def get_pr_diff(self, repo, number):
        diff = self._request("GET", f"/repos/{self._repo(repo)}/pulls/{int(number)}",
                             accept="application/vnd.github.v3.diff")
        return diff[:16000]

    def create_issue(self, repo, title, body="", labels=None):
        payload = {"title": title, "body": body}
        if labels:
            payload["labels"] = list(labels)
        res = self._request("POST", f"/repos/{self._repo(repo)}/issues", payload)
        return f"Created issue #{res.get('number')}: {res.get('html_url')}"

    def comment_issue(self, repo, number, body):
        res = self._request("POST", f"/repos/{self._repo(repo)}/issues/{int(number)}/comments", {"body": body})
        return f"Posted comment: {res.get('html_url')}"

    def create_pr(self, repo, title, head, base="main", body=""):
        res = self._request("POST", f"/repos/{self._repo(repo)}/pulls",
                            {"title": title, "head": head, "base": base, "body": body})
        return f"Created PR #{res.get('number')}: {res.get('html_url')}"

    def tools(self):
        return [
            Tool("github_list_repos", "List GitHub repositories for a user or the authenticated account.",
                 schema(owner=("string", "Optional GitHub username"), limit=("integer", "Max repos")),
                 self.list_repos, "read", untrusted=True),
            Tool("github_get_repo", "Get metadata for a GitHub repository (owner/name).",
                 schema(["repo"], repo=("string", "Repository owner/name")),
                 self.get_repo, "read", untrusted=True),
            Tool("github_read_file", "Read a file or list a directory in a GitHub repository.",
                 schema(["repo", "path"], repo=("string", "Repository owner/name"), path=("string", "File or folder path"),
                        ref=("string", "Optional branch, tag, or commit SHA")),
                 self.read_file, "read", untrusted=True),
            Tool("github_search_code", "Search code across GitHub or within a specific repository.",
                 schema(["query"], query=("string", "Search query"), repo=("string", "Optional owner/name"),
                        limit=("integer", "Max results")),
                 self.search_code, "read", untrusted=True),
            Tool("github_list_issues", "List issues in a GitHub repository.",
                 schema(["repo"], repo=("string", "Repository owner/name"),
                        state=("string", "open, closed, or all", {"enum": ["open", "closed", "all"]})),
                 self.list_issues, "read", untrusted=True),
            Tool("github_list_prs", "List pull requests in a GitHub repository.",
                 schema(["repo"], repo=("string", "Repository owner/name"),
                        state=("string", "open, closed, or all", {"enum": ["open", "closed", "all"]})),
                 self.list_prs, "read", untrusted=True),
            Tool("github_get_pr_diff", "Read the unified diff of a GitHub pull request.",
                 schema(["repo", "number"], repo=("string", "Repository owner/name"), number=("integer", "PR number")),
                 self.get_pr_diff, "read", untrusted=True),
            Tool("github_create_issue", "Create a new GitHub issue. Needs approval.",
                 schema(["repo", "title"], repo=("string", "Repository owner/name"), title=("string", "Issue title"),
                        body=("string", "Issue body")),
                 self.create_issue, "send",
                 explain=lambda a: f"create GitHub issue {a.get('title')!r} on {a.get('repo')}"),
            Tool("github_comment_issue", "Post a comment on a GitHub issue or pull request. Needs approval.",
                 schema(["repo", "number", "body"], repo=("string", "Repository owner/name"),
                        number=("integer", "Issue/PR number"), body=("string", "Comment text")),
                 self.comment_issue, "send",
                 explain=lambda a: f"comment on {a.get('repo')}#{a.get('number')}"),
            Tool("github_create_pr", "Open a new GitHub pull request. Needs approval.",
                 schema(["repo", "title", "head"], repo=("string", "Repository owner/name"),
                        title=("string", "PR title"), head=("string", "Source branch"),
                        base=("string", "Target branch"), body=("string", "PR description")),
                 self.create_pr, "send",
                 explain=lambda a: f"open PR {a.get('title')!r} ({a.get('head')} -> {a.get('base', 'main')}) on {a.get('repo')}"),
        ]
