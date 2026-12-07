"""A virtual compute queue with resource accounting and job history."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_ACTIVE = frozenset({"queued", "running"})
_DEFAULT: dict[str, Any] = {
    "users": {"dispatch": "shade-queue"},
    "clusters": {"GRID31": {"name": "Glass render grid", "slots": 4}},
    "jobs": {
        "JOB701": {
            "cluster_id": "GRID31",
            "name": "Draft thumbnails",
            "slots": 3,
            "status": "queued",
            "env": {},
            "priority": "normal",
            "logs": ["Waiting for a worker."],
            "archived": False,
        }
    },
    "current_user": None,
    "next_job_num": 702,
}


class ComputeGridAPI:
    """Maintain quotas and simulate job submission, review, and retirement."""

    def __init__(self) -> None:
        self.users: dict[str, str] = {}
        self.clusters: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.current_user: str | None = None
        self.next_job_num: int = 1

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.users, self.clusters, self.jobs = state["users"], state["clusters"], state["jobs"]
        self.current_user, self.next_job_num = state["current_user"], state["next_job_num"]
        if long_context:
            cluster = "GRIDARCH"
            self.clusters.setdefault(cluster, {"name": "Archive queue", "slots": 24})
            for idx in range(state.get("rich_context_records", 63)):
                row = archive_record(
                    idx,
                    ("sheet rendering", "asset inventory", "proof comparison", "thumbnail review"),
                    "Check the artifact summary and confirm the manifest before filing.",
                )
                self.jobs.setdefault(
                    f"JOBARCH{idx:04d}",
                    {
                        "cluster_id": cluster,
                        "name": row["title"],
                        "slots": 1,
                        "status": "succeeded",
                        "env": {},
                        "priority": "normal",
                        "logs": [row["note"]],
                        "archived": True,
                        "date": row["date"],
                        "artifact": f"manifest-{row['reference']}.json",
                    },
                )

    def _job(self, job_id: str) -> dict[str, Any] | None:
        return self.jobs.get(job_id) if self.current_user is not None else None

    def _result(self, job_id: str) -> dict[str, Any]:
        return {"job_id": job_id, **deepcopy(self.jobs[job_id])}

    def grid_login(self, username: str, passcode: str) -> dict[str, Any]:
        """Authenticate a compute queue operator.

        Args:
            username: Compute queue operator name.
            passcode: Exact simulator account passcode.

        Returns:
            Result containing username, or a structured error.
        """
        if username not in self.users or self.users[username] != passcode:
            return {"error": "Invalid compute queue credentials."}
        self.current_user = username
        return {"username": username}

    def grid_list_clusters(self) -> dict[str, Any]:
        """List available clusters and configured slot capacities.

        Returns:
            Result containing clusters, or a structured error.
        """
        if self.current_user is None:
            return {"error": "Sign in to view compute clusters."}
        return {"clusters": [{"cluster_id": key, **row} for key, row in sorted(self.clusters.items())]}

    def grid_quota(self, cluster_id: str) -> dict[str, Any]:
        """Read current total, used, and free slots on a cluster.

        Args:
            cluster_id: Cluster ID from the cluster list.

        Returns:
            Result containing cluster id, total, used, free, or a structured error.
        """
        if self.current_user is None or cluster_id not in self.clusters:
            return {"error": "An accessible existing cluster is required."}
        total = self.clusters[cluster_id]["slots"]
        used = sum(
            job["slots"] for job in self.jobs.values() if job["cluster_id"] == cluster_id and job["status"] in _ACTIVE
        )
        return {"cluster_id": cluster_id, "total": total, "used": used, "free": total - used}

    def grid_list_jobs(
        self, keyword: str = "", cluster_id: str = "", status: str = "", include_archived: bool = False
    ) -> dict[str, Any]:
        """List jobs by name, cluster, status, and archive visibility.

        Args:
            keyword: Case-insensitive substring filter, or empty for all.
            cluster_id: Optional exact cluster ID, or empty for all clusters.
            status: Exact status filter, or empty for all.
            include_archived: Whether to include archived records.

        Returns:
            Result containing jobs, or a structured error.
        """
        if self.current_user is None or (cluster_id and cluster_id not in self.clusters):
            return {"error": "Sign in and choose a known cluster if filtering by cluster."}
        return {
            "jobs": [
                self._result(key)
                for key, row in sorted(self.jobs.items())
                if keyword.casefold() in row["name"].casefold()
                and (not cluster_id or row["cluster_id"] == cluster_id)
                and (not status or row["status"] == status)
                and (include_archived or not row["archived"])
            ]
        }

    def grid_get_job(self, job_id: str) -> dict[str, Any]:
        """Read one job with its current settings and status.

        Args:
            job_id: Job ID returned by search or submission.

        Returns:
            Result containing job id, cluster id, status, env, logs, or a structured error.
        """
        return (
            self._result(job_id)
            if self._job(job_id) is not None
            else {"error": "Unknown job or authentication required."}
        )

    def grid_logs(self, job_id: str) -> dict[str, Any]:
        """Read the chronological log for one accessible job.

        Args:
            job_id: Job ID returned by search or submission.

        Returns:
            Result containing job id, logs, or a structured error.
        """
        job = self._job(job_id)
        return (
            {"job_id": job_id, "logs": list(job["logs"])}
            if job
            else {"error": "Unknown job or authentication required."}
        )

    def grid_submit(self, cluster_id: str, name: str, slots: int) -> dict[str, Any]:
        """Queue a new job if its slot request fits the available quota.

        Args:
            cluster_id: Cluster ID from the cluster list.
            name: Exact name for the record or name substring when searching.
            slots: Positive number of cluster slots.

        Returns:
            Result containing job id, cluster id, slots, status, or a structured error.
        """
        quota = self.grid_quota(cluster_id)
        if "error" in quota:
            return quota
        if not name.strip() or not 0 < slots <= quota["free"]:
            return {"error": f"A job name and positive request within {quota['free']} free slots are required."}
        key = f"JOB{self.next_job_num}"
        while key in self.jobs:
            self.next_job_num += 1
            key = f"JOB{self.next_job_num}"
        self.next_job_num += 1
        self.jobs[key] = {
            "cluster_id": cluster_id,
            "name": name,
            "slots": slots,
            "status": "queued",
            "env": {},
            "priority": "normal",
            "logs": ["Job accepted into the queue."],
            "archived": False,
        }
        return self._result(key)

    def grid_cancel(self, job_id: str) -> dict[str, Any]:
        """Cancel a queued or running job and free its quota.

        Args:
            job_id: Job ID returned by search or submission.

        Returns:
            Result containing job id, status, or a structured error.
        """
        job = self._job(job_id)
        if job is None or job["status"] not in _ACTIVE:
            return {"error": "Only a queued or running job can be cancelled."}
        job["status"] = "cancelled"
        job["logs"].append("Job cancelled by operator.")
        return self._result(job_id)

    def grid_retry(self, job_id: str) -> dict[str, Any]:
        """Queue a failed or cancelled job again if the quota permits.

        Args:
            job_id: Job ID returned by search or submission.

        Returns:
            Result containing job id, status, or a structured error.
        """
        job = self._job(job_id)
        if job is None or job["status"] not in {"failed", "cancelled"} or job["archived"]:
            return {"error": "Choose a failed or cancelled job with an active record."}
        if job["slots"] > self.grid_quota(job["cluster_id"])["free"]:
            return {"error": "The cluster lacks the free slots to retry this job."}
        job["status"] = "queued"
        job["logs"].append("Job retry accepted.")
        return self._result(job_id)

    def grid_set_env(self, job_id: str, variable: str, value: str) -> dict[str, Any]:
        """Set a virtual configuration variable on a queued job.

        Args:
            job_id: Job ID returned by search or submission.
            variable: Virtual configuration variable name.
            value: Exact virtual configuration value.

        Returns:
            Result containing job id, env, or a structured error.
        """
        job = self._job(job_id)
        if job is None or job["status"] != "queued" or not variable.isidentifier():
            return {"error": "Choose a queued job and a valid variable name."}
        job["env"][variable] = value
        return self._result(job_id)

    def grid_set_priority(self, job_id: str, priority: str) -> dict[str, Any]:
        """Set low, normal, or high priority for a queued job.

        Args:
            job_id: Job ID returned by search or submission.
            priority: Queue priority, low, normal, or high.

        Returns:
            Result containing job id, priority, or a structured error.
        """
        job = self._job(job_id)
        if job is None or job["status"] != "queued" or priority not in {"low", "normal", "high"}:
            return {"error": "A queued job and a supported priority are required."}
        job["priority"] = priority
        return self._result(job_id)

    def grid_archive(self, job_id: str) -> dict[str, Any]:
        """Archive artifacts for a completed job.

        Args:
            job_id: Job ID returned by search or submission.

        Returns:
            Result containing job id, archived, or a structured error.
        """
        job = self._job(job_id)
        if job is None or job["status"] not in {"succeeded", "failed", "cancelled"}:
            return {"error": "Only completed job artifacts can be archived."}
        job["archived"] = True
        return self._result(job_id)


FUNC_DOCS = [
    tool_doc(
        "grid_login",
        "Authenticate a compute queue operator.",
        {
            "username": ("string", "Compute queue operator name."),
            "passcode": ("string", "Exact simulator account passcode."),
        },
        {"username": ("string", "Username.")},
    ),
    tool_doc(
        "grid_list_clusters",
        "List available clusters and configured slot capacities.",
        {},
        {"clusters": ("array", "Clusters.")},
    ),
    tool_doc(
        "grid_quota",
        "Read current total, used, and free slots on a cluster.",
        {"cluster_id": ("string", "Cluster ID from the cluster list.")},
        {
            "cluster_id": ("string", "Cluster id."),
            "total": ("integer", "Calculated total."),
            "used": ("integer", "Used."),
            "free": ("integer", "Free."),
        },
    ),
    tool_doc(
        "grid_list_jobs",
        "List jobs by name, cluster, status, and archive visibility.",
        {
            "keyword": ("string", "Case-insensitive substring filter, or empty for all."),
            "cluster_id": ("string", "Optional exact cluster ID, or empty for all clusters."),
            "status": ("string", "Exact status filter, or empty for all."),
            "include_archived": ("boolean", "Whether to include archived records."),
        },
        {"jobs": ("array", "Jobs.")},
        defaults={"keyword": "", "cluster_id": "", "status": "", "include_archived": False},
    ),
    tool_doc(
        "grid_get_job",
        "Read one job with its current settings and status.",
        {"job_id": ("string", "Job ID returned by search or submission.")},
        {
            "job_id": ("string", "Job id."),
            "cluster_id": ("string", "Cluster id."),
            "status": ("string", "Current lifecycle status."),
            "env": ("dict", "Env."),
            "logs": ("array", "Job log lines in chronological order."),
        },
    ),
    tool_doc(
        "grid_logs",
        "Read the chronological log for one accessible job.",
        {"job_id": ("string", "Job ID returned by search or submission.")},
        {"job_id": ("string", "Job id."), "logs": ("array", "Job log lines in chronological order.")},
    ),
    tool_doc(
        "grid_submit",
        "Queue a new job if its slot request fits the available quota.",
        {
            "cluster_id": ("string", "Cluster ID from the cluster list."),
            "name": ("string", "Exact name for the record or name substring when searching."),
            "slots": ("integer", "Positive number of cluster slots."),
        },
        {
            "job_id": ("string", "Job id."),
            "cluster_id": ("string", "Cluster id."),
            "slots": ("integer", "Available times or allocated slot count."),
            "status": ("string", "Current lifecycle status."),
        },
    ),
    tool_doc(
        "grid_cancel",
        "Cancel a queued or running job and free its quota.",
        {"job_id": ("string", "Job ID returned by search or submission.")},
        {"job_id": ("string", "Job id."), "status": ("string", "Current lifecycle status.")},
    ),
    tool_doc(
        "grid_retry",
        "Queue a failed or cancelled job again if the quota permits.",
        {"job_id": ("string", "Job ID returned by search or submission.")},
        {"job_id": ("string", "Job id."), "status": ("string", "Current lifecycle status.")},
    ),
    tool_doc(
        "grid_set_env",
        "Set a virtual configuration variable on a queued job.",
        {
            "job_id": ("string", "Job ID returned by search or submission."),
            "variable": ("string", "Virtual configuration variable name."),
            "value": ("string", "Exact virtual configuration value."),
        },
        {"job_id": ("string", "Job id."), "env": ("dict", "Env.")},
    ),
    tool_doc(
        "grid_set_priority",
        "Set low, normal, or high priority for a queued job.",
        {
            "job_id": ("string", "Job ID returned by search or submission."),
            "priority": ("string", "Queue priority, low, normal, or high."),
        },
        {"job_id": ("string", "Job id."), "priority": ("string", "Priority.")},
    ),
    tool_doc(
        "grid_archive",
        "Archive artifacts for a completed job.",
        {"job_id": ("string", "Job ID returned by search or submission.")},
        {"job_id": ("string", "Job id."), "archived": ("boolean", "Archived.")},
    ),
]
