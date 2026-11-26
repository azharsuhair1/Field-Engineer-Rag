"""Typed errors. Each carries an API error code, an HTTP status and an optional fix hint."""

from __future__ import annotations

ROLE_ENV_VARS = {
    "embed": "EMBED_MODEL",
    "vision": "VISION_MODEL",
    "text": "TEXT_MODEL",
    "figure": "FIGURE_MODEL",
    "judge": "JUDGE_MODEL (blank = TEXT_MODEL)",
}


class RagError(Exception):
    code = "error"
    http_status = 500

    def __init__(
        self,
        message: str,
        *,
        model: str | None = None,
        role: str | None = None,
        fix: str | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.model = model
        self.role = role
        self.fix = fix
        self.status = status

    def to_dict(self) -> dict:
        err: dict = {"code": self.code, "message": self.message}
        if self.model:
            err["model"] = self.model
        if self.fix:
            err["fix"] = self.fix
        return {"error": err}


class ConfigError(RagError):
    code = "config_error"
    http_status = 503


class IndexModelMismatch(ConfigError):
    pass


class UpstreamModelError(RagError):
    code = "upstream_model_error"
    http_status = 502


class ModelRetiredError(UpstreamModelError):
    """The slug is retired, unknown or has no endpoints (OpenRouter 404, or 400 'not a valid model ID')."""

    def __init__(self, model: str, role: str, detail: str = "", status: int = 404) -> None:
        env_var = ROLE_ENV_VARS.get(role, "the model slug")
        super().__init__(
            f"{role} model '{model}' is not available ({detail or 'No endpoints found'}): "
            f"the slug is retired or invalid, not a bug in your code.",
            model=model,
            role=role,
            fix=f"Set {env_var} in rag/.env to a live slug "
            "(see https://openrouter.ai/api/v1/models?max_price=0).",
            status=status,
        )


class ProvenanceError(RagError):
    code = "provenance_error"
    http_status = 422
