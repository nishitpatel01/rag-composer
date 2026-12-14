"""Vertex AI GenAI Evaluation Service (``:evaluateInstances``) client and judge adapter.

Calls the official Vertex AI REST endpoint:
``https://{location}-aiplatform.googleapis.com/v1beta1/projects/{project}/locations/{location}:evaluateInstances``
across the three managed RAG evaluation rubrics in parallel:
1. ``GROUNDEDNESS`` (``groundednessInput`` -> ``groundednessResult``, [0, 1]) -> ``groundedness``
2. ``QUESTION_ANSWERING_QUALITY`` (``questionAnsweringQualityInput`` -> ``questionAnsweringQualityResult``, Likert 1–5) -> ``qa_relevance``
3. ``FULFILLMENT`` (``fulfillmentInput`` -> ``fulfillmentResult``, Likert 1–5 over retrieved evidence) -> ``context_precision``

Supports both:
* Synchronous ``evaluate(...)`` via ``ThreadPoolExecutor(max_workers=3)`` with ``_MetricCancelledError``,
  immediate ``cancel_event.wait(delay)`` backoff wakeup, zero root-cause exception masking, and
  canonical ``EVAL_METRIC_NAMES`` output ordering.
* Native asynchronous ``evaluate_async(...)`` via ``asyncio.gather`` with immediate sibling
  cancellation propagation, clean outer-cancellation teardown, zero exception masking, and
  canonical ``EVAL_METRIC_NAMES`` ordering.

Pure-Python helpers (URL/request builders, normalizers, prompt parser) import with zero third-party
dependencies; ``httpx`` and ``rag_composer.clients`` are imported lazily on live calls.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import math
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from rag_composer.core.config import DEFAULT_JUDGE_TIMEOUT_SECONDS, JudgeConfig
from rag_composer.core.models import EvalMetrics
from rag_composer.core.pricing import PRICE_TABLE, ModelPrice
from rag_composer.evaluation.judges import (
    MAX_RATIONALE_CHARS,
    PROVIDER_VERTEX_GENAI_EVAL,
    VERTEX_GENAI_EVAL_MODEL_ID,
    JudgeError,
    JudgeHTTPError,
    JudgeResponseError,
    JudgeResult,
    JudgeVerdict,
    VertexEvalResult,
)
from rag_composer.recording.redaction import PROJECT_NUMBER_PLACEHOLDER

if TYPE_CHECKING:
    import httpx

    from rag_composer.clients.auth import TokenCallable, TokenProvider
    from rag_composer.clients.registry import AsyncSendFn, ClientRegistry, SyncSendFn

EVAL_METRIC_NAMES: tuple[str, ...] = (
    "GROUNDEDNESS",
    "QUESTION_ANSWERING_QUALITY",
    "FULFILLMENT",
)
RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS: int = 3
BACKOFF_BASE_SECONDS: float = 1.0
_MIN_ATTEMPT_SECONDS: float = 1.0
_MAX_ERROR_BODY_CHARS: int = 500
_EMPTY_CONTEXT_PLACEHOLDER: str = "[no retrieved context]"
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")
_PROMPT_PARSE_RE = re.compile(
    r"Query:\s*(?P<query>.*?)\n"
    r"Reference Answer:\s*(?P<reference>.*?)\n"
    r"Retrieved Context:\n<untrusted_retrieved_context>\n(?P<context>.*?)\n</untrusted_retrieved_context>\n"
    r"Candidate Answer:\n<untrusted_candidate_answer>\n(?P<answer>.*?)\n</untrusted_candidate_answer>",
    re.DOTALL,
)
_METRIC_RESULT_KEYS: dict[str, tuple[str, str, str]] = {
    "GROUNDEDNESS": ("groundednessResult", "groundedness_result", "Groundedness"),
    "QUESTION_ANSWERING_QUALITY": (
        "questionAnsweringQualityResult",
        "question_answering_quality_result",
        "QA Quality",
    ),
    "FULFILLMENT": ("fulfillmentResult", "fulfillment_result", "Context Fulfillment"),
}


class _MetricCancelledError(Exception):
    """Internal signal that a sibling metric already failed fatally and cancelled this worker."""


def evaluate_instances_url(project_id: str, location: str) -> str:
    """Build the regional (or global) Vertex AI v1beta1 ``:evaluateInstances`` REST URL."""
    for name, value in (("project_id", project_id), ("location", location)):
        if not isinstance(value, str) or not value.strip() or not _SAFE_SEGMENT_RE.fullmatch(value.strip()):
            raise ValueError(f"{name} must be a non-empty safe GCP identifier, got {value!r}")
    proj = project_id.strip()
    loc = location.strip()
    host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
    return f"https://{host}/v1beta1/projects/{proj}/locations/{loc}:evaluateInstances"


def redact_eval_error(message: str, project_id: str) -> str:
    """Redact both ``project_id`` and ``projects/<number>`` resource identifiers."""
    out = str(message or "")
    proj = (project_id or "").strip()
    if proj:
        out = out.replace(proj, "${GCP_PROJECT_ID}")
    return _PROJECT_NUMBER_RE.sub(PROJECT_NUMBER_PLACEHOLDER, out)


def normalize_groundedness_score(raw_score: Any) -> float:
    """Validate and round a ``GROUNDEDNESS`` score in [0.0, 1.0]."""
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raise JudgeResponseError(f"GROUNDEDNESS score must be numeric, got {raw_score!r}")
    val = float(raw_score)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise JudgeResponseError(f"GROUNDEDNESS score must be in [0.0, 1.0], got {val}")
    return round(val, 3)


def normalize_likert_score(raw_score: Any, metric_name: str) -> float:
    """Normalize a Vertex AI Likert [1.0, 5.0] rubric score linearly onto [0.0, 1.0]."""
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raise JudgeResponseError(f"{metric_name} score must be numeric, got {raw_score!r}")
    val = float(raw_score)
    if not math.isfinite(val) or not (1.0 <= val <= 5.0):
        raise JudgeResponseError(f"{metric_name} score must be in Likert [1.0, 5.0], got {val}")
    return round((val - 1.0) / 4.0, 3)


def build_evaluate_instance_requests(
    *,
    query: str,
    context: str,
    candidate_answer: str,
    reference_answer: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build the three ``EvaluateInstancesRequest`` JSON bodies (one per ``oneof`` metric input)."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be non-empty")
    if not isinstance(candidate_answer, str) or not candidate_answer.strip():
        raise ValueError("candidate_answer must be non-empty")
    if not isinstance(context, str):
        raise TypeError("context must be a string")
    if reference_answer is not None and not isinstance(reference_answer, str):
        raise TypeError("reference_answer must be a string or None")

    q = query.strip()
    ans = candidate_answer.strip()
    ctx = context.strip() or _EMPTY_CONTEXT_PLACEHOLDER
    ref = reference_answer.strip() if isinstance(reference_answer, str) and reference_answer.strip() else None
    has_ref = ref is not None

    qa_instance: dict[str, Any] = {
        "instruction": q,
        "context": ctx,
        "prediction": ans,
    }
    if has_ref:
        qa_instance["reference"] = ref

    retrieval_instruction = (
        "Provide focused, directly relevant source excerpts without extraneous off-topic noise "
        f"required to answer the user query: {q}"
    )
    return {
        "GROUNDEDNESS": {
            "groundednessInput": {
                "metricSpec": {},
                "instance": {
                    "prediction": ans,
                    "context": ctx,
                },
            }
        },
        "QUESTION_ANSWERING_QUALITY": {
            "questionAnsweringQualityInput": {
                "metricSpec": {"useReference": has_ref},
                "instance": qa_instance,
            }
        },
        "FULFILLMENT": {
            "fulfillmentInput": {
                "metricSpec": {},
                "instance": {
                    "instruction": retrieval_instruction,
                    "prediction": ctx,
                },
            }
        },
    }


def parse_case_from_judge_prompts(system_prompt: str, user_prompt: str) -> tuple[str, str, str, str | None]:
    """Extract ``(query, context, candidate_answer, reference_answer)`` from ``build_judge_user_prompt`` output."""
    match = _PROMPT_PARSE_RE.search(user_prompt)
    if match:
        q = match.group("query").strip()
        ref_raw = match.group("reference").strip()
        ref = None if not ref_raw or ref_raw == "N/A" else ref_raw
        ctx = match.group("context").strip()
        ans = match.group("answer").strip()
        return q, ctx, ans, ref
    return system_prompt.strip(), "", user_prompt.strip(), None


def _estimate_tokens(text: str) -> int:
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def _extract_usage_tokens(doc: dict[str, Any], request_body: dict[str, Any], explanation: str) -> tuple[int, int]:
    usage = doc.get("usageMetadata") or doc.get("usage_metadata")
    if isinstance(usage, dict):
        inp = int(usage.get("promptTokenCount") or usage.get("input_tokens") or 0)
        out = int(usage.get("candidatesTokenCount") or usage.get("output_tokens") or 0) + int(
            usage.get("thoughtsTokenCount") or 0
        )
        if inp > 0 or out > 0:
            return max(0, inp), max(0, out)
    # Vertex v1beta1 :evaluateInstances may omit usageMetadata; compute deterministic autorater token footprint.
    return _estimate_tokens(str(request_body)), _estimate_tokens(explanation)


def _extract_result_block(doc: Any, camel_key: str, snake_key: str, metric_name: str) -> tuple[float, str]:
    if not isinstance(doc, dict):
        raise JudgeResponseError(f"evaluateInstances ({metric_name}) response must be a JSON object")
    block = doc.get(camel_key) if camel_key in doc else doc.get(snake_key)
    if not isinstance(block, dict):
        raise JudgeResponseError(f"evaluateInstances ({metric_name}) missing '{camel_key}' object")
    raw_score = block.get("score")
    score = (
        normalize_groundedness_score(raw_score)
        if metric_name == "GROUNDEDNESS"
        else normalize_likert_score(raw_score, metric_name)
    )
    explanation = str(block.get("explanation") or "").strip()
    return score, explanation


def _load_rest_helpers() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Lazily import httpx and rag_composer.clients transport/auth helpers."""
    try:
        import httpx
        from rag_composer.clients.auth import ensure_token_provider, resolve_token_async, resolve_token_sync
        from rag_composer.clients.registry import send_async, send_sync
    except ImportError as exc:
        raise RuntimeError(
            "httpx and google-auth are required for VertexEvalClient; "
            "install with `pip install 'rag-composer[gcp-rest]'`"
        ) from exc
    return httpx, ensure_token_provider, resolve_token_sync, resolve_token_async, send_sync, send_async


class VertexEvalClient:
    """Sync + native async REST client for Vertex AI GenAI Evaluation Service (``:evaluateInstances``)."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        location: str | None = None,
        attempt_timeout_seconds: float = float(DEFAULT_JUDGE_TIMEOUT_SECONDS),
        budget_seconds: float = 90.0,
        registry: ClientRegistry | None = None,
        token_provider: TokenProvider | TokenCallable | None = None,
        sync_client: httpx.Client | None = None,
        http_client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        send: SyncSendFn | None = None,
        async_send: AsyncSendFn | None = None,
        autorater_price: ModelPrice | None = None,
        sleep: Callable[[float], None] = time.sleep,
        async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if sync_client is not None and http_client is not None and sync_client is not http_client:
            raise ValueError("Specify either sync_client or http_client, not both")
        if (
            isinstance(attempt_timeout_seconds, bool)
            or not isinstance(attempt_timeout_seconds, (int, float))
            or float(attempt_timeout_seconds) <= 0
        ):
            raise ValueError("attempt_timeout_seconds must be > 0")
        if (
            isinstance(budget_seconds, bool)
            or not isinstance(budget_seconds, (int, float))
            or float(budget_seconds) <= 0
        ):
            raise ValueError("budget_seconds must be > 0")
        if token_provider is not None and not callable(token_provider):
            raise TypeError("token_provider must be a TokenProvider or callable")

        resolved_project = (
            project_id if project_id is not None else (registry.project_id if registry is not None else "")
        )
        resolved_location = (
            location if location is not None else (registry.location if registry is not None else "us-central1")
        )
        self.project_id: str = resolved_project.strip() if isinstance(resolved_project, str) else ""
        self.location: str = resolved_location.strip() if isinstance(resolved_location, str) else ""
        self.endpoint_url: str = evaluate_instances_url(self.project_id, self.location)
        self._attempt_timeout: float = float(attempt_timeout_seconds)
        self._budget: float = float(budget_seconds)
        self._registry = registry
        self._token_provider: Any | None = (
            token_provider if token_provider is not None else (registry.token_provider if registry is not None else None)
        )
        self._sync_client = sync_client if sync_client is not None else http_client
        self._async_client = async_client
        self._send = send
        self._async_send = async_send
        self._price: ModelPrice = autorater_price or PRICE_TABLE.get("vertex-genai-eval") or PRICE_TABLE["gemini-3.8-flash"]
        self._sleep = sleep
        self._async_sleep = async_sleep
        self._clock = clock
        self._token_lock = threading.Lock()

    def _get_token_provider(self, ensure_token_provider: Any) -> Any:
        if self._token_provider is not None:
            return self._token_provider
        with self._token_lock:
            if self._token_provider is None:
                self._token_provider = ensure_token_provider(None)
            return self._token_provider

    def _headers(self, token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
        }

    def _parse_http_response(self, metric_name: str, response: Any) -> tuple[dict[str, Any] | None, JudgeHTTPError | None]:
        if response.status_code == 200:
            try:
                parsed = response.json()
            except ValueError as exc:
                raise JudgeResponseError(f"evaluateInstances ({metric_name}) returned invalid JSON") from exc
            if not isinstance(parsed, dict):
                raise JudgeResponseError(f"evaluateInstances ({metric_name}) returned non-object JSON")
            return parsed, None
        redacted = redact_eval_error(response.text[:_MAX_ERROR_BODY_CHARS], self.project_id)
        err = JudgeHTTPError(
            response.status_code,
            f"Vertex AI evaluateInstances ({metric_name}) HTTP {response.status_code}: {redacted}",
        )
        return None, err

    def _assemble_result(
        self,
        results_by_metric: dict[str, tuple[float, str, int, int, int]],
        t0: float,
    ) -> VertexEvalResult:
        scores: dict[str, float] = {}
        explanations: list[str] = []
        total_in = 0
        total_out = 0
        total_attempts = 0
        for metric_name in EVAL_METRIC_NAMES:
            norm_score, labeled, attempts, inp, out = results_by_metric[metric_name]
            scores[metric_name] = norm_score
            if labeled:
                explanations.append(labeled)
            total_attempts += attempts
            total_in += inp
            total_out += out

        if not explanations:
            raise JudgeResponseError("evaluateInstances returned empty explanations across all metrics")
        rationale = " ".join(explanations)[:MAX_RATIONALE_CHARS]
        metrics = EvalMetrics(
            groundedness=scores["GROUNDEDNESS"],
            qa_relevance=scores["QUESTION_ANSWERING_QUALITY"],
            context_precision=scores["FULFILLMENT"],
        )
        eval_cost = round(
            (total_in / 1_000_000.0) * self._price.input_usd_per_1m
            + (total_out / 1_000_000.0) * self._price.output_usd_per_1m,
            8,
        )
        latency_ms = max(1, int((time.perf_counter() - t0) * 1000))
        return VertexEvalResult(
            metrics=metrics,
            groundedness=metrics.groundedness,
            qa_relevance=metrics.qa_relevance,
            context_precision=metrics.context_precision,
            rationale=rationale,
            latency_ms=latency_ms,
            input_tokens=total_in,
            output_tokens=total_out,
            eval_cost_usd=eval_cost,
            metric_scores=scores,
            attempts=total_attempts,
            response_id=f"vertex-eval-{self.location}",
        )

    # ------------------------------------------------------------------ sync

    def _post_with_retries(
        self,
        metric_name: str,
        body: dict[str, Any],
        deadline: float,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, Any], int]:
        httpx, ensure_token_provider, resolve_token_sync, _, send_sync, _ = _load_rest_helpers()
        provider = self._get_token_provider(ensure_token_provider)
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise _MetricCancelledError(metric_name)
            remaining = deadline - self._clock()
            if remaining < _MIN_ATTEMPT_SECONDS:
                break
            token = resolve_token_sync(provider)
            try:
                response = send_sync(
                    "POST",
                    self.endpoint_url,
                    registry=self._registry,
                    http_client=self._sync_client,
                    send=self._send,
                    headers=self._headers(token),
                    json=body,
                    timeout=httpx.Timeout(min(self._attempt_timeout, remaining)),
                )
            except httpx.TimeoutException as exc:
                last_error = exc
            else:
                parsed, http_err = self._parse_http_response(metric_name, response)
                if parsed is not None:
                    return parsed, attempt
                assert http_err is not None
                last_error = http_err
                if http_err.status_code not in RETRYABLE_STATUS:
                    raise http_err
            if attempt < MAX_ATTEMPTS:
                delay = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
                if cancel_event is not None:
                    if cancel_event.is_set():
                        raise _MetricCancelledError(metric_name)
                    if self._sleep is time.sleep:
                        if cancel_event.wait(delay):
                            raise _MetricCancelledError(metric_name)
                    else:
                        self._sleep(delay)
                        if cancel_event.is_set():
                            raise _MetricCancelledError(metric_name)
                else:
                    self._sleep(delay)
        if cancel_event is not None and cancel_event.is_set():
            raise _MetricCancelledError(metric_name)
        if last_error is None:
            raise TimeoutError(f"evaluateInstances budget ({self._budget:.0f} s) exhausted before completing {metric_name}")
        raise last_error

    def evaluate(
        self,
        *,
        query: str,
        context: str,
        candidate_answer: str,
        reference_answer: str | None = None,
    ) -> VertexEvalResult:
        """Synchronously evaluate all 3 metrics in parallel with cancellation non-masking and canonical order."""
        t0 = time.perf_counter()
        deadline = self._clock() + self._budget
        requests = build_evaluate_instance_requests(
            query=query,
            context=context,
            candidate_answer=candidate_answer,
            reference_answer=reference_answer,
        )
        cancel_event = threading.Event()

        def _evaluate_one(metric_name: str) -> tuple[float, str, int, int, int]:
            body = requests[metric_name]
            try:
                doc, attempts = self._post_with_retries(metric_name, body, deadline, cancel_event=cancel_event)
                camel_key, snake_key, label = _METRIC_RESULT_KEYS[metric_name]
                norm_score, explanation = _extract_result_block(doc, camel_key, snake_key, metric_name)
                labeled = f"[{label}] {explanation}" if explanation else ""
                inp, out = _extract_usage_tokens(doc, body, explanation)
                return norm_score, labeled, attempts, inp, out
            except _MetricCancelledError:
                raise
            except BaseException:
                cancel_event.set()
                raise

        results_by_metric: dict[str, tuple[float, str, int, int, int]] = {}
        first_error: BaseException | None = None
        with ThreadPoolExecutor(max_workers=len(EVAL_METRIC_NAMES)) as pool:
            futures = {metric_name: pool.submit(_evaluate_one, metric_name) for metric_name in EVAL_METRIC_NAMES}
            for metric_name in EVAL_METRIC_NAMES:
                try:
                    results_by_metric[metric_name] = futures[metric_name].result()
                except _MetricCancelledError:
                    continue
                except BaseException as exc:
                    cancel_event.set()
                    for fut in futures.values():
                        fut.cancel()
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error

        return self._assemble_result(results_by_metric, t0)

    # ------------------------------------------------------------------ async

    async def _post_with_retries_async(
        self,
        metric_name: str,
        body: dict[str, Any],
        deadline: float,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[dict[str, Any], int]:
        httpx, ensure_token_provider, _, resolve_token_async, _, send_async = _load_rest_helpers()
        provider = self._get_token_provider(ensure_token_provider)
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise _MetricCancelledError(metric_name)
            remaining = deadline - self._clock()
            if remaining < _MIN_ATTEMPT_SECONDS:
                break
            token = await resolve_token_async(provider)
            try:
                response = await send_async(
                    "POST",
                    self.endpoint_url,
                    registry=self._registry,
                    async_client=self._async_client,
                    async_send=self._async_send,
                    headers=self._headers(token),
                    json=body,
                    timeout=httpx.Timeout(min(self._attempt_timeout, remaining)),
                )
            except httpx.TimeoutException as exc:
                last_error = exc
            else:
                parsed, http_err = self._parse_http_response(metric_name, response)
                if parsed is not None:
                    return parsed, attempt
                assert http_err is not None
                last_error = http_err
                if http_err.status_code not in RETRYABLE_STATUS:
                    raise http_err
            if attempt < MAX_ATTEMPTS:
                delay = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
                if cancel_event is not None:
                    if cancel_event.is_set():
                        raise _MetricCancelledError(metric_name)
                    if self._async_sleep is asyncio.sleep:
                        try:
                            await asyncio.wait_for(cancel_event.wait(), timeout=delay)
                        except TimeoutError:
                            pass
                        else:
                            raise _MetricCancelledError(metric_name)
                    else:
                        await self._async_sleep(delay)
                        if cancel_event.is_set():
                            raise _MetricCancelledError(metric_name)
                else:
                    await self._async_sleep(delay)
        if cancel_event is not None and cancel_event.is_set():
            raise _MetricCancelledError(metric_name)
        if last_error is None:
            raise TimeoutError(f"evaluateInstances budget ({self._budget:.0f} s) exhausted before completing {metric_name}")
        raise last_error

    async def evaluate_async(
        self,
        *,
        query: str,
        context: str,
        candidate_answer: str,
        reference_answer: str | None = None,
    ) -> VertexEvalResult:
        """Asynchronously evaluate all 3 metrics via ``asyncio.gather`` with cancellation propagation & canonical order."""
        t0 = time.perf_counter()
        deadline = self._clock() + self._budget
        requests = build_evaluate_instance_requests(
            query=query,
            context=context,
            candidate_answer=candidate_answer,
            reference_answer=reference_answer,
        )
        cancel_event = asyncio.Event()
        tasks: dict[str, asyncio.Task[tuple[float, str, int, int, int]]] = {}
        first_error: BaseException | None = None

        async def _evaluate_one_async(metric_name: str) -> tuple[float, str, int, int, int]:
            nonlocal first_error
            body = requests[metric_name]
            try:
                doc, attempts = await self._post_with_retries_async(
                    metric_name, body, deadline, cancel_event=cancel_event
                )
                camel_key, snake_key, label = _METRIC_RESULT_KEYS[metric_name]
                norm_score, explanation = _extract_result_block(doc, camel_key, snake_key, metric_name)
                labeled = f"[{label}] {explanation}" if explanation else ""
                inp, out = _extract_usage_tokens(doc, body, explanation)
                return norm_score, labeled, attempts, inp, out
            except (_MetricCancelledError, asyncio.CancelledError):
                raise
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
                cancel_event.set()
                for name, sibling in tasks.items():
                    if name != metric_name and not sibling.done():
                        sibling.cancel()
                raise

        for metric_name in EVAL_METRIC_NAMES:
            tasks[metric_name] = asyncio.create_task(_evaluate_one_async(metric_name))

        try:
            gathered = await asyncio.gather(
                *(tasks[metric_name] for metric_name in EVAL_METRIC_NAMES),
                return_exceptions=True,
            )
        except asyncio.CancelledError:
            cancel_event.set()
            for task in tasks.values():
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            raise

        results_by_metric: dict[str, tuple[float, str, int, int, int]] = {}
        for metric_name, outcome in zip(EVAL_METRIC_NAMES, gathered):
            if isinstance(outcome, (_MetricCancelledError, asyncio.CancelledError)):
                continue
            if isinstance(outcome, BaseException):
                if first_error is None:
                    first_error = outcome
                continue
            results_by_metric[metric_name] = outcome

        if first_error is not None:
            raise first_error

        return self._assemble_result(results_by_metric, t0)


class VertexGenAIEvalJudge:
    """Sync + native async ``Judge`` / ``AsyncJudge`` adapter backed by ``VertexEvalClient``."""

    provider: str = PROVIDER_VERTEX_GENAI_EVAL

    def __init__(
        self,
        *,
        project_id: str | None = None,
        model: str | None = None,
        location: str | None = None,
        attempt_timeout_seconds: float | None = None,
        budget_seconds: float = 90.0,
        config: JudgeConfig | None = None,
        registry: ClientRegistry | None = None,
        token_provider: TokenProvider | TokenCallable | None = None,
        sync_client: httpx.Client | None = None,
        http_client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        send: SyncSendFn | None = None,
        async_send: AsyncSendFn | None = None,
        autorater_price: ModelPrice | None = None,
        sleep: Callable[[float], None] = time.sleep,
        async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        client: VertexEvalClient | None = None,
    ) -> None:
        if config is not None:
            if not isinstance(config, JudgeConfig):
                raise TypeError("config must be a JudgeConfig instance or None")
            if config.provider != self.provider:
                raise ValueError(
                    f"VertexGenAIEvalJudge requires config.provider={self.provider!r}, got {config.provider!r}"
                )

        resolved_model = (
            model if model is not None else (config.model if config is not None else VERTEX_GENAI_EVAL_MODEL_ID)
        )
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise ValueError("model must be a non-empty string")
        self.model: str = resolved_model.strip()

        if client is not None:
            if not isinstance(client, VertexEvalClient):
                raise TypeError("client must be a VertexEvalClient instance or None")
            self._client = client
            self.project_id: str = client.project_id
            self.location: str = client.location
        else:
            resolved_location = (
                location
                if location is not None
                else (
                    config.location
                    if config is not None
                    else (registry.location if registry is not None else "us-central1")
                )
            )
            resolved_timeout = (
                attempt_timeout_seconds
                if attempt_timeout_seconds is not None
                else float(config.timeout_seconds if config is not None else DEFAULT_JUDGE_TIMEOUT_SECONDS)
            )
            self._client = VertexEvalClient(
                project_id=project_id,
                location=resolved_location,
                attempt_timeout_seconds=resolved_timeout,
                budget_seconds=budget_seconds,
                registry=registry,
                token_provider=token_provider,
                sync_client=sync_client,
                http_client=http_client,
                async_client=async_client,
                send=send,
                async_send=async_send,
                autorater_price=autorater_price,
                sleep=sleep,
                async_sleep=async_sleep,
                clock=clock,
            )
            self.project_id = self._client.project_id
            self.location = self._client.location

    @property
    def endpoint_url(self) -> str:
        """Target Vertex AI ``:evaluateInstances`` REST endpoint."""
        return self._client.endpoint_url

    def score_case(
        self,
        *,
        query: str,
        context: str,
        candidate_answer: str,
        reference_answer: str | None = None,
    ) -> JudgeVerdict:
        """Synchronously score a structured RAG evaluation case."""
        return self._client.evaluate(
            query=query,
            context=context,
            candidate_answer=candidate_answer,
            reference_answer=reference_answer,
        ).to_verdict()

    async def score_case_async(
        self,
        *,
        query: str,
        context: str,
        candidate_answer: str,
        reference_answer: str | None = None,
    ) -> JudgeVerdict:
        """Asynchronously score a structured RAG evaluation case."""
        result = await self._client.evaluate_async(
            query=query,
            context=context,
            candidate_answer=candidate_answer,
            reference_answer=reference_answer,
        )
        return result.to_verdict()

    def score(self, system_prompt: str, user_prompt: str) -> JudgeVerdict:
        """``Judge`` protocol entrypoint (parses structured prompt fields or evaluates raw prompt/response)."""
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be non-empty")
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must be non-empty")
        query, context, answer, reference = parse_case_from_judge_prompts(system_prompt, user_prompt)
        return self.score_case(
            query=query,
            context=context,
            candidate_answer=answer,
            reference_answer=reference,
        )

    async def score_async(self, system_prompt: str, user_prompt: str) -> JudgeVerdict:
        """``AsyncJudge`` protocol entrypoint (parses structured prompt fields or evaluates raw prompt/response)."""
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be non-empty")
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must be non-empty")
        query, context, answer, reference = parse_case_from_judge_prompts(system_prompt, user_prompt)
        return await self.score_case_async(
            query=query,
            context=context,
            candidate_answer=answer,
            reference_answer=reference,
        )


__all__ = [
    "BACKOFF_BASE_SECONDS",
    "EVAL_METRIC_NAMES",
    "JudgeError",
    "JudgeHTTPError",
    "JudgeResponseError",
    "JudgeResult",
    "JudgeVerdict",
    "MAX_ATTEMPTS",
    "MAX_RATIONALE_CHARS",
    "PROVIDER_VERTEX_GENAI_EVAL",
    "RETRYABLE_STATUS",
    "VERTEX_GENAI_EVAL_MODEL_ID",
    "VertexEvalClient",
    "VertexEvalResult",
    "VertexGenAIEvalJudge",
    "build_evaluate_instance_requests",
    "evaluate_instances_url",
    "normalize_groundedness_score",
    "normalize_likert_score",
    "parse_case_from_judge_prompts",
    "redact_eval_error",
]
