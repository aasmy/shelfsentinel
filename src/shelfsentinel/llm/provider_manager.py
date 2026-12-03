import os
import time
from shelfsentinel.llm.provider_status import DailyLimitError, ProviderError, RateLimitError, TransientError

class AllProvidersExhausted(ProviderError):
    """Every provider is disabled for this run."""


def create_default_provider_manager(groq_schema):
    """Create Gemini-first providers, adding Groq only when its key is configured."""
    from shelfsentinel.llm.gemini import Gemini
    from shelfsentinel.llm.provider_status import ProviderStatus
    providers = [
        ProviderStatus("gemini" if i == 0 else f"gemini-{model}",
                       Gemini(model=model))
        for i, model in enumerate(Gemini.configured_models())
    ]
    if os.getenv("GROQ_API_KEY"):
        from shelfsentinel.llm.groq_api import GroqApi
        providers.append(ProviderStatus("groq", GroqApi(schema_mode=groq_schema)))

    return ProviderManager(providers)



class ProviderManager:
    def __init__(self, providers, max_attempts=None, log=print):
        """
        providers: list of ProviderStatus, in priority order (best/cheapest first).
        max_attempts: max consecutive failures with no progress before giving up
                      (default: 3 * number of providers).
        """
        self.providers = providers
        self.max_attempts = max_attempts or 3 * len(providers)
        self.log = log
        self.calls_made = 0

    # -- selection ---------------------------------------------------------

    def _pick(self):
        """Return (provider, wait_seconds). provider is None if all are disabled."""
        live = [p for p in self.providers if not p.disabled]
        if not live:
            return None, 0.0
        for p in live:  # first available in priority order
            if p.is_available():
                return p, 0.0
        soonest = min(live, key=lambda p: p.available_at)
        return soonest, soonest.seconds_until_available()

    # -- error handling ----------------------------------------------------

    def _handle_error(self, provider, e):
        if isinstance(e, DailyLimitError):
            provider.disable(f"daily limit: {e}")
            self.log(f"  {provider.name} hit its daily limit, disabled for this run")
        elif isinstance(e, RateLimitError):
            provider.cooldown(e.retry_after)
            self.log(f"  {provider.name} rate limited, cooling down {e.retry_after:.0f}s")
        elif isinstance(e, TransientError):
            secs = e.retry_after if e.retry_after is not None else provider.record_failure()
            provider.cooldown(secs)
            self.log(f"  {provider.name} failed ({e}), cooling down {secs:.0f}s")
        else:  # ValueError from json.loads -> model returned junk
            secs = provider.record_failure()
            provider.cooldown(secs)
            self.log(f"  {provider.name} returned invalid JSON, cooling down {secs:.0f}s")

    # -- main entry point --------------------------------------------------

    def process_frames(self, prompt, frames, batch_size=3, on_result=None,
                       _return_frame_ranges=False):
        """
        Work through `frames` in order and return one result per batch.

        A provider keeps going until it runs into an error. The failed batch and everything
        after it is then handed to the next available provider.

        batch_size: frames per request (1 = one request per frame).
        on_result:  optional callback(batch_index, result), called as each batch
                    succeeds so you can save progress as you go.

        On failure, the raised exception carries `.partial_results`.
        """
        results = []
        frame_idx = 0
        batch_idx = 0
        stalled = 0  # consecutive failures with no progress

        while frame_idx < len(frames):
            provider, wait = self._pick()

            if provider is None:
                reasons = ", ".join(f"{p.name}: {p.disable_reason}" for p in self.providers)
                err = AllProvidersExhausted(
                    f"all providers disabled at frame {frame_idx + 1}/{len(frames)} ({reasons})")
                err.partial_results = results
                raise err

            if wait > 0:
                self.log(f"  all providers cooling down; waiting {wait:.0f}s for {provider.name}")
                time.sleep(wait)

            provider_name = f"{provider.name} {type(provider.client).__name__}".lower()
            provider_batch_size = 3 if "groq" in provider_name else batch_size

            # this provider keeps working until it hits an error
            while frame_idx < len(frames):
                batch_end = min(frame_idx + provider_batch_size, len(frames))
                batch = frames[frame_idx:batch_end]
                self.log(f"  {provider.name} taking frames {frame_idx + 1}-{batch_end}/{len(frames)}")
                self.calls_made += 1
                try:
                    result = provider.client.ask_with_images(prompt, batch)
                except (ProviderError, ValueError) as e:
                    self._handle_error(provider, e)
                    stalled += 1
                    break  # hand the failed batch + the rest to the next provider

                provider.record_success()
                if _return_frame_ranges:
                    results.append((frame_idx, batch_end, result))
                else:
                    results.append(result)
                if on_result:
                    on_result(batch_idx, result)
                batch_idx += 1
                frame_idx = batch_end
                stalled = 0

            if stalled >= self.max_attempts:
                err = ProviderError(f"no progress after {stalled} consecutive failures")
                err.partial_results = results
                raise err

        return results

    def ask_with_images(self, prompt, frames):
        """Return one response, merging results when a provider needs multiple frame batches."""
        batches = self.process_frames(prompt, frames, len(frames), _return_frame_ranges=True)
        if len(batches) == 1:
            return batches[0][2]

        claims = []
        clear_views = []
        legacy_hands = []
        legacy_taken = False
        legacy_hidden = False
        saw_legacy = False
        for frame_start, _, result in batches:
            if not isinstance(result, dict):
                continue
            if isinstance(result.get("clear_view"), bool):
                clear_views.append(result["clear_view"])
            if "hands" in result or "item_taken" in result or "item_hidden" in result:
                saw_legacy = True
                if result.get("hands"):
                    legacy_hands.append(str(result["hands"]))
                legacy_taken = legacy_taken or result.get("item_taken") is True
                legacy_hidden = legacy_hidden or result.get("item_hidden") is True
            for claim in result.get("claims", []):
                if not isinstance(claim, dict):
                    continue
                claim = dict(claim)
                if isinstance(claim.get("frame"), int):
                    claim["frame"] += frame_start
                claims.append(claim)

        claims.sort(key=lambda claim: claim.get("frame", 0))
        if saw_legacy:
            return {
                "hands": " ".join(legacy_hands),
                "item_taken": legacy_taken,
                "item_hidden": legacy_hidden,
                "clear_view": all(clear_views) if clear_views else False,
            }
        return {
            "clear_view": all(clear_views) if clear_views else False,
            "claims": claims,
        }
