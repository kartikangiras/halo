"""Halo's offline reward scoring (scripts/before_training/score_offline_grpo.py) with White Circle's requests paced.

White Circle checks at most 10 Events a second for a key (its x-ratelimit-events-* headers), and past that it answers
with a failed verdict, which loses the answer. Halo's scorer sends each answer's Events as one request, as fast as it
can, and an answer in a conversation is 5 or 7 Events (the system prompt, every earlier message and the answer). So
this script makes every request wait its turn, so that the run sends at most --pace Events a second, then runs Halo's
scoring as score_offline_grpo.py does. modal_grpo.py's score_paced_job runs it inside the Halo image:

    python wc_paced.py rewards.yaml --input rows.jsonl --output scored.jsonl --pace 5

At 5 Events a second no two requests share a second, so a limiter that counts by the second never sees more than
the 7 Events of the longest conversation.

Standard library apart from Halo and the White Circle SDK, which the Halo image has.
"""

import argparse
import asyncio
import time


class Pacer:
    """Spaces requests so that their Events go out at `rate` a second at most, in the order they ask."""

    def __init__(self, rate):
        if rate <= 0:
            raise SystemExit("--pace must be above 0 Events a second")
        self.rate, self.free, self.lock = rate, 0.0, None

    async def wait(self, events):
        """Wait until a request of `events` Events may go."""
        if self.lock is None:
            self.lock = asyncio.Lock()  # made in the running loop
        async with self.lock:
            now = time.monotonic()
            start = max(now, self.free)
            self.free = start + events / self.rate
        if start > now:
            await asyncio.sleep(start - now)


def pace(events_cls, pacer):
    """Make every check and check_many of the SDK's events resource class wait for the pacer first."""
    if getattr(events_cls, "_paced", False):
        return
    for name, count in (("check_many", len), ("check", lambda _: 1)):
        original = getattr(events_cls, name, None)
        if original is None:
            if name == "check_many":
                raise SystemExit(f"{events_cls.__name__} has no check_many: this White Circle SDK cannot be paced")
            continue

        async def paced(self, events, *args, _original=original, _count=count, **kwargs):
            await pacer.wait(_count(events))
            return await _original(self, events, *args, **kwargs)
        setattr(events_cls, name, paced)
    events_cls._paced = True


def sdk_events_class():
    """The async events resource class of the White Circle SDK in this image."""
    try:
        from whitecircle.resources.events import AsyncEvents  # noqa: PLC0415
        return AsyncEvents
    except ImportError:
        import whitecircle  # noqa: PLC0415
        client = whitecircle.AsyncWhiteCircle(api_key="pace", environment_id="pace")
        return type(client.events)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="the YAML whose 'rewards' list prices each completion")
    ap.add_argument("--input", required=True, help="JSONL with 'prompt' and 'completions' per row")
    ap.add_argument("--output", required=True, help="JSONL written with each row's 'rewards'")
    ap.add_argument("--pace", type=float, default=5.0, help="Events a second at most (White Circle allows 10)")
    args = ap.parse_args()
    from halo.entrypoints.offline_reward_scoring import run_offline_reward_scoring  # noqa: PLC0415
    from halo.log import configure_cli_logging  # noqa: PLC0415

    configure_cli_logging()
    pace(sdk_events_class(), Pacer(args.pace))
    asyncio.run(run_offline_reward_scoring(args.config, args.input, args.output, answer_field=None))


if __name__ == "__main__":
    main()
