"""Coordinate three sequential agents through an asynchronous tuple space."""

import argparse
import asyncio
import re

if __package__:
    from .linda import AsyncTupleSpace
else:
    from linda import AsyncTupleSpace


async def agent(space, name, next_agent, transform):
    """Consume this agent's task, process it, and produce the next task."""
    print(f"{name} joined; requesting task (waiting if unavailable)")
    _, _, payload = await space.in_(("task", name, re.compile(r".*")))
    result = transform(payload)
    print(f"{name} completed: {result}")
    if next_agent is None:
        await space.out(("result", result))
    else:
        await space.out(("task", next_agent, result))


async def producer(space):
    """Start the chain by publishing the first task."""
    print("producer joined; publishing the first task")
    await space.out(("task", "agent-1", "ocean conservation"))


async def main(join_order):
    space = AsyncTupleSpace()
    participants = {
        "producer": lambda: producer(space),
        "agent-1": lambda: agent(
            space, "agent-1", "agent-2",
            lambda topic: f"Key facts about {topic}",
        ),
        "agent-2": lambda: agent(
            space, "agent-2", "agent-3",
            lambda facts: f"Summary of {facts}",
        ),
        "agent-3": lambda: agent(
            space, "agent-3", None,
            lambda summary: f"Final report: {summary}.",
        ),
    }

    tasks = []
    for name in join_order:
        tasks.append(asyncio.create_task(participants[name]()))
        # Let this participant join and run until it waits or finishes.
        await asyncio.sleep(0)

    await asyncio.gather(*tasks)
    _, result = await space.in_(("result", re.compile(r".*")))
    print(f"Finished task: {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("producer", "agent-1", "agent-2", "agent-3")
    parser.add_argument(
        "--join-order", nargs=4, choices=names, default=names,
        metavar="PARTICIPANT",
        help="join order, containing producer, agent-1, agent-2 and agent-3 once each",
    )
    args = parser.parse_args()
    if len(set(args.join_order)) != len(names):
        parser.error("--join-order must contain each participant exactly once")
    asyncio.run(main(args.join_order))
