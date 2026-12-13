from typing import TYPE_CHECKING

from prime_rl.transports.batch.types import (
    MicroBatch,
    MicroBatchPlan,
    MMImageRef,
    MMRefs,
    RoutedExperts,
    SamplerSupport,
    StepBatch,
    TrainingSample,
)

if TYPE_CHECKING:
    from prime_rl.transports.batch.zmq import BatchReceiver, BatchSender


def __getattr__(name):
    if name in {"BatchReceiver", "BatchSender"}:
        from prime_rl.transports.batch import zmq

        return getattr(zmq, name)
    raise AttributeError(name)


__all__ = [
    "BatchReceiver",
    "BatchSender",
    "MMImageRef",
    "MMRefs",
    "TrainingSample",
    "MicroBatch",
    "MicroBatchPlan",
    "SamplerSupport",
    "RoutedExperts",
    "StepBatch",
]
