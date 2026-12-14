from abc import abstractmethod

import torch
from compressed_tensors.utils import match_named_modules
from pydantic import ConfigDict

from llmcompressor.core.events import Event, EventType
from llmcompressor.core.state import State
from llmcompressor.modifiers.interface import ModifierInterface
from llmcompressor.modifiers.utils.hooks import HooksMixin

__all__ = ["Modifier"]


class Modifier(ModifierInterface, HooksMixin):
    """
    A base class for all modifiers to inherit from.
    Modifiers are used to modify the training process for a model.
    Defines base attributes and methods available to all modifiers

    Lifecycle:
    1. initialize
    2. on_event ->
        * on_calibration_start if event.type_ == EventType.CALIBRATION_START
        * on_start if self.start <= event.current_index
        * on_sequential_epoch_end if event.type_ == EventType.SEQUENTIAL_EPOCH_END
        * on_end if self.end >= event.current_index
        * on_calibration_end if event.type_ == EventType.CALIBRATION_END
    5. finalize

    Subclasses that need calibration data must override
    ``requires_calibration_data`` to return ``True``. This is used by the
    pipeline registry to select the appropriate calibration pipeline.

    :param index: The index of the modifier in the list of modifiers
        for the model
    :param group: The group name for the modifier
    :param start: The start step for the modifier
    :param end: The end step for the modifier
    :param update: The update step for the modifier
    """

    model_config = ConfigDict(extra="forbid")

    requires_calibration_data: bool = False

    index: int | None = None
    group: str | None = None
    start: float | None = None
    end: float | None = None
    update: float | None = None

    initialized_: bool = False
    finalized_: bool = False
    started_: bool = False
    ended_: bool = False

    @property
    def initialized(self) -> bool:
        """
        :return: True if the modifier has been initialized
        """
        return self.initialized_

    @property
    def finalized(self) -> bool:
        """
        :return: True if the modifier has been finalized
        """
        return self.finalized_

    def get_decompression_targets(self, model: torch.nn.Module) -> set[torch.nn.Module]:
        """Resolve modules whose checkpoint weights this modifier needs to modify.

        Modifiers with inferred or indirect targets should override this method.
        Quantization modifiers expose ``resolved_targets`` because their targets can
        also come from config groups, rather than from the ``targets`` field alone.
        """
        targets = getattr(self, "resolved_targets", None)
        if targets is None:
            targets = getattr(self, "targets", None)
        if isinstance(targets, str):
            targets = [targets]
        ignore = getattr(self, "ignore", None)
        if isinstance(ignore, str):
            ignore = [ignore]
        return {module for _, module in match_named_modules(model, targets, ignore)}

    def get_decompression_dependencies(
        self, model: torch.nn.Module, targets: set[torch.nn.Module]
    ) -> set[torch.nn.Module]:
        """Return additional modules modified as a consequence of other targets."""
        return set()

    def initialize(self, state: State, **kwargs):
        """
        Initialize the modifier for the given model and state.

        :raises RuntimeError: if the modifier has already been finalized
        :param state: The current state of the model
        :param kwargs: Additional arguments for initializing the modifier
        """
        if self.initialized_:
            raise RuntimeError(
                "Cannot initialize a modifier that has already been initialized"
            )

        if self.finalized_:
            raise RuntimeError(
                "Cannot initialize a modifier that has already been finalized"
            )

        self.initialized_ = self.on_initialize(state=state, **kwargs)

        # trigger starts
        fake_start_event = Event(type_=EventType.BATCH_START, global_step=0)
        if self.should_start(fake_start_event):
            self.on_start(state, fake_start_event, **kwargs)
            self.started_ = True

    def finalize(self, state: State, **kwargs):
        """
        Finalize the modifier for the given model and state.

        :raises RuntimeError: if the modifier has not been initialized
        :param state: The current state of the model
        :param kwargs: Additional arguments for finalizing the modifier
        """
        if self.finalized_:
            raise RuntimeError("cannot finalize a modifier twice")

        if not self.initialized_:
            raise RuntimeError("cannot finalize an uninitialized modifier")

        # TODO: all finalization should succeed
        self.finalized_ = self.on_finalize(state=state, **kwargs)

    def update_event(self, state: State, event: Event, **kwargs):
        """
        Update modifier based on the given event. In turn calls
        on_start, on_update, and on_end based on the event and
        modifier settings. Returns immediately if the modifier is
        not initialized

        :raises RuntimeError: if the modifier has been finalized
        :param state: The current state of compression
        :param event: The event to update the modifier with
        :param kwargs: Additional arguments for updating the modifier
        """
        if not self.initialized_:
            raise RuntimeError("Cannot update an uninitialized modifier")

        if self.finalized_:
            raise RuntimeError("Cannot update a finalized modifier")

        ## catch-all hook ##

        self.on_event(state, event, **kwargs)

        ## calibration lifecycle ##

        if event.type_ == EventType.CALIBRATION_START:
            self.on_calibration_start(state, event, **kwargs)
            self.started_ = True
            return

        if event.type_ == EventType.SEQUENTIAL_EPOCH_END:
            self.on_sequential_epoch_end(state, event, **kwargs)
            return

        if event.type_ == EventType.CALIBRATION_END:
            self.on_calibration_end(state, event, **kwargs)
            self.ended_ = True
            return

        ## training lifecycle ##

        if (
            event.type_ == EventType.BATCH_START
            and not self.started_
            and self.should_start(event)
        ):
            self.on_start(state, event, **kwargs)
            self.started_ = True
            self.on_update(state, event, **kwargs)
            return

        if (
            event.type_ == EventType.BATCH_END
            and not self.ended_
            and self.should_end(event)
        ):
            self.on_end(state, event, **kwargs)
            self.ended_ = True
            self.on_update(state, event, **kwargs)
            return

        if self.started_ and not self.ended_:
            self.on_update(state, event, **kwargs)

    def should_start(self, event: Event) -> bool:
        """
        :param event: The event to check if the modifier should start
        :return: True if the modifier should start based on the given event
        """
        if self.start is None:
            return False

        current = event.current_index

        return self.start <= current and (self.end is None or current < self.end)

    def should_end(self, event: Event):
        """
        :param event: The event to check if the modifier should end
        :return: True if the modifier should end based on the given event
        """
        current = event.current_index

        return self.end is not None and current >= self.end

    ## Required events ##

    @abstractmethod
    def on_initialize(self, state: State, **kwargs) -> bool:
        """
        on_initialize is called on modifier initialization and
        must be implemented by the inheriting modifier.

        :param state: The current state of the model
        :param kwargs: Additional arguments for initializing the modifier
        :return: True if the modifier was initialized successfully,
            False otherwise
        """
        raise NotImplementedError()

    def on_finalize(self, state: State, **kwargs) -> bool:
        """
        on_finalize is called on modifier finalization and
        must be implemented by the inheriting modifier.

        :param state: The current state of the model
        :param kwargs: Additional arguments for finalizing the modifier
        :return: True if the modifier was finalized successfully,
            False otherwise
        """
        return True

    def on_event(self, state: State, event: Event, **kwargs):
        """
        on_event is called whenever an event is triggered

        :param state: The current state of the model
        :param event: The event that triggered the update
        :param kwargs: Additional arguments for updating the model
        """
        pass

    ## Training lifecycle events ##

    def on_start(self, state: State, event: Event, **kwargs):
        """
        on_start is called when the modifier starts and
        must be implemented by the inheriting modifier.

        :param state: The current state of the model
        :param event: The event that triggered the start
        :param kwargs: Additional arguments for starting the modifier
        """
        pass

    def on_update(self, state: State, event: Event, **kwargs):
        """
        on_update is called when the model in question must be
        updated based on passed in event. Must be implemented by the
        inheriting modifier.

        :param state: The current state of the model
        :param event: The event that triggered the update
        :param kwargs: Additional arguments for updating the model
        """
        pass

    def on_end(self, state: State, event: Event, **kwargs):
        """
        on_end is called when the modifier ends and must be implemented
        by the inheriting modifier.

        :param state: The current state of the model
        :param event: The event that triggered the end
        :param kwargs: Additional arguments for ending the modifier
        """
        pass

    ## Calibration lifecycle events ##

    def on_calibration_start(self, state: State, event: Event, **kwargs):
        """
        on_calibration_start is called at the start of a calibration epoch.

        :param state: The current state of the model
        :param event: The event that triggered the calibration epoch start
        :param kwargs: Additional arguments for the calibration epoch start
        """
        pass

    def on_sequential_epoch_end(
        self, state: State, event: Event, modules: dict[str, torch.nn.Module], **kwargs
    ):
        """
        on_sequential_epoch_end is called at the end of a sequential layer
        calibration/training epoch.

        :param state: The current state of the model
        :param event: The event that triggered the sequential epoch end
        :param modules: De-duplicated modules which were included in the
            sequential subgraph, keyed by their qualified names
        :param kwargs: Additional arguments for the sequential epoch end
        """
        pass

    def on_calibration_end(self, state: State, event: Event, **kwargs):
        """
        on_calibration_end is called at the end of a calibration epoch.

        :param state: The current state of the model
        :param event: The event that triggered the calibration epoch end
        :param kwargs: Additional arguments for the calibration epoch end
        """
        pass

    def estimate_sequential_memory(
        self, module: torch.nn.Module, num_tokens: int
    ) -> tuple[int, int] | None:
        """
        Estimate the device memory this modifier needs for a module, for
        `sequential_targets_per_subgraph="auto"`. Called under `disable_onloading()`.
        Modifiers which need calibration data report None (unknown) unless they
        override this

        :param module: module belonging to the subgraph being calibrated
        :param num_tokens: number of calibration tokens, including padding
        :return: (held, scratch) bytes, or None if unknown. Held memory is kept until
            the subgraph is compressed, scratch only while the module is compressed
        """
        return None if self.requires_calibration_data else (0, 0)
