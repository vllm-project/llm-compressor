from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, IterableDataset

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.core import create_session
from llmcompressor.modifiers.qad import QADModifier
from llmcompressor.pipelines.cache import IntermediatesCache
from llmcompressor.pipelines.sequential import SequentialPipeline
from llmcompressor.utils.helpers import DisableQuantization

from .test_base import (
    ChainModel,
    _calibrate,
    _prepare,
    _prepare_restructure_handler,
    _quantizer,
    _tiny_llama,
)


class CalibrationBatches(IterableDataset):
    def __init__(self, batches, length_hint):
        self.batches = batches
        self.length_hint = length_hint

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return self.length_hint


@pytest.mark.parametrize("length_hint", [3, 4, 5])
def test_sequential_qad_trains_and_validates_with_dataset_masks(length_hint):
    torch.manual_seed(23)
    model = _tiny_llama(layers=2).eval()
    data = [
        {
            "input_ids": torch.randint(0, 64, (1, 8)),
            "loss_mask": (torch.arange(8) == i).unsqueeze(0),
        }
        for i in range(4)
    ]
    dataloader = DataLoader(CalibrationBatches(data, length_hint), batch_size=None)
    qad = QADModifier(num_epochs=1, reobserve_weights=False)
    train, valid = qad._split_batch_indices(len(data))
    batch_loss = QADModifier._batch_loss
    seen = {True: set(), False: set()}

    def record(self, targets, batch):
        selected = batch["loss_mask"].nonzero()
        assert selected.shape == (1, 2)
        seen[torch.is_grad_enabled()].add(selected[0, 1].item())
        return batch_loss(self, targets, batch)

    with create_session() as session:
        args = DatasetArguments(use_loss_mask=True, sequential_targets_per_subgraph=2)
        handler = _prepare_restructure_handler(model)
        session.initialize(
            model=model,
            recipe=[_quantizer("rtn"), qad],
            start=-1,
            calib_data=dataloader,
            sequential_targets=args.sequential_targets,
            pipeline="sequential",
        )
        with patch.object(QADModifier, "_batch_loss", record):
            SequentialPipeline()(model, dataloader, args, handler)
        session.finalize()
    assert seen[True] == set(train)
    assert seen[False] == set(train + valid)


@pytest.mark.parametrize("use_mask", [True, False])
def test_teacher_mask_follows_train_and_validation_batches(use_mask):
    model, _, batches, state, _, qad = _prepare(
        model_class=ChainModel, validation_fraction=0.4
    )
    # Each batch selects a different subset. The last batch is fully masked.
    masks = [torch.tensor([[(i + 1) >> j & 1 for j in range(4)]]) for i in range(5)]
    masks.append(torch.zeros_like(masks[0]))
    state.loss_masks = [m.clone() for m in masks] if use_mask else None
    count = len(batches) - int(use_mask)
    train_indices, valid_indices = qad._split_batch_indices(count)

    def check_split(self, targets, train, valid):
        assert len(targets) == 2
        for cache, indices in [(train, train_indices), (valid, valid_indices)]:
            assert len(cache) == len(indices)
            for entry, index in zip(cache, indices):
                batch = IntermediatesCache([entry]).fetch(0)
                torch.testing.assert_close(batch["args"][0], batches[index]["x"])
                if use_mask:
                    torch.testing.assert_close(batch["loss_mask"], masks[index])
                else:
                    assert "loss_mask" not in batch

                teacher = batch["teacher_output"][0]
                selected = masks[index].bool()
                # MSE on selected tokens is one. A change to excluded teacher
                # positions affects the full-output MSE and its gradients only.
                teacher.add_(1)
                weight = targets[0].left.weight
                loss = self._batch_loss(targets, batch)
                grad = torch.autograd.grad(loss, weight)[0]
                eval_before = self._evaluate(targets, [entry])
                teacher[~selected] += 8
                changed = self._batch_loss(targets, batch)
                changed_grad = torch.autograd.grad(changed, weight)[0]
                eval_after = self._evaluate(targets, [entry])
                assert loss.item() == pytest.approx(1)
                assert eval_before == pytest.approx(loss.item())
                assert eval_after == pytest.approx(changed.item())
                if use_mask:
                    assert changed.item() == loss.item()
                    torch.testing.assert_close(changed_grad, grad, rtol=0, atol=0)
                else:
                    expected = (
                        selected.sum() + 81 * (~selected).sum()
                    ) / selected.numel()
                    assert changed.item() == pytest.approx(expected.item())
                    assert not torch.equal(changed_grad, grad)

    with DisableQuantization(model):
        _calibrate(model, batches, state)
        if use_mask:
            for mask in state.loss_masks:
                mask.zero_()
        with patch.object(QADModifier, "_apply_distillation", check_split):
            qad.on_sequential_epoch_end(state, None, dict(model.named_modules()))
    qad.on_finalize(state)


def test_fully_masked_batches_require_two_contributing_batches():
    model, _, batches, state, _, qad = _prepare()
    state.loss_masks = [torch.zeros(1, 4) for _ in batches]
    state.loss_masks[2][0, 0] = 1
    with DisableQuantization(model):
        _calibrate(model, batches, state)
        with pytest.raises(
            ValueError, match="two calibration batches with contributing"
        ):
            qad.on_sequential_epoch_end(state, None, dict(model.named_modules()))
    qad.on_finalize(state)
