"""Check frame coverage and the actual output denominator on CPU or CUDA."""
import argparse
import random
from unittest.mock import patch
import torch
from models import SHDELife


def check(model, x, expected, training, selected_last=None):
    model.train(training)
    inputs, boosts = [], []
    handles = [(model.eP.register_forward_pre_hook(lambda _, args: inputs.append(args[1].detach().clone()))
                if hasattr(model, 'eP') else model.fc.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach().clone()))),
               model.boost1.register_forward_hook(lambda _, args, out: boosts.append(out.detach().squeeze(1).clone()))]
    model.zero_grad(set_to_none=True)
    with patch.object(random, 'sample', return_value=[selected_last]):
        out = model(x)
    for handle in handles:
        handle.remove()
    # Observe the raw input before eligibility encoding, once per frame.
    raw = inputs
    assert len(raw) == len(boosts) == expected
    assert all(torch.equal(value, x[:, t]) for t, value in enumerate(raw))
    total = torch.zeros_like(out)
    for value in boosts:
        total += value
    torch.testing.assert_close(out.detach(), total / expected, rtol=0, atol=0)
    if training:
        out.square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--batch-file', help='Optional saved preprocessed SHD batch with x [B,20,700]')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.35)
    x = (torch.load(args.batch_file, map_location='cpu', weights_only=False)['x'][:2]
         if args.batch_file else torch.arange(20.).view(1, 20, 1).expand(2, 20, 700) / 100)
    x = x.to(args.device)
    for arch in ['arch1', 'arch2']:
        for sg in ['sg', 'csg']:
            for elife in [False, True]:
                torch.manual_seed(1)
                model = SHDELife(architecture=arch, surrogate=sg, elife=elife).to(args.device)
                check(model, x, 4, True, 3)
                check(model, x, 20, True, 19)
                check(model, x, 20, False)
                print('PASS', arch, sg, elife, 'train 4/4,20/20; eval20/20', args.device, flush=True)
                del model
    print('PASS 8 variants / 24 frame-coverage and normalization cases')


if __name__ == '__main__':
    main()
