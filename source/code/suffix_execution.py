"""Exact deterministic suffix execution from a native baseline batch."""
from contextlib import contextmanager


@contextmanager
def capture_suffix_inputs(model, sites, cache):
    """Capture actual HF layer kwargs and site states in a native baseline."""
    handles = []
    cache['states'], cache['calls'] = {}, {}
    try:
        for j, layer in enumerate(model.model.layers):
            def before(_module, args, kwargs, j=j):
                extra = tuple(args[1:]) if args else ()
                kw = {k: v for k, v in kwargs.items() if k != 'hidden_states'}
                if kw.get('past_key_values') is not None:
                    raise ValueError('suffix capture requires use_cache=False')
                cache['calls'][j] = (bool(args), extra, kw)
            handles.append(layer.register_forward_pre_hook(before, with_kwargs=True))
        with capture_prefixes(model, sites, cache['states']):
            yield
    finally:
        for handle in handles: handle.remove()


def suffix_logits(model, site, state, cache):
    """Execute every native remaining block, final norm, and full output head.

    Using the actual captured args avoids reimplementing attention masks,
    rotary positions, or model-specific decoder internals. Only Qwen3/Llama
    tensor-returning decoders with their standard linear head are supported.
    """
    hidden = state
    for j in range(site, len(model.model.layers)):
        positional, extra, kw = cache['calls'][j]
        if positional:
            hidden = model.model.layers[j](hidden, *extra, **kw)
        else:
            hidden = model.model.layers[j](*extra, hidden_states=hidden, **kw)
    hidden = model.model.norm(hidden)
    return model.lm_head(hidden[:, -1:, :])


@contextmanager
def capture_prefixes(model, sites, states):
    import torch
    layers = model.model.layers
    if not all(0 < i < len(layers) for i in sites):
        raise ValueError('prefix capture requires a residual block output')
    handles = []
    try:
        for idx in sites:
            def capture(_module, _inputs, out, idx=idx):
                if not isinstance(out, torch.Tensor):
                    raise RuntimeError('this implementation requires tensor-returning decoder blocks')
                states[idx] = out.detach().clone()
            handles.append(layers[idx - 1].register_forward_hook(capture))
        yield
    finally:
        for handle in handles: handle.remove()


@contextmanager
def replay_prefix(model, idx, state):
    """Keep HF position/mask/suffix/head paths; skip only the cached prefix.

    No model parameters or native inputs change. A baseline capture from the
    same batch is mandatory. The selected block output is restored before
    an ordinary last-token intervention hook runs. Restoration is exception safe.
    """
    layers = model.model.layers
    if not 0 < idx < len(layers):
        raise ValueError('invalid residual site')
    old, handle = [], None
    try:
        for layer in layers[:idx]:
            owned = 'forward' in layer.__dict__
            original = layer.__dict__.get('forward')
            old.append((layer, owned, original))

            def skip(hidden_states, *args, **kwargs):
                return hidden_states
            layer.forward = skip

        def restore_state(_mod, _inputs, out):
            if out.shape != state.shape or out.dtype != state.dtype or out.device != state.device:
                raise RuntimeError('prefix replay shape/dtype/device mismatch')
            return state
        handle = layers[idx - 1].register_forward_hook(restore_state, prepend=True)
        yield
    finally:
        if handle is not None: handle.remove()
        for layer, owned, original in reversed(old):
            if owned:
                layer.forward = original
            else:
                delattr(layer, 'forward')


def edited_suffix(model, site, cache, delta=None, gradient=False, store=None):
    """Same float32-add/BF16-writeback intervention as native edit_hook."""
    import torch
    store = {} if store is None else store
    raw = cache['states'][site]
    original = raw[:, -1, :].detach().float()
    store['original'] = original
    if gradient:
        replacement = original.clone().requires_grad_(True)
        store['leaf'] = replacement
        replacement = replacement.to(raw.dtype)
    elif delta is not None:
        request = torch.as_tensor(delta, dtype=torch.float32, device=raw.device)
        replacement = (original + request).to(raw.dtype)
        store['actual_delta'] = replacement.float().detach() - original
    else:
        return suffix_logits(model, site, raw, cache)
    state = raw.clone()
    state[:, -1, :] = replacement
    return suffix_logits(model, site, state, cache)
