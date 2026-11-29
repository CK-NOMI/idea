"""Single-worker, offline vLLM helpers: strict official norm swaps and diagnostic CUDA events."""
import hashlib
import time

import torch


def tensor_sha(tensor):
    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


class PilotWorker:
    @torch.inference_mode()
    def pilot_set_version(self, archive, version):
        runner = self.model_runner
        model = runner.get_model()
        entries = dict(model.named_parameters())
        keys = [key for key in ("language_model.model.norm.weight", "model.norm.weight") if key in entries]
        if len(keys) != 1:
            raise ValueError("Could not identify single target final RMSNorm: "+str([k for k in entries if k.endswith(".norm.weight")]))
        target = entries[keys[0]]
        if not hasattr(self, "_pilot_weights"):
            source = torch.load(archive, map_location="cpu", weights_only=True)["weights"]
            if any(t.shape != target.shape or t.dtype != target.dtype for t in source.values()):
                raise ValueError("Native norm shape/dtype differs from checkpoint")
            if not torch.equal(target.detach().cpu(), source["base"]):
                raise ValueError("Unmodified vLLM norm differs from base snapshot")
            self._pilot_weights = source
            self._pilot_archive = archive
        if archive != self._pilot_archive:
            raise ValueError("Archive changed during sweep")
        target.copy_(self._pilot_weights[version])
        torch.cuda.synchronize()
        installed = tensor_sha(target)
        if installed != tensor_sha(self._pilot_weights[version]):
            raise RuntimeError("Version install failed")
        return {"parameter":keys[0],"version":version,"sha256":installed,"dtype":str(target.dtype)}

    def pilot_profile_begin(self):
        runner = self.model_runner
        labels = {"_model_forward":"target_forward_prefill_or_verify", "propose_draft_token_ids":"draft",
                  "_bookkeeping_sync":"bookkeeping", "_sample":"sample_or_reject"}
        self._pilot_hooks = {}
        self._pilot_events = []
        for name,label in labels.items():
            original = getattr(runner,name,None)
            if original is None:
                continue
            self._pilot_hooks[name] = original
            def measured(*args, _fn=original, _label=label, **kwargs):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                start.record()
                value = _fn(*args,**kwargs)
                end.record()
                self._pilot_events.append((_label, start, end, time.perf_counter()-t0))
                return value
            setattr(runner,name,measured)
        return list(self._pilot_hooks)

    def pilot_profile_end(self):
        for name,original in self._pilot_hooks.items():
            setattr(self.model_runner,name,original)
        torch.cuda.synchronize()
        total = {}
        for label,start,end,cpu_seconds in self._pilot_events:
            entry = total.setdefault(label, {"calls":0,"cuda_stream_seconds":0.0,"host_seconds":0.0})
            entry["calls"] += 1
            entry["cuda_stream_seconds"] += start.elapsed_time(end)/1000
            entry["host_seconds"] += cpu_seconds
        self._pilot_events.clear()
        return total
