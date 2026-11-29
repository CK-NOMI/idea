"""Log one native point proposal for a single short probe. Deliberately instrumented."""
from bench_worker import PilotWorker


class PrefixWorker(PilotWorker):
    def capture_native_proposal(self):
        runner=self.model_runner
        original=runner.propose_draft_token_ids
        self._capture_restore=original
        self._capture_data=[]
        def hook(*args,**kwargs):
            result=original(*args,**kwargs)
            sampled=args[1]
            def ids(t):
                return t.detach().cpu().tolist() if hasattr(t,"detach") else t
            self._capture_data.append({"sampled":ids(sampled),"proposal":ids(result)})
            return result
        runner.propose_draft_token_ids=hook

    def take_native_proposal(self):
        self.model_runner.propose_draft_token_ids=self._capture_restore
        return self._capture_data
