class BaseAdapter:
    def supports(self, model) -> bool:
        raise NotImplementedError

    def patch_model(self, model, runtime):
        raise NotImplementedError

    def unpatch_model(self, model):
        raise NotImplementedError