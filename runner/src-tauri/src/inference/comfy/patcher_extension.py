class WrappersMP:
    DIFFUSION_MODEL = "diffusion_model"

class WrapperExecutor:
    def __init__(self, fn, instance, wrappers):
        self.fn = fn
        self.instance = instance

    @classmethod
    def new_class_executor(cls, fn, instance, wrappers):
        return cls(fn, instance, wrappers)

    def execute(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

def get_all_wrappers(wrapper_type, transformer_options):
    return []
