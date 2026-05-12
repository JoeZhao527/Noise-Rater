from .eval_config import EvalConfig


def run_evaluation(config):
    from .pipeline import run_evaluation as _run
    return _run(config)
