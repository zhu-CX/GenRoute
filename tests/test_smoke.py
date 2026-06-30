import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def test_import_utils():
    from src.utils.utils import set_seed, setup_logger
    assert callable(set_seed)
    assert callable(setup_logger)


def test_import_prompter():
    from src.configs.prompter import Prompter
    p = Prompter('alpaca')
    prompt = p.generate_prompt('Test instruction', 'Test input')
    assert isinstance(prompt, str)
    assert len(prompt) > 0


def test_import_data_utils():
    from src.data.data_utils import get_tokenizer_and_data
    assert callable(get_tokenizer_and_data)


def test_import_model_truncate():
    from src.models.model_truncate import truncate_llama_model
    assert callable(truncate_llama_model)


def test_import_soft_labels():
    from src.routing.generate_soft_labels import calculate_soft_labels
    metrics = {
        '14': {'is_correct': True, 'confidence': 0.9, 'energy_joules': 1.0},
        '20': {'is_correct': True, 'confidence': 0.8, 'energy_joules': 1.5},
        '26': {'is_correct': False, 'confidence': 0.7, 'energy_joules': 2.0},
        '32': {'is_correct': True, 'confidence': 0.95, 'energy_joules': 2.5}
    }
    soft_labels, weight, utilities = calculate_soft_labels(metrics, [14, 20, 26, 32], alpha=0.5, temperature=1.0)
    assert len(soft_labels) == 4
    assert abs(sum(soft_labels) - 1.0) < 0.01
