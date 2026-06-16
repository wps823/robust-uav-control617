# Contributing

We welcome contributions! Please follow these guidelines.

## Development Setup

```bash
pip install -r requirements.txt
pip install pytest black flake8
```

## Code Style

- Follow PEP 8
- Use type hints where possible
- Add docstrings to all public functions
- Run `black src/ tests/ experiments/` before committing

## Testing

```bash
python tests/test_core_standalone.py
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Ensure all tests pass
5. Submit a pull request
