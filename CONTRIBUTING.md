# Contributing to Epstein Dataset RAG

Thank you for your interest in contributing! This project aims to make publicly released investigation documents more accessible for research and journalism.

## Code of Conduct

- Treat all contributors with respect
- Focus on facts and evidence, not speculation
- Respect victim privacy absolutely
- Do not use this project for harassment

## How to Contribute

### Reporting Issues

- Use GitHub Issues for bugs and feature requests
- Include reproduction steps for bugs
- Search existing issues before creating new ones

### Pull Requests

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add tests if applicable
5. Run the test suite (`pytest`)
6. Commit with clear messages
7. Push and create a Pull Request

### Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/epsteindataset.git
cd epsteindataset

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dev dependencies
pip install -r requirements.txt
pip install -e ".[dev]"

# Run tests
pytest
```

## Areas Where Help Is Needed

### High Priority

1. **OCR Quality Improvement**
   - Better handling of handwritten documents
   - Improved accuracy for poor quality scans
   - Handwriting recognition models

2. **Entity Resolution**
   - Name deduplication (same person, different spellings)
   - Alias detection
   - Entity linking to external databases

3. **Search Quality**
   - Better query understanding
   - Improved relevance ranking
   - Query expansion for investigative questions

### Medium Priority

4. **Visualization**
   - Entity relationship graphs
   - Timeline visualizations
   - Document similarity maps

5. **Performance**
   - Faster indexing
   - Better batch processing
   - Memory optimization for large corpora

6. **Documentation**
   - API documentation
   - Tutorial notebooks
   - Architecture deep-dives

### Nice to Have

7. **Multi-language Support**
   - OCR for non-English documents
   - Translation pipelines

8. **Additional Data Sources**
   - Court records integration
   - News article correlation

## Code Style

- Use `black` for formatting
- Use `ruff` for linting
- Type hints where practical
- Docstrings for public functions

```bash
# Format code
black src/

# Lint
ruff check src/
```

## Testing

- Write tests for new features
- Maintain test coverage
- Use pytest fixtures

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src
```

## Commit Messages

Use conventional commits:

```
feat: add entity timeline visualization
fix: correct date parsing for MM/DD/YYYY format
docs: update API documentation
test: add tests for hybrid search
refactor: simplify chunking logic
```

## Review Process

1. All PRs require at least one review
2. CI must pass
3. No merge conflicts
4. Documentation updated if needed

## Privacy & Ethics Guidelines

When contributing, ensure your code:

1. **Preserves redactions** - Never attempts to reveal redacted content
2. **Protects PII** - Implements appropriate safeguards
3. **Supports citations** - All outputs traceable to sources
4. **Frames appropriately** - Results as "mentions," not conclusions

## Questions?

- Open a GitHub Discussion for questions
- Tag maintainers for urgent issues

Thank you for helping make this research tool better!
