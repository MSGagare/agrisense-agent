# Makefile for AgriSense AI Agent

.PHONY: install playground test

install:
	uv sync --all-extras

playground:
	uv run agents-cli playground

test:
	uv run pytest
