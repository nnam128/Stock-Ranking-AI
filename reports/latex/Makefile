.PHONY: pdf
pdf:
	@mkdir -p build
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic --keep-logs --outdir build main.tex; \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex; \
	else \
		printf '%s\n' 'Install Tectonic or latexmk + pdfLaTeX, or upload this folder to Prism.'; \
		exit 1; \
	fi
