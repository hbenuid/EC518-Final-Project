SOURCES := main.tex references.bib $(wildcard sections/*.tex) $(wildcard figures/*)

# Tectonic if installed (the proposal's setup), otherwise latexmk (installed on the Fedora desktop).
build/main.pdf: $(SOURCES)
	mkdir -p build
	if command -v tectonic >/dev/null 2>&1; then tectonic --outdir build main.tex; \
	else latexmk -pdf -interaction=nonstopmode -outdir=build main.tex; fi

clean:
	rm -rf build

.PHONY: clean
